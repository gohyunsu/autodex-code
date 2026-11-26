"""Geometry-conditioned point-state estimator baseline.

The baseline fuses current multi-source pose hypotheses into one translation,
evaluates the frozen constraint vocabulary on known geometry, and propagates a
deterministic stage state.  It has no learned history state and no privileged
label access while forming predictions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np

from .belief_metrics import validate_sample
from .estimator_corpus import audit_estimator_corpus, validate_observation_sequence
from .procedural_mujoco import (
    Primitive,
    ProceduralScene,
    evaluate_pose_state,
)
from .program import validate_program


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _scene(value: Mapping, program: Mapping) -> ProceduralScene:
    primitive = value["primitive"]
    return ProceduralScene(
        case_id=value["case_id"],
        partition=value["partition"],
        geometry_family=value["geometry_family"],
        layout_family=value["layout_family"],
        base_policy_class=value["base_policy_class"],
        primitive=Primitive(primitive["kind"], tuple(primitive["size"])),
        start_position=tuple(value["start_position"]),
        goal_position=tuple(value["goal_position"]),
        boundary_boxes=tuple(
            (tuple(position), tuple(size))
            for position, size in value["boundary_boxes"]),
        movable_neighbour_position=(
            None if value["movable_neighbour_position"] is None
            else tuple(value["movable_neighbour_position"])),
        trajectory_positions=tuple(
            tuple(position) for position in value["trajectory_positions"]),
        program=program,
    )


def _fuse_entity(vision: Mapping, entity_id: str) -> tuple[np.ndarray, np.ndarray] | None:
    records = [
        item for item in vision.get("entity_hypotheses", [])
        if item.get("entity_id") == entity_id
    ]
    if not records:
        return None
    hypotheses = records[0]["hypotheses"]
    weights = np.asarray([float(item["weight"]) for item in hypotheses])
    weights = weights / weights.sum()
    positions = np.asarray([item["translation_m"] for item in hypotheses], dtype=float)
    means = np.sum(weights[:, None] * positions, axis=0)
    if any(item.get("covariance_diagonal") is None for item in hypotheses):
        raise ValueError(
            "point-state baselines require calibrated numeric pose covariance; "
            "the physical exporter correctly preserves unavailable covariance as null")
    within = np.asarray([
        item["covariance_diagonal"][:3] for item in hypotheses
    ], dtype=float)
    between = (positions - means) ** 2
    covariance_diagonal = np.sum(weights[:, None] * (within + between), axis=0)
    return means, covariance_diagonal


class _StageTracker:
    def __init__(self, program: Mapping):
        self.program = program
        self.completed: set[str] = set()
        self.satisfied_once: set[str] = set()

    def step(self, margins: Mapping[str, float]) -> tuple[Dict[str, bool], list[str]]:
        active: Dict[str, bool] = {
            predicate["predicate_id"]: False
            for stage in self.program["stages"]
            for predicate in stage["predicates"]
        }
        active_stages: set[str] = set()
        changed = True
        while changed:
            changed = False
            for stage in self.program["stages"]:
                stage_id = stage["stage_id"]
                if stage_id in self.completed:
                    continue
                if not set(stage.get("predecessors", ())) <= self.completed:
                    continue
                active_stages.add(stage_id)
                for predicate in stage["predicates"]:
                    predicate_id = predicate["predicate_id"]
                    activation = predicate.get("activation") or {"mode": "stage_active"}
                    enabled = activation.get("mode") != "belief_event"
                    if activation.get("mode") == "after_predicate":
                        enabled = set(activation.get("depends_on", ())) <= self.satisfied_once
                    if enabled:
                        active[predicate_id] = True
                        if margins[predicate_id] >= 0 and predicate_id not in self.satisfied_once:
                            self.satisfied_once.add(predicate_id)
                            changed = True
                if all(active[item] and margins[item] >= 0
                       for item in stage["terminal_success"]):
                    self.completed.add(stage_id)
                    changed = True
        return active, sorted(active_stages)


def _normal_probability_negative(mean: float, standard_deviation: float) -> float:
    return 0.5 * (1.0 + math.erf(
        -mean / (standard_deviation * math.sqrt(2.0))))


def _translation_action(sample: Mapping) -> np.ndarray:
    if sample.get("base_action") is None:
        raise ValueError(
            "point-state baselines require recorded base actions; this "
            "observation sequence contains an unknown action")
    values = np.asarray(sample["base_action"]["values"], dtype=float)
    if values.size < 3:
        raise ValueError("point-state baseline requires at least 3 action values")
    return values[:3]


def _belief_record(
    *,
    sample_index: int,
    results: Mapping[str, object],
    covariance_diagonal: np.ndarray,
    tolerances: Mapping[str, float],
    tracker: _StageTracker,
    normalized_std_floor: float,
) -> dict:
    normalized_margins = {
        predicate_id: float(result.normalized_margin)
        for predicate_id, result in results.items()
    }
    active, active_stages = tracker.step(normalized_margins)
    position_std = math.sqrt(float(np.max(covariance_diagonal)))
    beliefs = []
    for predicate_id, mean in normalized_margins.items():
        standard_deviation = max(
            position_std / tolerances[predicate_id], normalized_std_floor)
        probability_active = float(active[predicate_id])
        beliefs.append({
            "predicate_id": predicate_id,
            "probability_active": probability_active,
            "probability_violation": (
                probability_active
                * _normal_probability_negative(mean, standard_deviation)),
            "normalized_margin_mean": mean,
            "normalized_margin_std": standard_deviation,
        })
    return {
        "sample_index": sample_index,
        "stage_id": "+".join(active_stages) if active_stages else "none_active",
        "predicate_beliefs": beliefs,
    }


def predict_point_state_sequence(
    observation: Mapping,
    program: Mapping,
    scene: ProceduralScene,
    *,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    """Predict normalized margins and stage activity without truth labels."""

    if not math.isfinite(normalized_std_floor) or normalized_std_floor <= 0:
        raise ValueError("normalized_std_floor must be finite and positive")
    validate_program(program)
    validate_observation_sequence(observation, program)
    tolerances = {
        predicate["predicate_id"]: float(predicate["tolerance"]["value"])
        for stage in program["stages"]
        for predicate in stage["predicates"]
    }
    tracker = _StageTracker(program)
    last_payload = np.asarray(scene.start_position, dtype=float)
    last_covariance = np.full(3, (2.0 * min(tolerances.values())) ** 2)
    predictions = []
    for sample in observation["samples"]:
        vision = sample.get("vision") or {}
        payload = _fuse_entity(vision, "payload")
        if payload is None:
            last_payload = last_payload + _translation_action(sample)
            last_covariance = last_covariance + min(tolerances.values()) ** 2
        else:
            last_payload, last_covariance = payload
        goal = _fuse_entity(vision, "goal")
        if goal is None:
            goal_position = np.asarray(scene.goal_position, dtype=float)
            goal_covariance = np.zeros(3)
        else:
            goal_position, goal_covariance = goal
        results = evaluate_pose_state(
            scene, last_payload, goal_position=goal_position)
        predictions.append(_belief_record(
            sample_index=sample["sample_index"],
            results=results,
            covariance_diagonal=last_covariance + goal_covariance,
            tolerances=tolerances,
            tracker=tracker,
            normalized_std_floor=normalized_std_floor,
        ))
    return predictions


def predict_pose_gaussian_sequence(
    observation: Mapping,
    program: Mapping,
    scene: ProceduralScene,
    *,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    """Classical action-propagated Gaussian pose-belief baseline."""

    if not math.isfinite(process_noise_std_m) or process_noise_std_m <= 0:
        raise ValueError("process_noise_std_m must be finite and positive")
    if not math.isfinite(normalized_std_floor) or normalized_std_floor <= 0:
        raise ValueError("normalized_std_floor must be finite and positive")
    validate_program(program)
    validate_observation_sequence(observation, program)
    tolerances = {
        predicate["predicate_id"]: float(predicate["tolerance"]["value"])
        for stage in program["stages"]
        for predicate in stage["predicates"]
    }
    tracker = _StageTracker(program)
    payload_mean = np.asarray(scene.start_position, dtype=float)
    payload_covariance = np.full(
        3, (2.0 * min(tolerances.values())) ** 2)
    process_variance = process_noise_std_m ** 2
    predictions = []
    for sample in observation["samples"]:
        payload_mean = payload_mean + _translation_action(sample)
        payload_covariance = payload_covariance + process_variance
        vision = sample.get("vision") or {}
        payload_measurement = _fuse_entity(vision, "payload")
        if payload_measurement is not None:
            measured_mean, measured_covariance = payload_measurement
            denominator = payload_covariance + measured_covariance
            gain = np.divide(
                payload_covariance,
                denominator,
                out=np.zeros_like(payload_covariance),
                where=denominator > 0,
            )
            payload_mean = payload_mean + gain * (measured_mean - payload_mean)
            payload_covariance = (1.0 - gain) * payload_covariance
        goal = _fuse_entity(vision, "goal")
        if goal is None:
            goal_position = np.asarray(scene.goal_position, dtype=float)
            goal_covariance = np.zeros(3)
        else:
            goal_position, goal_covariance = goal
        results = evaluate_pose_state(
            scene, payload_mean, goal_position=goal_position)
        predictions.append(_belief_record(
            sample_index=sample["sample_index"],
            results=results,
            covariance_diagonal=payload_covariance + goal_covariance,
            tolerances=tolerances,
            tracker=tracker,
            normalized_std_floor=normalized_std_floor,
        ))
    return predictions


def _export_beliefs(
    corpus_root: Path,
    *,
    estimator: str,
    partitions: Sequence[str] = ("validation", "test"),
    normalized_std_floor: float = 0.05,
    process_noise_std_m: float = 0.0005,
) -> list[dict]:
    """Pair frozen estimator predictions with labels only after inference."""

    root = Path(corpus_root).expanduser().resolve()
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    manifest = _json(root / "estimator_manifest.json")
    requested = set(partitions)
    if not requested or not requested <= {"train", "validation", "test"}:
        raise ValueError("partitions must be drawn from train/validation/test")
    exported = []
    for item in manifest["cases"]:
        if item["partition"] not in requested:
            continue
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        # Prediction is fully computed before the evaluation-only label file is opened.
        if estimator == "point_state":
            predictions = predict_point_state_sequence(
                observation, program, scene,
                normalized_std_floor=normalized_std_floor)
        elif estimator == "pose_gaussian":
            predictions = predict_pose_gaussian_sequence(
                observation, program, scene,
                process_noise_std_m=process_noise_std_m,
                normalized_std_floor=normalized_std_floor)
        else:
            raise ValueError(f"unsupported estimator: {estimator}")
        labels = _json(root / item["privileged_labels_path"])
        waypoints = labels.get("waypoints")
        if not isinstance(waypoints, list) or len(waypoints) != len(predictions):
            raise ValueError(f"case {item['case_id']} prediction/label length mismatch")
        for prediction, truth_waypoint in zip(predictions, waypoints):
            if prediction["sample_index"] != truth_waypoint["waypoint_index"]:
                raise ValueError(f"case {item['case_id']} waypoint index mismatch")
            sample = {
                "schema": "precision_active_constraint_belief_sample_v1",
                "sample_id": (
                    f"{item['case_id']}:waypoint_{prediction['sample_index']:04d}"),
                "program_id": program["program_id"],
                "stage_id": prediction["stage_id"],
                "prediction": {
                    "predicate_beliefs": prediction["predicate_beliefs"],
                    "contact_identity_probabilities": None,
                },
                "truth": {
                    "predicates": [{
                        "predicate_id": predicate_id,
                        "active": bool(value["active"]),
                        "violated": bool(
                            value["active"] and value["normalized_margin"] < 0),
                        "normalized_margin": float(value["normalized_margin"]),
                    } for predicate_id, value in truth_waypoint["margins"].items()],
                    "contact_identity": None,
                },
            }
            validate_sample(sample)
            exported.append(sample)
    if not exported:
        raise ValueError("no samples matched requested partitions")
    return exported


def export_point_state_beliefs(
    corpus_root: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    return _export_beliefs(
        corpus_root,
        estimator="point_state",
        partitions=partitions,
        normalized_std_floor=normalized_std_floor,
    )


def export_pose_gaussian_beliefs(
    corpus_root: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    return _export_beliefs(
        corpus_root,
        estimator="pose_gaussian",
        partitions=partitions,
        process_noise_std_m=process_noise_std_m,
        normalized_std_floor=normalized_std_floor,
    )
