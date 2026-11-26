"""Geometry-conditioned point-state estimator baseline.

The baseline fuses current multi-source pose hypotheses into one translation,
evaluates the frozen constraint vocabulary on known geometry, and propagates a
deterministic stage state.  It has no learned history state and no privileged
label access while forming predictions.
"""

from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np

from .belief_metrics import validate_sample
from .estimator_corpus import audit_estimator_corpus, validate_observation_sequence
from .procedural_mujoco import (
    PoseStateEvaluator,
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
        contact_role=str(value.get("contact_role", "none")),
        contact_profile=str(value.get("contact_profile", "alpha")),
        contact_alignment_offset_m=float(
            value.get("contact_alignment_offset_m", 0.0)),
        contact_penetration_m=float(
            value.get("contact_penetration_m", 0.0005)),
        movable_contact_dwell_steps=int(
            value.get("movable_contact_dwell_steps", 7)),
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
    action = sample.get("base_action")
    if action is None:
        raise ValueError(
            "point-state propagation requires a recorded Cartesian delta; "
            "this observation sequence contains an unknown action")
    if action.get("kind") != "cartesian_delta":
        raise ValueError(
            "point-state propagation requires base_action.kind="
            "cartesian_delta; joint-space actions must be converted through "
            "measured kinematics or paired with a current visual pose")
    values = np.asarray(action["values"], dtype=float)
    if values.size < 3:
        raise ValueError("point-state baseline requires at least 3 action values")
    return values[:3]


def _optional_translation_action(sample: Mapping) -> np.ndarray | None:
    """Return an executed Cartesian displacement only when it is recorded.

    A joint delta is useful proprioceptive context, but its first three values
    are joint angles rather than an XYZ displacement.  Callers may use an
    absolute visual measurement instead; they must not silently reinterpret a
    non-Cartesian action as translation.
    """

    action = sample.get("base_action")
    if action is None or action.get("kind") != "cartesian_delta":
        return None
    return _translation_action(sample)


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
        vision = sample.get("vision") or {}
        payload_measurement = _fuse_entity(vision, "payload")
        action = _optional_translation_action(sample)
        if action is None:
            if payload_measurement is None:
                raise ValueError(
                    "pose Gaussian propagation is unidentifiable: the sample "
                    "has neither a Cartesian delta nor a payload pose")
            # A current absolute pose is an honest measurement-only update.
            # Do not blend it with a stale prior whose motion is unknown.
            payload_mean, payload_covariance = payload_measurement
        else:
            payload_mean = payload_mean + action
            payload_covariance = payload_covariance + process_variance
        if action is not None and payload_measurement is not None:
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


def _pose_mixture(vision: Mapping, entity_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    records = [
        item for item in vision.get("entity_hypotheses", [])
        if item.get("entity_id") == entity_id
    ]
    if not records:
        return None
    hypotheses = records[0]["hypotheses"]
    if any(item.get("covariance_diagonal") is None for item in hypotheses):
        raise ValueError(
            "constraint-ensemble baseline requires calibrated numeric pose "
            "covariance; unavailable physical covariance must remain null")
    means = np.asarray(
        [item["translation_m"] for item in hypotheses], dtype=float)
    variances = np.asarray(
        [item["covariance_diagonal"][:3] for item in hypotheses], dtype=float)
    weights = np.asarray([float(item["weight"]) for item in hypotheses])
    weights /= weights.sum()
    return means, variances, weights


def _draw_mixture(
    distribution: tuple[np.ndarray, np.ndarray, np.ndarray],
    rng: np.random.Generator,
    count: int,
) -> np.ndarray:
    means, variances, weights = distribution
    components = rng.choice(len(weights), size=count, p=weights)
    noise = rng.normal(size=(count, 3))
    return means[components] + noise * np.sqrt(variances[components])


def predict_constraint_ensemble_sequence(
    observation: Mapping,
    program: Mapping,
    scene: ProceduralScene,
    *,
    particle_count: int = 256,
    seed: int = 0,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    """Propagate pose uncertainty through the frozen constraint geometry.

    This is a non-learned baseline, not the proposed estimator.  Each particle
    owns its declarative stage state; current multi-source pose uncertainty is
    mapped through the exact same margin evaluator used by all methods.
    """

    if type(particle_count) is not int or particle_count < 32:
        raise ValueError("particle_count must be an integer of at least 32")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not math.isfinite(process_noise_std_m) or process_noise_std_m < 0:
        raise ValueError("process_noise_std_m must be finite and non-negative")
    if not math.isfinite(normalized_std_floor) or normalized_std_floor <= 0:
        raise ValueError("normalized_std_floor must be finite and positive")
    validate_program(program)
    validate_observation_sequence(observation, program)
    rng = np.random.default_rng(seed)
    evaluator = PoseStateEvaluator(scene)
    particles = np.tile(
        np.asarray(scene.start_position, dtype=float), (particle_count, 1))
    trackers = [_StageTracker(program) for _ in range(particle_count)]
    predicates = [
        predicate
        for stage in program["stages"]
        for predicate in stage["predicates"]
    ]
    predictions = []
    for sample in observation["samples"]:
        vision = sample.get("vision") or {}
        payload_distribution = _pose_mixture(vision, "payload")
        action = _optional_translation_action(sample)
        if action is None and payload_distribution is None:
            raise ValueError(
                "constraint-ensemble propagation is unidentifiable: the "
                "sample has neither a Cartesian delta nor a payload pose")
        if action is not None:
            particles = particles + action
            if process_noise_std_m > 0:
                particles = particles + rng.normal(
                    scale=process_noise_std_m, size=particles.shape)
        if payload_distribution is not None:
            particles = _draw_mixture(
                payload_distribution, rng, particle_count)
        goal_distribution = _pose_mixture(vision, "goal")
        goals = (
            np.tile(np.asarray(scene.goal_position, dtype=float),
                    (particle_count, 1))
            if goal_distribution is None else
            _draw_mixture(goal_distribution, rng, particle_count)
        )
        margins = {predicate["predicate_id"]: [] for predicate in predicates}
        active = {predicate["predicate_id"]: [] for predicate in predicates}
        active_stage_counts: Dict[str, int] = {}
        for index, (position, goal) in enumerate(zip(particles, goals)):
            results = evaluator.evaluate(position, goal_position=goal)
            normalized = {
                predicate_id: float(result.normalized_margin)
                for predicate_id, result in results.items()
            }
            particle_active, active_stages = trackers[index].step(normalized)
            for stage_id in active_stages:
                active_stage_counts[stage_id] = (
                    active_stage_counts.get(stage_id, 0) + 1)
            for predicate_id in margins:
                margins[predicate_id].append(normalized[predicate_id])
                active[predicate_id].append(bool(particle_active[predicate_id]))
        beliefs = []
        for predicate in predicates:
            predicate_id = predicate["predicate_id"]
            values = np.asarray(margins[predicate_id], dtype=float)
            flags = np.asarray(active[predicate_id], dtype=bool)
            standard_deviation = max(
                float(np.std(values, ddof=1)), normalized_std_floor)
            beliefs.append({
                "predicate_id": predicate_id,
                "probability_active": float(np.mean(flags)),
                "probability_violation": float(np.mean(flags & (values < 0))),
                "normalized_margin_mean": float(np.mean(values)),
                "normalized_margin_std": standard_deviation,
            })
        majority_stages = sorted(
            stage_id for stage_id, count in active_stage_counts.items()
            if count * 2 >= particle_count)
        predictions.append({
            "sample_index": sample["sample_index"],
            "stage_id": (
                "+".join(majority_stages)
                if majority_stages else "none_active"),
            "predicate_beliefs": beliefs,
        })
    return predictions


def _export_beliefs(
    corpus_root: Path,
    *,
    estimator: str,
    partitions: Sequence[str] = ("validation", "test"),
    normalized_std_floor: float = 0.05,
    process_noise_std_m: float = 0.0005,
    particle_count: int = 256,
    seed: int = 0,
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
        elif estimator == "constraint_ensemble":
            digest = hashlib.sha256(
                f"{seed}:{item['case_id']}".encode("utf-8")).digest()
            case_seed = int.from_bytes(digest[:8], "little")
            predictions = predict_constraint_ensemble_sequence(
                observation, program, scene,
                particle_count=particle_count,
                seed=case_seed,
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


def export_constraint_ensemble_beliefs(
    corpus_root: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    particle_count: int = 256,
    seed: int = 0,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    return _export_beliefs(
        corpus_root,
        estimator="constraint_ensemble",
        partitions=partitions,
        particle_count=particle_count,
        seed=seed,
        process_noise_std_m=process_noise_std_m,
        normalized_std_floor=normalized_std_floor,
    )
