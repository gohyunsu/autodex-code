"""Task-ID-free analytical point-state baseline for compositional worlds.

The estimator fuses the current multi-view SE(3) hypotheses for every declared
entity, retains the previous estimate through temporary observation dropout,
and propagates the manipulated payload with the recorded Cartesian delta.  It
then evaluates the frozen constraint vocabulary in the same MuJoCo geometry
backend that produced the corpus.  Privileged margins and contact identities
are opened only after a complete prediction sequence has been formed.

This is a required analytical baseline, not the proposed belief model.  Its
margin uncertainty is a first-order propagation of the fused pose covariance;
it contains no learned temporal/contact state.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable, Dict, Mapping, MutableMapping, Sequence

import numpy as np

from .belief_metrics import score_samples, validate_sample
from .compositional_mujoco import (
    CompositionalPhysicsScene,
    build_compositional_model,
    compositional_scene_from_mapping,
)
from .estimator_corpus import audit_estimator_corpus, validate_observation_sequence
from .evaluator import evaluate_predicate
from .mujoco_adapter import extract_mujoco_evidence
from .point_state_baseline import _StageTracker, _normal_probability_negative
from .procedural_mujoco import set_payload_pose
from .program import validate_program


@dataclass(frozen=True)
class PoseEstimate:
    translation_m: np.ndarray
    quaternion_wxyz: np.ndarray
    covariance_diagonal: np.ndarray

    def __post_init__(self) -> None:
        if np.asarray(self.translation_m).shape != (3,):
            raise ValueError("translation_m must be a 3-vector")
        if np.asarray(self.quaternion_wxyz).shape != (4,):
            raise ValueError("quaternion_wxyz must be a 4-vector")
        if np.asarray(self.covariance_diagonal).shape != (6,):
            raise ValueError("covariance_diagonal must be a 6-vector")
        if not all(np.isfinite(np.asarray(value, dtype=float)).all() for value in (
                self.translation_m, self.quaternion_wxyz,
                self.covariance_diagonal)):
            raise ValueError("pose estimate values must be finite")
        if np.any(np.asarray(self.covariance_diagonal) < 0):
            raise ValueError("pose covariance must be non-negative")


def _json(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _unit_quaternion(value: Sequence[float]) -> np.ndarray:
    quaternion = np.asarray(value, dtype=float)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("quaternion must be a finite 4-vector")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 0:
        raise ValueError("quaternion must be nonzero")
    quaternion = quaternion / norm
    if quaternion[0] < 0:
        quaternion = -quaternion
    return quaternion


def _quaternion_multiply(first: Sequence[float], second: Sequence[float]) -> np.ndarray:
    w1, x1, y1, z1 = map(float, first)
    w2, x2, y2, z2 = map(float, second)
    return np.asarray((
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ), dtype=float)


def _quaternion_inverse(value: Sequence[float]) -> np.ndarray:
    quaternion = _unit_quaternion(value).copy()
    quaternion[1:] *= -1.0
    return quaternion


def _rotation_vector_to_quaternion(value: Sequence[float]) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("rotation vector must be a finite 3-vector")
    angle = float(np.linalg.norm(vector))
    if angle <= 1e-14:
        return np.asarray((1.0, 0.0, 0.0, 0.0), dtype=float)
    half = 0.5 * angle
    return np.concatenate(([math.cos(half)], vector * (math.sin(half) / angle)))


def _quaternion_to_rotation_vector(value: Sequence[float]) -> np.ndarray:
    quaternion = _unit_quaternion(value)
    sine = float(np.linalg.norm(quaternion[1:]))
    if sine <= 1e-14:
        return np.zeros(3, dtype=float)
    angle = 2.0 * math.atan2(sine, float(quaternion[0]))
    return quaternion[1:] * (angle / sine)


def _weighted_quaternion_mean(
    quaternions: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    reference = _unit_quaternion(quaternions[0])
    aligned = []
    for raw in quaternions:
        value = _unit_quaternion(raw)
        if float(np.dot(value, reference)) < 0:
            value = -value
        aligned.append(value)
    matrix = sum(
        float(weight) * np.outer(value, value)
        for weight, value in zip(weights, aligned))
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    return _unit_quaternion(eigenvectors[:, int(np.argmax(eigenvalues))])


def fuse_entity_pose(vision: Mapping, entity_id: str) -> PoseEstimate | None:
    """Fuse one entity's weighted SE(3) mixture without accessing labels."""

    records = [
        item for item in vision.get("entity_hypotheses", [])
        if item.get("entity_id") == entity_id]
    if not records:
        return None
    if len(records) != 1:
        raise ValueError(f"duplicate entity hypothesis group: {entity_id}")
    hypotheses = records[0].get("hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError(f"entity {entity_id} has no pose hypotheses")
    if any(item.get("covariance_diagonal") is None for item in hypotheses):
        raise ValueError(
            "compositional point-state baseline requires numeric SE(3) "
            "covariance; unavailable physical covariance must remain null")
    weights = np.asarray([float(item["weight"]) for item in hypotheses])
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("pose hypothesis weights must be finite and non-negative")
    weights /= weights.sum()
    translations = np.asarray(
        [item["translation_m"] for item in hypotheses], dtype=float)
    quaternions = np.asarray(
        [item["quaternion_wxyz"] for item in hypotheses], dtype=float)
    within = np.asarray(
        [item["covariance_diagonal"] for item in hypotheses], dtype=float)
    if translations.shape != (len(hypotheses), 3):
        raise ValueError("pose hypothesis translations must be 3-vectors")
    if within.shape != (len(hypotheses), 6):
        raise ValueError("pose covariance must contain XYZ and rotation-vector terms")
    translation = np.sum(weights[:, None] * translations, axis=0)
    quaternion = _weighted_quaternion_mean(quaternions, weights)
    translation_between = (translations - translation) ** 2
    rotation_between = np.asarray([
        _quaternion_to_rotation_vector(_quaternion_multiply(
            value, _quaternion_inverse(quaternion))) ** 2
        for value in quaternions
    ])
    covariance = np.concatenate((
        np.sum(weights[:, None] * (
            within[:, :3] + translation_between), axis=0),
        np.sum(weights[:, None] * (
            within[:, 3:] + rotation_between), axis=0),
    ))
    return PoseEstimate(translation, quaternion, covariance)


def _perturb_pose(pose: PoseEstimate, axis: int, delta: float) -> PoseEstimate:
    translation = np.asarray(pose.translation_m, dtype=float).copy()
    quaternion = np.asarray(pose.quaternion_wxyz, dtype=float).copy()
    if axis < 3:
        translation[axis] += delta
    else:
        rotation = np.zeros(3, dtype=float)
        rotation[axis - 3] = delta
        quaternion = _unit_quaternion(_quaternion_multiply(
            _rotation_vector_to_quaternion(rotation), quaternion))
    return PoseEstimate(
        translation, quaternion,
        np.asarray(pose.covariance_diagonal, dtype=float).copy())


class CompositionalPoseEvaluator:
    """Evaluate arbitrary declared entity poses in the compositional backend."""

    def __init__(self, scene: CompositionalPhysicsScene):
        import mujoco

        self.mujoco = mujoco
        self.scene = scene
        (self.model, self.specification, self.entity_geoms,
         self.entity_frames) = build_compositional_model(scene)
        self.data = mujoco.MjData(self.model)
        self.predicates = {
            predicate["predicate_id"]: predicate
            for stage in scene.program["stages"]
            for predicate in stage["predicates"]}
        self.environment = {
            entity.entity_id: entity for entity in scene.environment_entities}

    def initial_states(
        self,
        *,
        translation_prior_std_m: float,
        rotation_prior_std_rad: float,
    ) -> Dict[str, PoseEstimate]:
        covariance = np.asarray(
            [translation_prior_std_m ** 2] * 3
            + [rotation_prior_std_rad ** 2] * 3, dtype=float)
        identity = np.asarray((1.0, 0.0, 0.0, 0.0), dtype=float)
        states = {
            "payload": PoseEstimate(
                np.asarray(self.scene.start_position, dtype=float),
                identity.copy(), covariance.copy()),
            "goal": PoseEstimate(
                np.asarray(self.scene.goal_position, dtype=float),
                identity.copy(), covariance.copy()),
        }
        for entity in self.scene.environment_entities:
            states[entity.entity_id] = PoseEstimate(
                np.asarray(entity.position, dtype=float), identity.copy(),
                covariance.copy())
        return states

    def _set_states(self, states: Mapping[str, PoseEstimate]) -> None:
        expected = {"payload", "goal"} | set(self.environment)
        if set(states) != expected:
            raise ValueError(
                f"pose-state entities differ: expected {sorted(expected)}, "
                f"received {sorted(states)}")
        payload = states["payload"]
        set_payload_pose(
            self.model, self.data, payload.translation_m,
            payload.quaternion_wxyz)

        goal = states["goal"]
        goal_body = self.model.body("goal").id
        self.model.body_pos[goal_body] = goal.translation_m
        self.model.body_quat[goal_body] = goal.quaternion_wxyz

        for entity_id, entity in self.environment.items():
            pose = states[entity_id]
            if entity.movable:
                joint = self.model.joint(f"{entity_id}_joint").id
                address = int(self.model.jnt_qposadr[joint])
                self.data.qpos[address:address + 3] = pose.translation_m
                self.data.qpos[address + 3:address + 7] = pose.quaternion_wxyz
            else:
                for geom_name in self.entity_geoms[entity_id]:
                    geom = self.model.geom(geom_name).id
                    self.model.geom_pos[geom] = pose.translation_m
                    self.model.geom_quat[geom] = pose.quaternion_wxyz
        self.data.qvel[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)

    def margins(self, states: Mapping[str, PoseEstimate]) -> Dict[str, float]:
        self._set_states(states)
        evidence = extract_mujoco_evidence(
            self.model, self.data, self.specification)
        return {
            predicate_id: float(evaluate_predicate(
                predicate, evidence).normalized_margin)
            for predicate_id, predicate in self.predicates.items()}

    def pair_separations(
        self,
        states: Mapping[str, PoseEstimate],
    ) -> Dict[str, float]:
        self._set_states(states)
        distances: Dict[str, float] = {}
        payload_geoms = self.entity_geoms.get("payload")
        if payload_geoms is None:
            payload_geoms = tuple(
                self.model.geom(index).name
                for index in range(self.model.ngeom)
                if int(self.model.geom_bodyid[index]) ==
                self.model.body("payload").id)
        for entity_id, geom_names in self.entity_geoms.items():
            if entity_id == "payload":
                continue
            values = []
            for payload_geom in payload_geoms:
                for counterpart_geom in geom_names:
                    values.append(float(self.mujoco.mj_geomDistance(
                        self.model, self.data,
                        self.model.geom(payload_geom).id,
                        self.model.geom(counterpart_geom).id,
                        10.0, None)))
            distances[entity_id] = min(values)
        return distances


def _propagate_payload(
    state: PoseEstimate,
    sample: Mapping,
    *,
    translation_process_std_m: float,
    rotation_process_std_rad: float,
) -> PoseEstimate:
    action = sample.get("base_action")
    if not isinstance(action, dict) or action.get("kind") != "cartesian_delta":
        raise ValueError(
            "compositional point-state propagation requires a Cartesian delta")
    values = np.asarray(action.get("values"), dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError(
            "compositional point-state propagation requires a 6D "
            "translation/rotation-vector action")
    quaternion = _unit_quaternion(_quaternion_multiply(
        _rotation_vector_to_quaternion(values[3:]),
        state.quaternion_wxyz))
    covariance = np.asarray(state.covariance_diagonal, dtype=float) + np.asarray(
        [translation_process_std_m ** 2] * 3
        + [rotation_process_std_rad ** 2] * 3)
    return PoseEstimate(
        np.asarray(state.translation_m, dtype=float) + values[:3],
        quaternion, covariance)


def _linearized_standard_deviation(
    states: Mapping[str, PoseEstimate],
    entity_ids: Sequence[str],
    function: Callable[[Mapping[str, PoseEstimate]], float],
    *,
    floor: float,
) -> float:
    variance = 0.0
    for entity_id in dict.fromkeys(entity_ids):
        pose = states[entity_id]
        covariance = np.asarray(pose.covariance_diagonal, dtype=float)
        for axis, axis_variance in enumerate(covariance):
            if axis_variance <= 0:
                continue
            standard_deviation = math.sqrt(float(axis_variance))
            minimum_step = 1e-6 if axis < 3 else 1e-5
            step = max(standard_deviation, minimum_step)
            plus: MutableMapping[str, PoseEstimate] = dict(states)
            minus: MutableMapping[str, PoseEstimate] = dict(states)
            plus[entity_id] = _perturb_pose(pose, axis, step)
            minus[entity_id] = _perturb_pose(pose, axis, -step)
            derivative = (float(function(plus)) - float(function(minus))) / (
                2.0 * step)
            variance += derivative ** 2 * float(axis_variance)
    return max(math.sqrt(max(variance, 0.0)), floor)


def _contact_identity_probabilities(
    evaluator: CompositionalPoseEvaluator,
    states: Mapping[str, PoseEstimate],
    *,
    standard_deviation_floor_m: float,
) -> Dict[str, float]:
    distances = evaluator.pair_separations(states)
    log_no_contact: Dict[str, float] = {}
    log_contact: Dict[str, float] = {}
    for entity_id, distance in distances.items():
        standard_deviation = _linearized_standard_deviation(
            states, ("payload", entity_id),
            lambda candidate, target=entity_id: evaluator.pair_separations(
                candidate)[target],
            floor=standard_deviation_floor_m)
        probability = float(np.clip(
            _normal_probability_negative(distance, standard_deviation),
            1e-12, 1.0 - 1e-12))
        log_contact[entity_id] = math.log(probability)
        log_no_contact[entity_id] = math.log1p(-probability)
    total_no_contact = sum(log_no_contact.values())
    scores = {"none": total_no_contact}
    for entity_id in distances:
        scores[entity_id] = (
            log_contact[entity_id]
            + total_no_contact - log_no_contact[entity_id])
    maximum = max(scores.values())
    weights = {key: math.exp(value - maximum) for key, value in scores.items()}
    total = sum(weights.values())
    return {key: value / total for key, value in sorted(weights.items())}


def predict_compositional_point_state_sequence(
    observation: Mapping,
    program: Mapping,
    scene: CompositionalPhysicsScene,
    *,
    translation_process_std_m: float = 0.0005,
    rotation_process_std_rad: float = 0.005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    """Predict task-ID-free margins from variable-entity SE(3) point state."""

    for value, name in (
        (translation_process_std_m, "translation_process_std_m"),
        (rotation_process_std_rad, "rotation_process_std_rad"),
        (normalized_std_floor, "normalized_std_floor"),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    validate_program(program)
    validate_observation_sequence(observation, program)
    evaluator = CompositionalPoseEvaluator(scene)
    tolerances = {
        predicate["predicate_id"]: float(predicate["tolerance"]["value"])
        for stage in program["stages"] for predicate in stage["predicates"]}
    minimum_tolerance = min(tolerances.values())
    state_sequence = estimate_compositional_pose_state_sequence(
        observation, scene,
        translation_prior_std_m=2.0 * minimum_tolerance,
        rotation_prior_std_rad=0.05,
        translation_process_std_m=translation_process_std_m,
        rotation_process_std_rad=rotation_process_std_rad)
    tracker = _StageTracker(program)
    predictions = []
    predicates = evaluator.predicates
    for sample, states in zip(observation["samples"], state_sequence):
        margins = evaluator.margins(states)
        active, active_stages = tracker.step(margins)
        beliefs = []
        for predicate_id, predicate in predicates.items():
            mean = margins[predicate_id]
            standard_deviation = _linearized_standard_deviation(
                states, predicate["entities"],
                lambda candidate, target=predicate_id: evaluator.margins(
                    candidate)[target],
                floor=normalized_std_floor)
            probability_active = float(active[predicate_id])
            beliefs.append({
                "predicate_id": predicate_id,
                "probability_active": probability_active,
                "probability_violation": (
                    probability_active * _normal_probability_negative(
                        mean, standard_deviation)),
                "normalized_margin_mean": mean,
                "normalized_margin_std": standard_deviation,
            })
        predictions.append({
            "sample_index": int(sample["sample_index"]),
            "stage_id": (
                "+".join(active_stages) if active_stages else "none_active"),
            "predicate_beliefs": beliefs,
            "contact_identity_probabilities": (
                _contact_identity_probabilities(
                    evaluator, states,
                    standard_deviation_floor_m=translation_process_std_m)),
        })
    return predictions


def estimate_compositional_pose_state_sequence(
    observation: Mapping,
    scene: CompositionalPhysicsScene,
    *,
    translation_prior_std_m: float,
    rotation_prior_std_rad: float,
    translation_process_std_m: float = 0.0005,
    rotation_process_std_rad: float = 0.005,
) -> list[Dict[str, PoseEstimate]]:
    """Return the exact deployment-visible pose state used by the baseline.

    This helper deliberately has no program-label or privileged-label input.
    It lets matched learned baselines consume the same pose estimate rather
    than reimplementing a subtly different filter.
    """

    for value, name in (
        (translation_prior_std_m, "translation_prior_std_m"),
        (rotation_prior_std_rad, "rotation_prior_std_rad"),
        (translation_process_std_m, "translation_process_std_m"),
        (rotation_process_std_rad, "rotation_process_std_rad"),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    evaluator = CompositionalPoseEvaluator(scene)
    states = evaluator.initial_states(
        translation_prior_std_m=translation_prior_std_m,
        rotation_prior_std_rad=rotation_prior_std_rad)
    sequence = []
    for sample in observation["samples"]:
        states["payload"] = _propagate_payload(
            states["payload"], sample,
            translation_process_std_m=translation_process_std_m,
            rotation_process_std_rad=rotation_process_std_rad)
        vision = sample.get("vision") or {}
        for entity_id in states:
            measurement = fuse_entity_pose(vision, entity_id)
            if measurement is not None:
                states[entity_id] = measurement
        sequence.append(dict(states))
    return sequence


def export_compositional_point_state_beliefs(
    corpus_root: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    translation_process_std_m: float = 0.0005,
    rotation_process_std_rad: float = 0.005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    """Run inference first, then pair predictions with evaluation-only labels."""

    root = Path(corpus_root).expanduser().resolve()
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    manifest = _json(root / "estimator_manifest.json")
    if manifest.get("observation_model", {}).get("variable_entity_graph") is not True:
        raise ValueError("baseline requires a variable-entity compositional corpus")
    requested = set(partitions)
    if not requested or not requested <= {"train", "validation", "test"}:
        raise ValueError("partitions must be drawn from train/validation/test")
    exported = []
    for item in manifest["cases"]:
        if item["partition"] not in requested:
            continue
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = compositional_scene_from_mapping(
            _json(root / item["scene_path"]), program)
        predictions = predict_compositional_point_state_sequence(
            observation, program, scene,
            translation_process_std_m=translation_process_std_m,
            rotation_process_std_rad=rotation_process_std_rad,
            normalized_std_floor=normalized_std_floor)

        # Privileged data is opened only after inference for this case.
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
                    f"{item['case_id']}:waypoint_"
                    f"{prediction['sample_index']:04d}"),
                "program_id": program["program_id"],
                "stage_id": prediction["stage_id"],
                "partition": item["partition"],
                "prediction": {
                    "predicate_beliefs": prediction["predicate_beliefs"],
                    "contact_identity_probabilities": (
                        prediction["contact_identity_probabilities"]),
                },
                "truth": {
                    "predicates": [{
                        "predicate_id": predicate_id,
                        "active": bool(value["active"]),
                        "violated": bool(
                            value["active"] and value["normalized_margin"] < 0),
                        "normalized_margin": float(value["normalized_margin"]),
                    } for predicate_id, value in truth_waypoint["margins"].items()],
                    "contact_identity": str(
                        truth_waypoint["native_contact"]["identity"]),
                },
            }
            validate_sample(sample)
            exported.append(sample)
    if not exported:
        raise ValueError("no samples matched requested partitions")
    return exported


def score_compositional_point_state(
    samples: Sequence[Mapping],
) -> dict:
    """Score overall and per-partition metrics without pooling away holdouts."""

    result = {"all": score_samples(samples), "partitions": {}}
    for partition in ("train", "validation", "test"):
        selected = [item for item in samples if item.get("partition") == partition]
        if selected:
            result["partitions"][partition] = score_samples(selected)
    return result
