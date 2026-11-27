"""Matched implicit-history baseline for variable-entity precision graphs.

Two shared GRUs consume deployment-visible SE(3), action and proprioceptive
history.  One head is shared over predicates and predicts a margin residual,
margin scale and log-odds residuals for activation and violation.  A second
head predicts a log-odds residual over the geometry point-state contact prior
and is normalized across the variable entity set at each sample.  Anchoring
the classifier heads makes this a fair history comparison: temporal evidence
may correct the analytical point state, but the learned heads cannot silently
discard that deployment-visible geometric evidence merely by learning class
priors from the training split.

The model has no task, case, stage, predicate or entity identifier features.
It is a strong raw-history comparison for the explicit active-constraint
belief hypothesis, not the proposed method.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np

from .belief_metrics import validate_sample
from .compositional_mujoco import (
    CompositionalPhysicsScene,
    compositional_scene_from_mapping,
)
from .compositional_point_state_baseline import (
    PoseEstimate,
    _quaternion_inverse,
    _quaternion_multiply,
    _quaternion_to_rotation_vector,
    estimate_compositional_pose_state_sequence,
    predict_compositional_point_state_sequence,
    score_compositional_point_state,
)
from .estimator_corpus import audit_estimator_corpus
from .compositional_interaction_modes import (
    program_translation_precision_scale_m,
)
from .geometry_history_baseline import (
    ACTION_KINDS,
    ACTIVATION_MODES,
    EVALUATORS,
    PREDICATE_TYPES,
    TERMINAL_ROLES,
    _predicate_static,
)


GEOMETRY_KINDS = (
    "none", "sphere", "box", "cylinder", "capsule", "ellipsoid",
    "composite_cross",
)
ENTITY_ROLES = ("none", "manipulated", "target", "environment")
MAX_SCOPE_ENTITIES = 2
CONTACT_MOTION_WINDOW_S = 0.1


def _json(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _one_hot(value: str, vocabulary: Sequence[str], name: str) -> list[float]:
    if value not in vocabulary:
        raise ValueError(f"unknown frozen {name}: {value}")
    return [float(value == candidate) for candidate in vocabulary]


def _padded_six(value: object, name: str) -> tuple[list[float], float]:
    if value is None:
        return [0.0] * 6, 0.0
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or not np.isfinite(array).all() or len(array) > 6:
        raise ValueError(f"{name} must be a finite vector of at most length six")
    result = np.zeros(6, dtype=float)
    result[:len(array)] = array
    return result.tolist(), 1.0


def _visibility(sample: Mapping) -> Dict[str, int]:
    result = {}
    for item in (sample.get("vision") or {}).get("entity_hypotheses", []):
        entity_id = str(item["entity_id"])
        if entity_id in result:
            raise ValueError(f"duplicate entity observation: {entity_id}")
        result[entity_id] = len(item.get("hypotheses", ()))
    return result


def _entity_metadata(
    program: Mapping,
    scene: CompositionalPhysicsScene,
) -> Dict[str, dict]:
    roles = {
        str(item["entity_id"]): str(item["role"])
        for item in program["entities"]}
    result = {
        "payload": {
            "role": roles["payload"], "movable": True,
            "geometry_kind": scene.payload_primitive.kind,
            "geometry_size": scene.payload_primitive.size,
        },
        "goal": {
            "role": roles["goal"], "movable": False,
            "geometry_kind": "box", "geometry_size": (0.05, 0.05, 0.008),
        },
    }
    for entity in scene.environment_entities:
        result[entity.entity_id] = {
            "role": roles[entity.entity_id], "movable": entity.movable,
            "geometry_kind": entity.geometry_kind,
            "geometry_size": entity.geometry_size,
        }
    return result


def _relative_pose_features(
    entity_id: str | None,
    states: Mapping[str, PoseEstimate],
    visibility: Mapping[str, int],
    metadata: Mapping[str, Mapping],
) -> list[float]:
    if entity_id is None:
        return [0.0] * (len(ENTITY_ROLES) + 3 + 3 + 6 + 2)
    pose = states[entity_id]
    payload = states["payload"]
    relative_translation = (
        np.asarray(pose.translation_m) - np.asarray(payload.translation_m))
    relative_rotation = _quaternion_to_rotation_vector(_quaternion_multiply(
        pose.quaternion_wxyz,
        _quaternion_inverse(payload.quaternion_wxyz)))
    covariance = np.asarray(pose.covariance_diagonal, dtype=float)
    if entity_id != "payload":
        covariance = covariance + np.asarray(
            payload.covariance_diagonal, dtype=float)
    count = int(visibility.get(entity_id, 0))
    return [
        *_one_hot(str(metadata[entity_id]["role"]), ENTITY_ROLES, "entity role"),
        *relative_translation.tolist(),
        *relative_rotation.tolist(),
        *np.sqrt(covariance).tolist(),
        float(count > 0), float(count),
    ]


def _pose_increment(
    current_translation: Sequence[float],
    current_quaternion: Sequence[float],
    previous_translation: Sequence[float],
    previous_quaternion: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    translation = (
        np.asarray(current_translation, dtype=float)
        - np.asarray(previous_translation, dtype=float))
    rotation = _quaternion_to_rotation_vector(_quaternion_multiply(
        current_quaternion, _quaternion_inverse(previous_quaternion)))
    return translation, rotation


def _candidate_motion_features(
    entity_id: str,
    states: Mapping[str, PoseEstimate],
    previous_states: Mapping[str, PoseEstimate] | None,
    delta_time_s: float,
) -> list[float]:
    """Deployment-visible causal relative and counterpart increments."""

    # Relative increment (6), its std (6), candidate world increment (6), its
    # std (6), delta time and a history-present bit.
    feature_count = 6 + 6 + 6 + 6 + 2
    if entity_id == "none" or previous_states is None:
        return [0.0] * feature_count
    candidate = states[entity_id]
    candidate_previous = previous_states[entity_id]
    payload = states["payload"]
    payload_previous = previous_states["payload"]

    relative_translation = (
        np.asarray(candidate.translation_m, dtype=float)
        - np.asarray(payload.translation_m, dtype=float))
    relative_translation_previous = (
        np.asarray(candidate_previous.translation_m, dtype=float)
        - np.asarray(payload_previous.translation_m, dtype=float))
    relative_quaternion = _quaternion_multiply(
        candidate.quaternion_wxyz,
        _quaternion_inverse(payload.quaternion_wxyz))
    relative_quaternion_previous = _quaternion_multiply(
        candidate_previous.quaternion_wxyz,
        _quaternion_inverse(payload_previous.quaternion_wxyz))
    relative_delta, relative_rotation_delta = _pose_increment(
        relative_translation, relative_quaternion,
        relative_translation_previous, relative_quaternion_previous)
    candidate_delta, candidate_rotation_delta = _pose_increment(
        candidate.translation_m, candidate.quaternion_wxyz,
        candidate_previous.translation_m,
        candidate_previous.quaternion_wxyz)

    relative_variance = (
        np.asarray(candidate.covariance_diagonal, dtype=float)
        + np.asarray(candidate_previous.covariance_diagonal, dtype=float)
        + np.asarray(payload.covariance_diagonal, dtype=float)
        + np.asarray(payload_previous.covariance_diagonal, dtype=float))
    candidate_variance = (
        np.asarray(candidate.covariance_diagonal, dtype=float)
        + np.asarray(candidate_previous.covariance_diagonal, dtype=float))
    return [
        *relative_delta.tolist(), *relative_rotation_delta.tolist(),
        *np.sqrt(relative_variance).tolist(),
        *candidate_delta.tolist(), *candidate_rotation_delta.tolist(),
        *np.sqrt(candidate_variance).tolist(),
        float(delta_time_s), 1.0,
    ]


def _dynamics_features(
    sample: Mapping,
    previous_time: float | None,
) -> list[float]:
    action = sample.get("base_action")
    if action is None:
        action_values = [0.0] * 6
        action_kind = "other"
        action_present = 0.0
    else:
        raw = np.asarray(action.get("values"), dtype=float)
        if raw.shape != (6,) or not np.isfinite(raw).all():
            raise ValueError("compositional history requires finite 6D actions")
        action_values = raw.tolist()
        action_kind = str(action.get("kind", "other"))
        action_present = 1.0
    proprioception = sample.get("proprioception") or {}
    q, q_present = _padded_six(proprioception.get("q"), "q")
    dq, dq_present = _padded_six(proprioception.get("dq"), "dq")
    tracking, tracking_present = _padded_six(
        proprioception.get("tracking_error"), "tracking_error")
    wrench, wrench_present = _padded_six(
        proprioception.get("wrench"), "wrench")
    timestamp = float(sample["timestamp_s"])
    delta_time = 0.0 if previous_time is None else timestamp - previous_time
    if not math.isfinite(delta_time) or delta_time < 0:
        raise ValueError("observation timestamps must be monotonic")
    visibility = _visibility(sample)
    return [
        *_one_hot(action_kind, ACTION_KINDS, "action kind"),
        *action_values, float(np.linalg.norm(action_values)), action_present,
        *q, q_present, *dq, dq_present,
        *tracking, tracking_present, *wrench, wrench_present,
        delta_time, float(len(visibility)), float(sum(visibility.values())),
    ]


def _static_feature_names() -> list[str]:
    names = [f"predicate_type:{value}" for value in PREDICATE_TYPES]
    names += [f"evaluator:{value}" for value in EVALUATORS]
    names += [f"activation:{value}" for value in ACTIVATION_MODES]
    names += [f"terminal_role:{value}" for value in TERMINAL_ROLES]
    names += [
        "hard", "log10_tolerance_m", "entity_count", "predecessor_count",
        "terminal_success_member",
    ]
    names += [
        "action_primitive:cartesian_delta",
        "action_primitive:guarded_delta",
        "action_primitive:tangent_delta",
    ]
    return names


def predicate_feature_names() -> list[str]:
    names = _static_feature_names()
    names += [
        "point_margin_mean", "point_margin_std", "point_probability_active",
        "point_probability_violation",
    ]
    for slot in range(MAX_SCOPE_ENTITIES):
        prefix = f"scope_{slot}:"
        names += [prefix + f"role:{value}" for value in ENTITY_ROLES]
        names += [prefix + f"relative_translation_{axis}" for axis in "xyz"]
        names += [prefix + f"relative_rotation_{axis}" for axis in "xyz"]
        names += [prefix + f"std_{index}" for index in range(6)]
        names += [prefix + "visible", prefix + "hypothesis_count"]
    names += _dynamics_feature_names()
    return names


def _dynamics_feature_names() -> list[str]:
    names = [f"action_kind:{value}" for value in ACTION_KINDS]
    names += [f"action_{index}" for index in range(6)]
    names += ["action_norm", "action_present"]
    for source in ("q", "dq", "tracking_error", "wrench"):
        names += [f"{source}_{index}" for index in range(6)]
        names += [f"{source}_present"]
    names += ["delta_time_s", "visible_entity_count", "hypothesis_count"]
    return names


def contact_feature_names() -> list[str]:
    names = ["point_contact_probability"]
    names += [f"candidate_role:{value}" for value in ENTITY_ROLES]
    names += ["candidate_movable"]
    names += [
        "candidate_log10_response_scale_m",
        "candidate_response_scale_present",
    ]
    names += [f"candidate_geometry:{value}" for value in GEOMETRY_KINDS]
    names += [f"candidate_size_{index}" for index in range(3)]
    names += ["candidate_is_none"]
    names += [f"candidate_relative_translation_{axis}" for axis in "xyz"]
    names += [f"candidate_relative_rotation_{axis}" for axis in "xyz"]
    names += [f"candidate_std_{index}" for index in range(6)]
    names += ["candidate_visible", "candidate_hypothesis_count"]
    names += [
        f"candidate_relative_delta_translation_{axis}" for axis in "xyz"]
    names += [
        f"candidate_relative_delta_rotation_{axis}" for axis in "xyz"]
    names += [f"candidate_relative_delta_std_{index}" for index in range(6)]
    names += [
        f"candidate_world_delta_translation_{axis}" for axis in "xyz"]
    names += [
        f"candidate_world_delta_rotation_{axis}" for axis in "xyz"]
    names += [f"candidate_world_delta_std_{index}" for index in range(6)]
    names += [
        "candidate_motion_delta_time_s", "candidate_motion_history_present"]
    names += [
        f"candidate_window_100ms_relative_delta_translation_{axis}"
        for axis in "xyz"]
    names += [
        f"candidate_window_100ms_relative_delta_rotation_{axis}"
        for axis in "xyz"]
    names += [
        f"candidate_window_100ms_relative_delta_std_{index}"
        for index in range(6)]
    names += [
        f"candidate_window_100ms_world_delta_translation_{axis}"
        for axis in "xyz"]
    names += [
        f"candidate_window_100ms_world_delta_rotation_{axis}"
        for axis in "xyz"]
    names += [
        f"candidate_window_100ms_world_delta_std_{index}"
        for index in range(6)]
    names += [
        "candidate_window_100ms_delta_time_s",
        "candidate_window_100ms_history_present",
    ]
    names += _dynamics_feature_names()
    return names


def _candidate_descriptor(
    entity_id: str,
    metadata: Mapping[str, Mapping],
    response_scale_m: float,
) -> list[float]:
    if entity_id == "none":
        return [
            *_one_hot("none", ENTITY_ROLES, "entity role"), 0.0,
            0.0, 0.0,
            *_one_hot("none", GEOMETRY_KINDS, "geometry kind"),
            0.0, 0.0, 0.0, 1.0,
        ]
    item = metadata[entity_id]
    size = np.zeros(3, dtype=float)
    raw_size = np.asarray(item["geometry_size"], dtype=float)
    size[:min(3, len(raw_size))] = raw_size[:3]
    return [
        *_one_hot(str(item["role"]), ENTITY_ROLES, "entity role"),
        float(item["movable"]),
        (math.log10(response_scale_m) if item["movable"] else 0.0),
        float(item["movable"]),
        *_one_hot(str(item["geometry_kind"]), GEOMETRY_KINDS, "geometry kind"),
        *size.tolist(), 0.0,
    ]


def _predicate_by_id(program: Mapping) -> Dict[str, Mapping]:
    return {
        predicate["predicate_id"]: predicate
        for stage in program["stages"] for predicate in stage["predicates"]}


@dataclass
class CompositionalHistoryCase:
    case_id: str
    partition: str
    program_id: str
    stage_ids: list[str]
    predicate_features: Dict[str, np.ndarray]
    point_margins: Dict[str, np.ndarray]
    point_margin_stds: Dict[str, np.ndarray]
    point_active_probabilities: Dict[str, np.ndarray]
    point_violation_probabilities: Dict[str, np.ndarray]
    contact_candidates: list[str]
    contact_features: np.ndarray
    predicate_targets: Dict[str, np.ndarray] | None = None
    contact_targets: np.ndarray | None = None


def build_compositional_history_case(
    root: Path,
    item: Mapping,
    *,
    read_labels: bool,
    translation_process_std_m: float = 0.0005,
    rotation_process_std_rad: float = 0.005,
    normalized_std_floor: float = 0.05,
) -> CompositionalHistoryCase:
    """Materialize deployment features before optionally opening labels."""

    root = Path(root)
    program = _json(root / item["program_path"])
    observation = _json(root / item["observation_path"])
    scene = compositional_scene_from_mapping(
        _json(root / item["scene_path"]), program)
    tolerances = [
        float(predicate["tolerance"]["value"])
        for stage in program["stages"] for predicate in stage["predicates"]]
    response_scale_m = program_translation_precision_scale_m(program)
    states = estimate_compositional_pose_state_sequence(
        observation, scene,
        translation_prior_std_m=2.0 * min(tolerances),
        rotation_prior_std_rad=0.05,
        translation_process_std_m=translation_process_std_m,
        rotation_process_std_rad=rotation_process_std_rad)
    point = predict_compositional_point_state_sequence(
        observation, program, scene,
        translation_process_std_m=translation_process_std_m,
        rotation_process_std_rad=rotation_process_std_rad,
        normalized_std_floor=normalized_std_floor)
    metadata = _entity_metadata(program, scene)
    predicates = _predicate_by_id(program)
    point_by_sample = [{
        belief["predicate_id"]: belief
        for belief in prediction["predicate_beliefs"]}
        for prediction in point]
    dynamics = []
    previous_time = None
    timestamps = [
        float(sample["timestamp_s"]) for sample in observation["samples"]]
    for sample in observation["samples"]:
        dynamics.append(_dynamics_features(sample, previous_time))
        previous_time = float(sample["timestamp_s"])
    motion_window_previous = []
    for index, timestamp in enumerate(timestamps):
        target = timestamp - CONTACT_MOTION_WINDOW_S
        available = [
            previous for previous in range(index)
            if timestamps[previous] <= target + 1e-12]
        motion_window_previous.append(available[-1] if available else None)

    predicate_features = {}
    point_margins = {}
    point_margin_stds = {}
    point_active_probabilities = {}
    point_violation_probabilities = {}
    for predicate_id, predicate in predicates.items():
        if len(predicate["entities"]) > MAX_SCOPE_ENTITIES:
            raise ValueError("history baseline supports at most two scoped entities")
        static = _predicate_static(program, predicate_id)
        rows = []
        for index, (sample, state) in enumerate(zip(
                observation["samples"], states)):
            belief = point_by_sample[index][predicate_id]
            visibility = _visibility(sample)
            slots = []
            for slot in range(MAX_SCOPE_ENTITIES):
                entity_id = (
                    str(predicate["entities"][slot])
                    if slot < len(predicate["entities"]) else None)
                slots.extend(_relative_pose_features(
                    entity_id, state, visibility, metadata))
            rows.append(np.concatenate((static, np.asarray([
                belief["normalized_margin_mean"],
                belief["normalized_margin_std"],
                belief["probability_active"],
                belief["probability_violation"],
            ], dtype=float), np.asarray(slots), np.asarray(dynamics[index]))))
        value = np.stack(rows)
        if value.shape[1] != len(predicate_feature_names()):
            raise AssertionError("predicate history feature contract violated")
        predicate_features[predicate_id] = value
        point_margins[predicate_id] = np.asarray([
            row[predicate_id]["normalized_margin_mean"]
            for row in point_by_sample], dtype=float)
        point_margin_stds[predicate_id] = np.asarray([
            row[predicate_id]["normalized_margin_std"]
            for row in point_by_sample], dtype=float)
        point_active_probabilities[predicate_id] = np.asarray([
            row[predicate_id]["probability_active"]
            for row in point_by_sample], dtype=float)
        point_violation_probabilities[predicate_id] = np.asarray([
            row[predicate_id]["probability_violation"]
            for row in point_by_sample], dtype=float)

    contact_candidates = [
        "none", "goal", *sorted(
            entity.entity_id for entity in scene.environment_entities)]
    contact_rows = []
    for candidate in contact_candidates:
        rows = []
        for index, (sample, state) in enumerate(zip(
                observation["samples"], states)):
            visibility = _visibility(sample)
            point_probability = float(
                point[index]["contact_identity_probabilities"][candidate])
            relative = (
                [0.0] * (len(ENTITY_ROLES) + 3 + 3 + 6 + 2)
                if candidate == "none" else
                _relative_pose_features(
                    candidate, state, visibility, metadata))
            # Candidate role is already present in its static descriptor, so
            # remove the role prefix from the relative-state block.
            relative = relative[len(ENTITY_ROLES):]
            delta_time = (
                0.0 if index == 0 else
                float(observation["samples"][index]["timestamp_s"])
                - float(observation["samples"][index - 1]["timestamp_s"]))
            motion = _candidate_motion_features(
                candidate, state,
                None if index == 0 else states[index - 1], delta_time)
            window_previous = motion_window_previous[index]
            window_delta_time = (
                0.0 if window_previous is None else
                timestamps[index] - timestamps[window_previous])
            window_motion = _candidate_motion_features(
                candidate, state,
                None if window_previous is None else states[window_previous],
                window_delta_time)
            rows.append(np.asarray([
                point_probability,
                *_candidate_descriptor(
                    candidate, metadata, response_scale_m),
                *relative,
                *motion,
                *window_motion,
                *dynamics[index],
            ], dtype=float))
        contact_rows.append(np.stack(rows))
    contact_features = np.stack(contact_rows)
    if contact_features.shape[2] != len(contact_feature_names()):
        raise AssertionError("contact history feature contract violated")

    result = CompositionalHistoryCase(
        case_id=str(item["case_id"]), partition=str(item["partition"]),
        program_id=str(program["program_id"]),
        stage_ids=[row["stage_id"] for row in point],
        predicate_features=predicate_features,
        point_margins=point_margins,
        point_margin_stds=point_margin_stds,
        point_active_probabilities=point_active_probabilities,
        point_violation_probabilities=point_violation_probabilities,
        contact_candidates=contact_candidates,
        contact_features=contact_features)
    if not read_labels:
        return result

    labels = _json(root / item["privileged_labels_path"])["waypoints"]
    if len(labels) != len(point):
        raise ValueError(f"case {item['case_id']} label length mismatch")
    result.predicate_targets = {
        predicate_id: np.asarray([[
            float(row["margins"][predicate_id]["normalized_margin"]),
            float(bool(row["margins"][predicate_id]["active"])),
            float(bool(row["margins"][predicate_id]["active"]) and
                  float(row["margins"][predicate_id]["normalized_margin"]) < 0),
        ] for row in labels], dtype=float)
        for predicate_id in predicates}
    result.contact_targets = np.asarray([
        contact_candidates.index(str(row["native_contact"]["identity"]))
        for row in labels], dtype=np.int64)
    return result


def _predicate_model(torch, input_size: int, hidden_size: int):
    class PredicateHistoryGRU(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(
                input_size=input_size, hidden_size=hidden_size,
                batch_first=True)
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, hidden_size), torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, 4))

        def forward(self, value):
            encoded, _ = self.gru(value)
            return self.head(encoded)

    return PredicateHistoryGRU()


def _contact_model(torch, input_size: int, hidden_size: int):
    class CandidateContactGRU(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(
                input_size=input_size, hidden_size=hidden_size,
                batch_first=True)
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, hidden_size), torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, 1))

        def forward(self, value):
            encoded, _ = self.gru(value)
            return self.head(encoded)[..., 0]

    return CandidateContactGRU()


def _probability_logit(value: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
    """Convert a deployment probability to finite anchoring log odds."""

    probability = np.clip(np.asarray(value, dtype=float), epsilon, 1.0 - epsilon)
    return np.log(probability) - np.log1p(-probability)


def train_and_export_compositional_history(
    corpus_root: Path,
    model_path: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    seed: int = 0,
    hidden_size: int = 32,
    epochs: int = 120,
    learning_rate: float = 1e-3,
    margin_std_floor: float = 0.05,
    translation_process_std_m: float = 0.0005,
    rotation_process_std_rad: float = 0.005,
) -> tuple[list[dict], dict]:
    """Train on train histories, freeze, then open held-out labels."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("PyTorch is required for the history baseline") from error
    root = Path(corpus_root).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    if model_path.exists():
        raise FileExistsError(f"model artifact already exists: {model_path}")
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    requested = set(partitions)
    if not requested or not requested <= {"validation", "test"}:
        raise ValueError("history evaluation partitions must be validation/test")
    if (type(seed) is not int or type(hidden_size) is not int or hidden_size < 4
            or type(epochs) is not int or epochs < 1
            or not math.isfinite(learning_rate) or learning_rate <= 0
            or not math.isfinite(margin_std_floor) or margin_std_floor <= 0):
        raise ValueError("invalid history baseline hyperparameters")
    manifest = _json(root / "estimator_manifest.json")
    if manifest.get("observation_model", {}).get("variable_entity_graph") is not True:
        raise ValueError("history baseline requires a variable-entity corpus")
    train_items = [
        item for item in manifest["cases"] if item["partition"] == "train"]
    evaluation_items = [
        item for item in manifest["cases"]
        if item["partition"] in requested]
    training = [build_compositional_history_case(
        root, item, read_labels=True,
        translation_process_std_m=translation_process_std_m,
        rotation_process_std_rad=rotation_process_std_rad,
        normalized_std_floor=margin_std_floor) for item in train_items]
    if not training or not evaluation_items:
        raise ValueError("history baseline needs train and evaluation cases")

    predicate_matrix = np.concatenate([
        value for case in training for value in case.predicate_features.values()],
        axis=0)
    predicate_mean = predicate_matrix.mean(axis=0)
    predicate_std = predicate_matrix.std(axis=0)
    predicate_std[predicate_std < 1e-8] = 1.0
    contact_matrix = np.concatenate([
        case.contact_features.reshape(-1, case.contact_features.shape[-1])
        for case in training], axis=0)
    contact_mean = contact_matrix.mean(axis=0)
    contact_std = contact_matrix.std(axis=0)
    contact_std[contact_std < 1e-8] = 1.0
    residuals = np.concatenate([
        case.predicate_targets[predicate_id][:, 0]
        - case.point_margins[predicate_id]
        for case in training for predicate_id in case.predicate_features])
    residual_mean = float(np.mean(residuals))
    residual_std = max(float(np.std(residuals)), 1e-6)
    none_count = sum(int(np.sum(case.contact_targets == 0)) for case in training)
    contact_count = sum(int(np.sum(case.contact_targets != 0)) for case in training)
    if none_count == 0 or contact_count == 0:
        raise ValueError("contact baseline requires contact and no-contact support")
    event_weights = np.asarray([
        1.0 / math.sqrt(none_count), 1.0 / math.sqrt(contact_count)],
        dtype=float)
    event_weights /= event_weights.mean()

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    predicate_model = _predicate_model(
        torch, len(predicate_feature_names()), hidden_size)
    contact_model = _contact_model(
        torch, len(contact_feature_names()), hidden_size)
    optimizer = torch.optim.Adam(
        list(predicate_model.parameters()) + list(contact_model.parameters()),
        lr=learning_rate)
    binary = torch.nn.BCEWithLogitsLoss()
    losses = []
    predicate_model.train()
    contact_model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        predicate_loss = torch.zeros((), dtype=torch.float32)
        predicate_count = 0
        contact_loss = torch.zeros((), dtype=torch.float32)
        for case in training:
            for predicate_id, features in case.predicate_features.items():
                value = torch.as_tensor(
                    (features - predicate_mean) / predicate_std,
                    dtype=torch.float32).unsqueeze(0)
                target = torch.as_tensor(
                    case.predicate_targets[predicate_id], dtype=torch.float32)
                output = predicate_model(value)[0]
                target_residual = (
                    target[:, 0]
                    - torch.as_tensor(
                        case.point_margins[predicate_id], dtype=torch.float32)
                    - residual_mean) / residual_std
                mean = output[:, 0]
                log_std = torch.clamp(output[:, 1], -4.0, 4.0)
                predicate_loss = predicate_loss + torch.mean(
                    log_std + 0.5 * ((target_residual - mean) /
                                     torch.exp(log_std)) ** 2)
                active_logit = output[:, 2] + torch.as_tensor(
                    _probability_logit(
                        case.point_active_probabilities[predicate_id]),
                    dtype=torch.float32)
                violation_logit = output[:, 3] + torch.as_tensor(
                    _probability_logit(
                        case.point_violation_probabilities[predicate_id]),
                    dtype=torch.float32)
                predicate_loss = predicate_loss + 0.5 * binary(
                    active_logit, target[:, 1]) + 0.5 * binary(
                    violation_logit, target[:, 2])
                predicate_count += 1

            value = torch.as_tensor(
                (case.contact_features - contact_mean) / contact_std,
                dtype=torch.float32)
            point_contact_probabilities = torch.as_tensor(
                case.contact_features[:, :, 0].T, dtype=torch.float32)
            logits = (
                torch.log(torch.clamp(point_contact_probabilities, min=1e-6))
                + contact_model(value).transpose(0, 1))
            target = torch.as_tensor(case.contact_targets, dtype=torch.long)
            log_probabilities = torch.log_softmax(logits, dim=1)
            row = torch.arange(len(target))
            weights = torch.as_tensor(
                np.where(case.contact_targets == 0,
                         event_weights[0], event_weights[1]),
                dtype=torch.float32)
            contact_loss = contact_loss + torch.mean(
                -log_probabilities[row, target] * weights)
        loss = predicate_loss / predicate_count + contact_loss / len(training)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(predicate_model.parameters()) + list(contact_model.parameters()),
            5.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    # Materialize every evaluation prediction before opening any labels.
    predicate_model.eval()
    contact_model.eval()
    predicted: Dict[str, dict] = {}
    with torch.no_grad():
        for item in evaluation_items:
            case = build_compositional_history_case(
                root, item, read_labels=False,
                translation_process_std_m=translation_process_std_m,
                rotation_process_std_rad=rotation_process_std_rad,
                normalized_std_floor=margin_std_floor)
            predicates = {}
            for predicate_id, features in case.predicate_features.items():
                value = torch.as_tensor(
                    (features - predicate_mean) / predicate_std,
                    dtype=torch.float32).unsqueeze(0)
                output = predicate_model(value)[0].cpu().numpy()
                active_logit = (
                    _probability_logit(
                        case.point_active_probabilities[predicate_id])
                    + output[:, 2])
                violation_logit = (
                    _probability_logit(
                        case.point_violation_probabilities[predicate_id])
                    + output[:, 3])
                predicates[predicate_id] = {
                    "margin_mean": (
                        case.point_margins[predicate_id] + residual_mean
                        + residual_std * output[:, 0]),
                    "margin_std": np.maximum(
                        residual_std * np.exp(np.clip(output[:, 1], -4.0, 4.0)),
                        margin_std_floor),
                    "active": 1.0 / (1.0 + np.exp(
                        -np.clip(active_logit, -60.0, 60.0))),
                    "violation": 1.0 / (1.0 + np.exp(
                        -np.clip(violation_logit, -60.0, 60.0))),
                }
            contact_value = torch.as_tensor(
                (case.contact_features - contact_mean) / contact_std,
                dtype=torch.float32)
            point_contact_probabilities = torch.as_tensor(
                case.contact_features[:, :, 0].T, dtype=torch.float32)
            contact_logits = (
                torch.log(torch.clamp(point_contact_probabilities, min=1e-6))
                + contact_model(contact_value).transpose(0, 1))
            contact_probabilities = torch.softmax(
                contact_logits, dim=1).cpu().numpy()
            predicted[item["case_id"]] = {
                "case": case, "predicates": predicates,
                "contacts": contact_probabilities,
            }

    samples = []
    for item in evaluation_items:
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        prediction = predicted[item["case_id"]]
        case = prediction["case"]
        if len(labels) != len(case.stage_ids):
            raise ValueError(f"case {item['case_id']} label length mismatch")
        for index, waypoint in enumerate(labels):
            beliefs = []
            truth = []
            for predicate_id, label in waypoint["margins"].items():
                values = prediction["predicates"][predicate_id]
                beliefs.append({
                    "predicate_id": predicate_id,
                    "probability_active": float(values["active"][index]),
                    "probability_violation": float(values["violation"][index]),
                    "normalized_margin_mean": float(values["margin_mean"][index]),
                    "normalized_margin_std": float(values["margin_std"][index]),
                })
                margin = float(label["normalized_margin"])
                active = bool(label["active"])
                truth.append({
                    "predicate_id": predicate_id, "active": active,
                    "violated": bool(active and margin < 0),
                    "normalized_margin": margin,
                })
            sample = {
                "schema": "precision_active_constraint_belief_sample_v1",
                "sample_id": f"{item['case_id']}:waypoint_{index:04d}",
                "program_id": case.program_id,
                "stage_id": case.stage_ids[index],
                "partition": item["partition"],
                "prediction": {
                    "predicate_beliefs": beliefs,
                    "contact_identity_probabilities": {
                        entity_id: float(prediction["contacts"][index, offset])
                        for offset, entity_id in enumerate(
                            case.contact_candidates)},
                },
                "truth": {
                    "predicates": truth,
                    "contact_identity": str(
                        waypoint["native_contact"]["identity"]),
                },
            }
            validate_sample(sample)
            samples.append(sample)

    artifact = {
        "predicate_state_dict": predicate_model.state_dict(),
        "contact_state_dict": contact_model.state_dict(),
        "predicate_feature_mean": predicate_mean,
        "predicate_feature_std": predicate_std,
        "contact_feature_mean": contact_mean,
        "contact_feature_std": contact_std,
        "residual_mean": residual_mean, "residual_std": residual_std,
        "predicate_feature_names": predicate_feature_names(),
        "contact_feature_names": contact_feature_names(),
        "hidden_size": hidden_size, "seed": seed,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, model_path)
    report = {
        "schema": "precision_compositional_history_baseline_report_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "corpus_manifest": str(root / "estimator_manifest.json"),
        "corpus_manifest_sha256": _sha256(root / "estimator_manifest.json"),
        "model": (
            "shared_variable_predicate_and_contact_candidate_history_grus_"
            "anchored_as_residuals_to_geometry_point_state"),
        "geometry_point_state_anchored_residual_heads": True,
        "task_case_stage_predicate_or_entity_ids_as_features": False,
        "prediction_before_evaluation_label_read": True,
        "training_partitions": ["train"],
        "evaluation_partitions": sorted(requested),
        "training_cases": [item["case_id"] for item in train_items],
        "evaluation_cases": [item["case_id"] for item in evaluation_items],
        "seed": seed, "hidden_size": hidden_size, "epochs": epochs,
        "learning_rate": learning_rate,
        "loss_first": losses[0], "loss_last": losses[-1],
        "contact_event_weights": {
            "none": float(event_weights[0]),
            "contact": float(event_weights[1]),
        },
        "metrics": score_compositional_point_state(samples),
        "claim_scope": (
            "synthetic_matched_implicit_history_baseline_only_not_R2_or_"
            "real_generalization_evidence"),
    }
    return samples, report
