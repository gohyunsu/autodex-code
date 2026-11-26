"""Task-ID-free geometry-history GRU baseline for constraint belief.

The model is deliberately a strong baseline, not the proposed method.  It
receives the same current geometry-conditioned point belief as the analytical
baselines plus deployment-visible action/vision/proprioception summaries.  A
single shared GRU and predicate head are used for every constraint.  Program,
case, stage and predicate identifiers are never features.

Training labels are opened only for train-partition histories.  Evaluation
labels are opened only after every held-out prediction has been materialized.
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

from .belief_metrics import score_samples, validate_sample
from .estimator_corpus import audit_estimator_corpus
from .entity_motion_belief import fuse_entity_se3
from .point_state_baseline import (
    _scene,
    predict_point_state_sequence,
)
from .structured_graph_belief import score_entity_motion_support


PREDICATE_TYPES = (
    "pose_equality", "signed_clearance", "required_contact",
    "forbidden_contact", "disturbance_budget", "path_manifold",
)
EVALUATORS = (
    "relative_pose_residual", "mesh_signed_distance", "pair_contact_state",
    "entity_pose_displacement", "manifold_distance",
)
ACTIVATION_MODES = ("always", "stage_active", "after_predicate", "belief_event")
TERMINAL_ROLES = ("none", "success", "failure")
ACTION_KINDS = (
    "cartesian_delta", "joint_delta", "cartesian_twist",
    "joint_velocity", "other",
)
ACTION_PRIMITIVES = ("cartesian_delta", "guarded_delta", "tangent_delta")


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _one_hot(value: str, vocabulary: Sequence[str], name: str) -> list[float]:
    if value not in vocabulary:
        raise ValueError(f"unknown frozen {name}: {value}")
    return [float(value == candidate) for candidate in vocabulary]


def _norm(value: object) -> tuple[float, float]:
    if value is None:
        return 0.0, 0.0
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("history feature vector must be finite")
    return float(np.linalg.norm(array)), 1.0


def feature_names() -> list[str]:
    names = [f"predicate_type:{value}" for value in PREDICATE_TYPES]
    names += [f"evaluator:{value}" for value in EVALUATORS]
    names += [f"activation:{value}" for value in ACTIVATION_MODES]
    names += [f"terminal_role:{value}" for value in TERMINAL_ROLES]
    names += [
        "hard", "log10_tolerance_m", "entity_count", "predecessor_count",
        "terminal_success_member",
    ]
    names += [f"action_primitive:{value}" for value in ACTION_PRIMITIVES]
    names += [
        "point_margin_mean", "point_margin_std", "point_probability_active",
        "point_probability_violation",
    ]
    names += [f"action_kind:{value}" for value in ACTION_KINDS]
    names += [
        "action_value_0", "action_value_1", "action_value_2", "action_norm",
        "action_present", "payload_hypothesis_count", "goal_hypothesis_count",
        "vision_synchronized", "proprioception_present", "q_norm", "dq_norm",
        "tracking_error_norm", "tracking_error_present", "torque_norm",
        "torque_present", "wrench_norm", "wrench_present", "delta_time_s",
        "constraint_entity_dx", "constraint_entity_dy",
        "constraint_entity_dz", "constraint_entity_std_x",
        "constraint_entity_std_y", "constraint_entity_std_z",
        "constraint_entity_visible", "constraint_entity_hypothesis_count",
    ]
    return names


def _predicate_static(program: Mapping, predicate_id: str) -> np.ndarray:
    for stage in program["stages"]:
        for predicate in stage["predicates"]:
            if predicate["predicate_id"] != predicate_id:
                continue
            activation = predicate.get("activation") or {"mode": "stage_active"}
            tolerance = float(predicate["tolerance"]["value"])
            if not math.isfinite(tolerance) or tolerance <= 0:
                raise ValueError("history baseline requires positive tolerance")
            primitives = set(stage.get("available_action_primitives", ()))
            return np.asarray(
                _one_hot(predicate["type"], PREDICATE_TYPES, "predicate type")
                + _one_hot(predicate["evaluator"], EVALUATORS, "evaluator")
                + _one_hot(activation.get("mode", "stage_active"),
                           ACTIVATION_MODES, "activation mode")
                + _one_hot(predicate["terminal_role"], TERMINAL_ROLES,
                           "terminal role")
                + [
                    float(predicate["hard"]), math.log10(tolerance),
                    float(len(predicate["entities"])),
                    float(len(stage.get("predecessors", ()))),
                    float(predicate_id in stage["terminal_success"]),
                ]
                + [float(value in primitives) for value in ACTION_PRIMITIVES],
                dtype=np.float64,
            )
    raise KeyError(f"unknown predicate: {predicate_id}")


def _constraint_entity(program: Mapping, predicate_id: str) -> str | None:
    """Return the entity whose own motion is bounded by this predicate."""

    for stage in program["stages"]:
        for predicate in stage["predicates"]:
            if predicate["predicate_id"] != predicate_id:
                continue
            if predicate["type"] != "disturbance_budget":
                return None
            if len(predicate["entities"]) != 1:
                raise ValueError(
                    "disturbance baseline requires one constrained entity")
            return str(predicate["entities"][0])
    raise KeyError(f"unknown predicate: {predicate_id}")


def _dynamic(
    sample: Mapping,
    point_belief: Mapping,
    previous_time: float | None,
    *,
    constraint_entity_id: str | None,
    constraint_entity_reference: np.ndarray | None,
) -> tuple[np.ndarray, dict | None]:
    action = sample.get("base_action")
    if action is None:
        action_features = [0.0] * len(ACTION_KINDS) + [0.0] * 5
    else:
        values = np.asarray(action["values"], dtype=float)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError("base action must contain finite values")
        first = np.zeros(3, dtype=float)
        first[:min(3, len(values))] = values[:3]
        action_features = (
            _one_hot(action["kind"], ACTION_KINDS, "action kind")
            + first.tolist()
            + [float(np.linalg.norm(values)), 1.0]
        )
    vision = sample.get("vision") or {}
    counts = {"payload": 0, "goal": 0}
    for entity in vision.get("entity_hypotheses", []):
        if entity.get("entity_id") in counts:
            counts[entity["entity_id"]] = len(entity.get("hypotheses", ()))
    proprioception = sample.get("proprioception")
    if proprioception is None:
        proprio_features = [0.0] * 9
    else:
        q_norm, _ = _norm(proprioception.get("q"))
        dq_norm, _ = _norm(proprioception.get("dq"))
        tracking_norm, tracking_present = _norm(
            proprioception.get("tracking_error"))
        torque_norm, torque_present = _norm(
            proprioception.get("joint_torque"))
        wrench_norm, wrench_present = _norm(proprioception.get("wrench"))
        proprio_features = [
            1.0, q_norm, dq_norm, tracking_norm, tracking_present,
            torque_norm, torque_present, wrench_norm, wrench_present,
        ]
    timestamp = float(sample["timestamp_s"])
    delta_time = 0.0 if previous_time is None else timestamp - previous_time
    if not math.isfinite(delta_time) or delta_time < 0:
        raise ValueError("observation timestamps must be monotonic")
    observability = None
    if constraint_entity_id is None:
        entity_features = [0.0] * 8
    else:
        measurement = fuse_entity_se3(vision, constraint_entity_id)
        records = [
            item for item in vision.get("entity_hypotheses", [])
            if item.get("entity_id") == constraint_entity_id]
        hypothesis_count = (
            len(records[0].get("hypotheses", ())) if records else 0)
        if measurement is None:
            entity_features = [0.0] * 6 + [0.0, float(hypothesis_count)]
            visible = False
        else:
            if constraint_entity_reference is None:
                raise ValueError("constraint entity reference is unavailable")
            mean, covariance = measurement
            displacement = mean[:3] - constraint_entity_reference
            entity_features = [
                *displacement.tolist(),
                *np.sqrt(covariance[:3]).tolist(),
                1.0, float(hypothesis_count),
            ]
            visible = True
        observability = {
            "entity_id": constraint_entity_id,
            "measurement_used": visible,
        }
    features = np.asarray([
        float(point_belief["normalized_margin_mean"]),
        float(point_belief["normalized_margin_std"]),
        float(point_belief["probability_active"]),
        float(point_belief["probability_violation"]),
        *action_features,
        float(counts["payload"]), float(counts["goal"]),
        float(bool(vision.get("synchronized", False))),
        *proprio_features,
        delta_time,
        *entity_features,
    ], dtype=np.float64)
    return features, observability


@dataclass
class PredicateHistory:
    case_id: str
    partition: str
    program_id: str
    predicate_id: str
    features: np.ndarray
    point_margins: np.ndarray
    stage_ids: list[str]
    observability_contexts: list[dict | None]
    targets: np.ndarray | None = None


def _case_histories(
    root: Path,
    item: Mapping,
    *,
    read_labels: bool,
) -> list[PredicateHistory]:
    program = _json(root / item["program_path"])
    observation = _json(root / item["observation_path"])
    scene = _scene(_json(root / item["scene_path"]), program)
    point = predict_point_state_sequence(observation, program, scene)
    predicate_ids = [
        predicate["predicate_id"]
        for stage in program["stages"]
        for predicate in stage["predicates"]
    ]
    point_by_sample = []
    for prediction in point:
        point_by_sample.append({
            belief["predicate_id"]: belief
            for belief in prediction["predicate_beliefs"]
        })
    histories = []
    for predicate_id in predicate_ids:
        static = _predicate_static(program, predicate_id)
        constraint_entity_id = _constraint_entity(program, predicate_id)
        constraint_entity_reference = None
        rows = []
        observability_contexts = []
        previous_time = None
        for sample, prediction in zip(observation["samples"], point):
            if (constraint_entity_id is not None and
                    constraint_entity_reference is None):
                first_measurement = fuse_entity_se3(
                    sample.get("vision") or {}, constraint_entity_id)
                if first_measurement is not None:
                    constraint_entity_reference = first_measurement[0][:3]
            dynamic, observability = _dynamic(
                sample, point_by_sample[sample["sample_index"]][predicate_id],
                previous_time,
                constraint_entity_id=constraint_entity_id,
                constraint_entity_reference=constraint_entity_reference)
            previous_time = float(sample["timestamp_s"])
            rows.append(np.concatenate([static, dynamic]))
            observability_contexts.append(observability)
        histories.append(PredicateHistory(
            case_id=item["case_id"], partition=item["partition"],
            program_id=program["program_id"], predicate_id=predicate_id,
            features=np.stack(rows),
            point_margins=np.asarray([
                beliefs[predicate_id]["normalized_margin_mean"]
                for beliefs in point_by_sample], dtype=np.float64),
            stage_ids=[prediction["stage_id"] for prediction in point],
            observability_contexts=observability_contexts,
        ))
    if not read_labels:
        return histories
    labels = _json(root / item["privileged_labels_path"])
    waypoints = labels.get("waypoints")
    if not isinstance(waypoints, list) or len(waypoints) != len(point):
        raise ValueError(f"case {item['case_id']} label length mismatch")
    by_id = {history.predicate_id: history for history in histories}
    for predicate_id, history in by_id.items():
        history.targets = np.asarray([[  # margin, active, violated
            float(waypoint["margins"][predicate_id]["normalized_margin"]),
            float(bool(waypoint["margins"][predicate_id]["active"])),
            float(bool(waypoint["margins"][predicate_id]["active"]) and
                  float(waypoint["margins"][predicate_id]["normalized_margin"]) < 0),
        ] for waypoint in waypoints], dtype=np.float64)
    return histories


def _model(torch, input_size: int, hidden_size: int):
    class GeometryHistoryGRU(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(
                input_size=input_size, hidden_size=hidden_size,
                batch_first=True)
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, 4),
            )

        def forward(self, value):
            encoded, _ = self.gru(value)
            return self.head(encoded)

    return GeometryHistoryGRU()


def train_and_export_geometry_history(
    corpus_root: Path,
    model_path: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    seed: int = 0,
    hidden_size: int = 32,
    epochs: int = 120,
    learning_rate: float = 1e-3,
    margin_std_floor: float = 0.05,
) -> tuple[list[dict], dict]:
    """Train on train labels, then predict held-out histories before labels."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover - deployment dependency
        raise RuntimeError("PyTorch is required for the history baseline") from error
    root = Path(corpus_root).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    if model_path.exists():
        raise FileExistsError(f"model artifact already exists: {model_path}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    requested = set(partitions)
    if not requested or not requested <= {"validation", "test"}:
        raise ValueError("history evaluation partitions must be validation/test")
    if (type(seed) is not int or type(hidden_size) is not int or hidden_size < 4 or
            type(epochs) is not int or epochs < 1 or
            not math.isfinite(learning_rate) or learning_rate <= 0 or
            not math.isfinite(margin_std_floor) or margin_std_floor <= 0):
        raise ValueError("invalid history baseline hyperparameters")
    manifest = _json(root / "estimator_manifest.json")
    train_items = [item for item in manifest["cases"]
                   if item["partition"] == "train"]
    evaluation_items = [item for item in manifest["cases"]
                        if item["partition"] in requested]
    if not train_items or not evaluation_items:
        raise ValueError("history baseline needs train and evaluation cases")

    # Deployment-visible features are materialized before the corresponding
    # label file is opened. Only train items then receive targets.
    train_histories = []
    for item in train_items:
        train_histories.extend(_case_histories(root, item, read_labels=True))
    feature_matrix = np.concatenate(
        [history.features for history in train_histories], axis=0)
    feature_mean = feature_matrix.mean(axis=0)
    feature_std = feature_matrix.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    residuals = np.concatenate([
        history.targets[:, 0] - history.point_margins
        for history in train_histories
        if history.targets is not None
    ])
    residual_mean = float(np.mean(residuals))
    residual_std = max(float(np.std(residuals)), 1e-6)

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = _model(torch, len(feature_names()), hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    binary = torch.nn.BCEWithLogitsLoss()
    losses = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        total = torch.zeros((), dtype=torch.float32)
        for history in train_histories:
            x = torch.as_tensor(
                (history.features - feature_mean) / feature_std,
                dtype=torch.float32).unsqueeze(0)
            target = torch.as_tensor(history.targets, dtype=torch.float32)
            output = model(x)[0]
            target_residual = (
                target[:, 0]
                - torch.as_tensor(history.point_margins, dtype=torch.float32)
                - residual_mean) / residual_std
            mean = output[:, 0]
            log_std = torch.clamp(output[:, 1], -4.0, 4.0)
            margin_nll = torch.mean(
                log_std + 0.5 * ((target_residual - mean) /
                                 torch.exp(log_std)) ** 2)
            total = total + margin_nll + 0.5 * binary(
                output[:, 2], target[:, 1]) + 0.5 * binary(
                    output[:, 3], target[:, 2])
        loss = total / len(train_histories)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    # Predict all held-out cases before any evaluation label file is opened.
    model.eval()
    predicted: Dict[str, dict] = {}
    with torch.no_grad():
        for item in evaluation_items:
            histories = _case_histories(root, item, read_labels=False)
            case = {
                "program_id": histories[0].program_id,
                "stage_ids": histories[0].stage_ids,
                "predicates": {},
            }
            for history in histories:
                x = torch.as_tensor(
                    (history.features - feature_mean) / feature_std,
                    dtype=torch.float32).unsqueeze(0)
                output = model(x)[0].cpu().numpy()
                margin_mean = (
                    history.point_margins + residual_mean
                    + residual_std * output[:, 0])
                margin_std = np.maximum(
                    residual_std * np.exp(np.clip(output[:, 1], -4.0, 4.0)),
                    margin_std_floor)
                case["predicates"][history.predicate_id] = {
                    "margin_mean": margin_mean.tolist(),
                    "margin_std": margin_std.tolist(),
                    "probability_active": (
                        1.0 / (1.0 + np.exp(
                            -np.clip(output[:, 2], -60.0, 60.0)))).tolist(),
                    "probability_violation": (
                        1.0 / (1.0 + np.exp(
                            -np.clip(output[:, 3], -60.0, 60.0)))).tolist(),
                    "observability_contexts": history.observability_contexts,
                }
            predicted[item["case_id"]] = case

    samples = []
    for item in evaluation_items:
        labels = _json(root / item["privileged_labels_path"])
        case = predicted[item["case_id"]]
        for waypoint in labels["waypoints"]:
            index = int(waypoint["waypoint_index"])
            beliefs = []
            truth = []
            for predicate_id, label in waypoint["margins"].items():
                prediction = case["predicates"][predicate_id]
                active = bool(label["active"])
                margin = float(label["normalized_margin"])
                belief = {
                    "predicate_id": predicate_id,
                    "probability_active": prediction["probability_active"][index],
                    "probability_violation": prediction[
                        "probability_violation"][index],
                    "normalized_margin_mean": prediction["margin_mean"][index],
                    "normalized_margin_std": prediction["margin_std"][index],
                }
                observability = prediction["observability_contexts"][index]
                if observability is not None:
                    belief["observability_context"] = observability
                beliefs.append(belief)
                truth.append({
                    "predicate_id": predicate_id,
                    "active": active,
                    "violated": bool(active and margin < 0),
                    "normalized_margin": margin,
                })
            sample = {
                "schema": "precision_active_constraint_belief_sample_v1",
                "sample_id": f"{item['case_id']}:waypoint_{index:04d}",
                "program_id": case["program_id"],
                "stage_id": case["stage_ids"][index],
                "prediction": {
                    "predicate_beliefs": beliefs,
                    "contact_identity_probabilities": None,
                },
                "truth": {
                    "predicates": truth,
                    "contact_identity": None,
                    "evaluation_contact_identity": waypoint[
                        "native_contact"]["identity"],
                },
            }
            validate_sample(sample)
            samples.append(sample)

    model_path = Path(model_path).expanduser().resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.exists():
        raise FileExistsError(f"model artifact already exists: {model_path}")
    artifact = {
        "state_dict": model.state_dict(),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "feature_names": feature_names(),
        "hidden_size": hidden_size,
        "seed": seed,
    }
    torch.save(artifact, model_path)
    report = {
        "schema": "precision_geometry_history_baseline_report_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "corpus_manifest": str(root / "estimator_manifest.json"),
        "corpus_manifest_sha256": _sha256(root / "estimator_manifest.json"),
        "model": "shared_predicate_geometry_history_gru",
        "task_case_or_predicate_ids_as_features": False,
        "prediction_before_evaluation_label_read": True,
        "training_partitions": ["train"],
        "evaluation_partitions": sorted(requested),
        "training_cases": [item["case_id"] for item in train_items],
        "evaluation_cases": [item["case_id"] for item in evaluation_items],
        "seed": seed,
        "hidden_size": hidden_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "metrics": score_samples(samples),
        "entity_motion_support_metrics": score_entity_motion_support(samples),
        "claim_scope": (
            "synthetic_geometry_history_baseline_only_not_R2_or_real_"
            "generalization_evidence"),
    }
    return samples, report
