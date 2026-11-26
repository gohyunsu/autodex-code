"""Geometry-conditioned contact-history GRU with a wrench ablation.

This is a matched implicit-history baseline, not the proposed explicit belief.
It predicts contact identity directly from deployment-visible pose/action/
geometry history. Evaluation labels are opened only after held-out predictions
have been materialized.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .belief_metrics import score_samples, validate_sample
from .contact_association_baseline import CONTACT_IDENTITIES
from .estimator_corpus import audit_estimator_corpus, validate_observation_sequence
from .point_state_baseline import (
    _fuse_entity,
    _json,
    _optional_translation_action,
    _scene,
    predict_pose_gaussian_sequence,
)
from .procedural_mujoco import ContactDistanceEvaluator, ProceduralScene
from .program import validate_program


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def feature_names() -> list[str]:
    return [
        "action_x", "action_y", "action_z", "action_norm",
        "payload_x", "payload_y", "payload_z",
        "payload_std_x", "payload_std_y", "payload_std_z",
        "goal_x", "goal_y", "goal_z",
        "goal_std_x", "goal_std_y", "goal_std_z",
        "distance_goal", "distance_boundary", "distance_movable_neighbour",
        "q_norm", "dq_norm",
        "tracking_error_x", "tracking_error_y", "tracking_error_z",
        "tracking_error_norm", "tracking_error_present",
        "wrench_fx", "wrench_fy", "wrench_fz",
        "wrench_tx", "wrench_ty", "wrench_tz",
        "wrench_force_norm", "wrench_torque_norm", "wrench_present",
        "delta_time_s",
    ]


def _finite_vector(value: object, length: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite {length}-vector")
    return array


def contact_history_features(
    observation: Mapping,
    program: Mapping,
    scene: ProceduralScene,
    *,
    process_noise_std_m: float = 0.0005,
    include_wrench: bool = True,
) -> np.ndarray:
    """Build task-ID-free geometry/history features before truth access."""

    if not math.isfinite(process_noise_std_m) or process_noise_std_m <= 0:
        raise ValueError("process_noise_std_m must be finite and positive")
    validate_program(program)
    validate_observation_sequence(observation, program)
    evaluator = ContactDistanceEvaluator(scene)
    tolerances = [
        float(predicate["tolerance"]["value"])
        for stage in program["stages"]
        for predicate in stage["predicates"]
    ]
    payload_mean = np.asarray(scene.start_position, dtype=float)
    payload_covariance = np.full(
        3, (2.0 * min(tolerances)) ** 2, dtype=float)
    process_variance = process_noise_std_m ** 2
    previous_time = None
    rows = []
    for sample in observation["samples"]:
        payload_measurement = _fuse_entity(
            sample.get("vision") or {}, "payload")
        action = _optional_translation_action(sample)
        if action is None:
            if payload_measurement is None:
                raise ValueError(
                    "contact history is unidentifiable: the sample has "
                    "neither a Cartesian delta nor a payload pose")
            payload_mean, payload_covariance = payload_measurement
            action_features = np.zeros(3, dtype=float)
        else:
            payload_mean = payload_mean + action
            payload_covariance = payload_covariance + process_variance
            action_features = action
        if action is not None and payload_measurement is not None:
            measured_mean, measured_covariance = payload_measurement
            denominator = payload_covariance + measured_covariance
            gain = np.divide(
                payload_covariance, denominator,
                out=np.zeros_like(payload_covariance),
                where=denominator > 0)
            payload_mean = payload_mean + gain * (measured_mean - payload_mean)
            payload_covariance = (1.0 - gain) * payload_covariance
        goal_measurement = _fuse_entity(sample.get("vision") or {}, "goal")
        if goal_measurement is None:
            goal_mean = np.asarray(scene.goal_position, dtype=float)
            goal_covariance = np.zeros(3, dtype=float)
        else:
            goal_mean, goal_covariance = goal_measurement
        distances = evaluator.evaluate(payload_mean)
        proprioception = sample.get("proprioception")
        if proprioception is None:
            raise ValueError("contact history baseline requires proprioception")
        q = np.asarray(proprioception.get("q"), dtype=float)
        dq = np.asarray(proprioception.get("dq"), dtype=float)
        if (q.ndim != 1 or dq.ndim != 1 or not len(q) or len(q) != len(dq)
                or not np.isfinite(q).all() or not np.isfinite(dq).all()):
            raise ValueError("q and dq must be finite vectors with equal length")
        tracking_raw = proprioception.get("tracking_error")
        if tracking_raw is None:
            tracking = np.zeros(3, dtype=float)
            tracking_present = 0.0
        else:
            raw = np.asarray(tracking_raw, dtype=float)
            if raw.ndim != 1 or not np.isfinite(raw).all():
                raise ValueError("tracking_error must be a finite vector")
            tracking = np.zeros(3, dtype=float)
            tracking[:min(3, len(raw))] = raw[:3]
            tracking_present = 1.0
        wrench_raw = proprioception.get("wrench")
        if wrench_raw is None:
            wrench = np.zeros(6, dtype=float)
            wrench_present = 0.0
        else:
            wrench = _finite_vector(wrench_raw, 6, "wrench")
            wrench_present = float(include_wrench)
            if not include_wrench:
                wrench = np.zeros(6, dtype=float)
        timestamp = float(sample["timestamp_s"])
        delta_time = 0.0 if previous_time is None else timestamp - previous_time
        previous_time = timestamp
        rows.append([
            *action_features.tolist(), float(np.linalg.norm(action_features)),
            *payload_mean.tolist(), *np.sqrt(payload_covariance).tolist(),
            *goal_mean.tolist(), *np.sqrt(goal_covariance).tolist(),
            distances["goal"], distances["boundary"],
            distances["movable_neighbour"],
            float(np.linalg.norm(q)), float(np.linalg.norm(dq)),
            *tracking.tolist(), float(np.linalg.norm(tracking)),
            tracking_present,
            *wrench.tolist(), float(np.linalg.norm(wrench[:3])),
            float(np.linalg.norm(wrench[3:])), wrench_present,
            delta_time,
        ])
    result = np.asarray(rows, dtype=np.float64)
    if result.shape[1] != len(feature_names()) or not np.isfinite(result).all():
        raise AssertionError("contact history feature contract violated")
    return result


def _model(torch, input_size: int, hidden_size: int):
    class ContactHistoryGRU(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(
                input_size=input_size, hidden_size=hidden_size,
                batch_first=True)
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, len(CONTACT_IDENTITIES)),
            )

        def forward(self, value):
            encoded, _ = self.gru(value)
            return self.head(encoded)

    return ContactHistoryGRU()


def train_and_export_contact_history(
    corpus_root: Path,
    model_path: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    include_wrench: bool = True,
    seed: int = 0,
    hidden_size: int = 32,
    epochs: int = 120,
    learning_rate: float = 1e-3,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> tuple[list[dict], dict]:
    """Train on contact truth in train, then freeze before held-out labels."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("PyTorch is required for the contact history baseline") from error
    root = Path(corpus_root).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    if model_path.exists():
        raise FileExistsError(f"model artifact already exists: {model_path}")
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    requested = set(partitions)
    if not requested or not requested <= {"validation", "test"}:
        raise ValueError("evaluation partitions must be validation/test")
    if (type(seed) is not int or type(hidden_size) is not int or hidden_size < 4
            or type(epochs) is not int or epochs < 1
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("invalid contact history hyperparameters")
    manifest = _json(root / "estimator_manifest.json")
    train_items = [item for item in manifest["cases"]
                   if item["partition"] == "train"]
    evaluation_items = [item for item in manifest["cases"]
                        if item["partition"] in requested]
    if not train_items or not evaluation_items:
        raise ValueError("contact history baseline needs train and evaluation cases")

    training = []
    label_counts: Counter[str] = Counter()
    for item in train_items:
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        features = contact_history_features(
            observation, program, scene,
            process_noise_std_m=process_noise_std_m,
            include_wrench=include_wrench)
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        identities = [row["native_contact"]["identity"] for row in labels]
        if len(identities) != len(features):
            raise ValueError(f"case {item['case_id']} label length mismatch")
        if any(identity not in CONTACT_IDENTITIES for identity in identities):
            raise ValueError("unknown train contact identity")
        label_counts.update(identities)
        training.append((features, np.asarray([
            CONTACT_IDENTITIES.index(identity) for identity in identities],
            dtype=np.int64)))
    if any(label_counts[identity] == 0 for identity in CONTACT_IDENTITIES):
        raise ValueError("training lacks one or more contact identities")
    all_features = np.concatenate([item[0] for item in training], axis=0)
    feature_mean = all_features.mean(axis=0)
    feature_std = all_features.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    weights = np.asarray([
        1.0 / math.sqrt(label_counts[identity])
        for identity in CONTACT_IDENTITIES], dtype=np.float64)
    weights /= weights.mean()

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = _model(torch, len(feature_names()), hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.as_tensor(weights, dtype=torch.float32))
    losses = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        total = torch.zeros((), dtype=torch.float32)
        for features, targets in training:
            value = torch.as_tensor(
                (features - feature_mean) / feature_std,
                dtype=torch.float32).unsqueeze(0)
            target = torch.as_tensor(targets, dtype=torch.long)
            total = total + criterion(model(value)[0], target)
        loss = total / len(training)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    predicted = {}
    model.eval()
    with torch.no_grad():
        for item in evaluation_items:
            program = _json(root / item["program_path"])
            observation = _json(root / item["observation_path"])
            scene = _scene(_json(root / item["scene_path"]), program)
            features = contact_history_features(
                observation, program, scene,
                process_noise_std_m=process_noise_std_m,
                include_wrench=include_wrench)
            value = torch.as_tensor(
                (features - feature_mean) / feature_std,
                dtype=torch.float32).unsqueeze(0)
            probabilities = torch.softmax(model(value)[0], dim=-1).cpu().numpy()
            predicate_predictions = predict_pose_gaussian_sequence(
                observation, program, scene,
                process_noise_std_m=process_noise_std_m,
                normalized_std_floor=normalized_std_floor)
            predicted[item["case_id"]] = {
                "program": program,
                "contacts": probabilities,
                "predicates": predicate_predictions,
            }

    samples = []
    for item in evaluation_items:
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        case = predicted[item["case_id"]]
        if len(labels) != len(case["contacts"]):
            raise ValueError(f"case {item['case_id']} evaluation length mismatch")
        for index, (waypoint, predicate_prediction, contact_values) in enumerate(
                zip(labels, case["predicates"], case["contacts"])):
            identity = waypoint["native_contact"]["identity"]
            sample = {
                "schema": "precision_active_constraint_belief_sample_v1",
                "sample_id": f"{item['case_id']}:waypoint_{index:04d}",
                "program_id": case["program"]["program_id"],
                "stage_id": predicate_prediction["stage_id"],
                "prediction": {
                    "predicate_beliefs": predicate_prediction["predicate_beliefs"],
                    "contact_identity_probabilities": {
                        name: float(contact_values[offset])
                        for offset, name in enumerate(CONTACT_IDENTITIES)},
                },
                "truth": {
                    "predicates": [{
                        "predicate_id": predicate_id,
                        "active": bool(value["active"]),
                        "violated": bool(
                            value["active"] and value["normalized_margin"] < 0),
                        "normalized_margin": float(value["normalized_margin"]),
                    } for predicate_id, value in waypoint["margins"].items()],
                    "contact_identity": identity,
                },
            }
            validate_sample(sample)
            samples.append(sample)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "state_dict": model.state_dict(),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "feature_names": feature_names(),
        "contact_identities": CONTACT_IDENTITIES,
        "include_wrench": include_wrench,
        "hidden_size": hidden_size,
        "seed": seed,
    }
    torch.save(artifact, model_path)
    report = {
        "schema": "precision_geometry_contact_history_report_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "corpus_manifest": str(root / "estimator_manifest.json"),
        "corpus_manifest_sha256": _sha256(root / "estimator_manifest.json"),
        "model": "shared_geometry_contact_history_gru",
        "include_wrench": include_wrench,
        "task_case_stage_or_predicate_ids_as_features": False,
        "prediction_before_evaluation_label_read": True,
        "training_contact_counts": dict(sorted(label_counts.items())),
        "class_weights": {
            identity: float(weights[index])
            for index, identity in enumerate(CONTACT_IDENTITIES)},
        "training_cases": [item["case_id"] for item in train_items],
        "evaluation_cases": [item["case_id"] for item in evaluation_items],
        "seed": seed,
        "hidden_size": hidden_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "metrics": score_samples(samples),
        "claim_scope": (
            "synthetic_geometry_contact_history_baseline_only_not_R2_or_"
            "real_generalization_evidence"),
    }
    return samples, report
