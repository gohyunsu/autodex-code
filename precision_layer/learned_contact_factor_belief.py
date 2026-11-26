"""Shared geometry-conditioned contact factor for structured beliefs.

Every contact candidate is scored by the same residual likelihood network.
The network receives analytical known-geometry emission evidence, temporal
change, action/wrench context and the previous categorical posterior. It has
no task/case/predicate identifier and no candidate-specific output head.

This is a learned R2 diagnostic between the global contact HMM and the final
proposed graph belief. It still relies on synthetic pose covariance and native
MuJoCo wrench, so its result is not real-robot or RSS evidence.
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
from .contact_association_baseline import (
    CONTACT_IDENTITIES,
    predict_geometry_contact_sequence,
)
from .estimator_corpus import audit_estimator_corpus, validate_observation_sequence
from .entity_motion_belief import fit_contact_entity_motion
from .point_state_baseline import (
    _json,
    _normal_probability_negative,
    _scene,
    predict_pose_gaussian_sequence,
)
from .program import validate_program
from .structured_graph_belief import (
    ProbabilisticActivationGraph,
    compose_contact_coupled_predictions,
    score_entity_motion_support,
)
from .temporal_interaction_mode_belief import (
    attach_privileged_mode_targets,
    build_temporal_mode_sequences,
    predict_temporal_modes,
    temporal_mode_feature_names,
    train_temporal_mode_model,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def token_feature_names() -> list[str]:
    return [
        "analytical_log_emission",
        "delta_log_emission",
        "action_norm",
        "log1p_force_norm",
        "log1p_torque_norm",
        "wrench_present",
        "delta_time_s",
        "is_none_state",
    ]


def contact_token_features(
    observation: Mapping,
    analytical_emissions: Sequence[Mapping[str, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw log emissions and shared per-state factor features."""

    if len(analytical_emissions) != len(observation.get("samples", ())):
        raise ValueError("emission and observation lengths differ")
    raw_log_emissions = []
    rows = []
    previous_log = np.full(
        len(CONTACT_IDENTITIES), -math.log(len(CONTACT_IDENTITIES)),
        dtype=np.float64)
    previous_time = None
    for sample, emission in zip(observation["samples"], analytical_emissions):
        if set(emission) != set(CONTACT_IDENTITIES):
            raise ValueError("analytical emission support differs")
        current_log = np.log(np.asarray([
            max(float(emission[identity]), 1e-12)
            for identity in CONTACT_IDENTITIES], dtype=np.float64))
        action = sample.get("base_action")
        if action is None:
            raise ValueError("learned contact factor requires a base action")
        action_values = np.asarray(action.get("values"), dtype=float)
        if (action_values.ndim != 1 or action_values.size < 3 or
                not np.isfinite(action_values).all()):
            raise ValueError("base action must be a finite vector")
        proprioception = sample.get("proprioception")
        wrench_raw = (
            None if proprioception is None else proprioception.get("wrench"))
        if wrench_raw is None:
            wrench = np.zeros(6, dtype=float)
            wrench_present = 0.0
        else:
            wrench = np.asarray(wrench_raw, dtype=float)
            if wrench.shape != (6,) or not np.isfinite(wrench).all():
                raise ValueError("wrench must be a finite six-vector")
            wrench_present = 1.0
        timestamp = float(sample["timestamp_s"])
        delta_time = 0.0 if previous_time is None else timestamp - previous_time
        previous_time = timestamp
        shared = (
            # Cartesian actions contain XYZ; joint actions remain useful as a
            # context magnitude but are never interpreted as translation.
            float(np.linalg.norm(action_values)),
            math.log1p(float(np.linalg.norm(wrench[:3]))),
            math.log1p(float(np.linalg.norm(wrench[3:]))),
            wrench_present,
            delta_time,
        )
        rows.append([
            [
                current_log[index],
                current_log[index] - previous_log[index],
                *shared,
                float(identity == "none"),
            ]
            for index, identity in enumerate(CONTACT_IDENTITIES)
        ])
        raw_log_emissions.append(current_log)
        previous_log = current_log
    raw = np.asarray(raw_log_emissions, dtype=np.float64)
    features = np.asarray(rows, dtype=np.float64)
    expected = (
        len(observation["samples"]), len(CONTACT_IDENTITIES),
        len(token_feature_names()))
    if (raw.shape != expected[:2] or features.shape != expected or
            not np.isfinite(raw).all() or not np.isfinite(features).all()):
        raise AssertionError("contact token feature contract violated")
    return raw, features


def _model(torch, input_size: int, hidden_size: int):
    class SharedContactFactor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.residual = torch.nn.Sequential(
                torch.nn.Linear(input_size + 1, hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, 1),
            )
            # Interpretable state classes only: no counterpart-specific
            # parameter or embedding is present.
            self.none_initial_logit = torch.nn.Parameter(torch.tensor(1.0))
            self.none_stay_logit = torch.nn.Parameter(torch.tensor(2.0))
            self.contact_stay_logit = torch.nn.Parameter(torch.tensor(2.0))
            torch.nn.init.zeros_(self.residual[-1].weight)
            torch.nn.init.zeros_(self.residual[-1].bias)

        def forward(self, normalized_features, raw_log_emissions):
            state_count = raw_log_emissions.shape[1]
            initial_logits = torch.zeros(
                state_count, dtype=raw_log_emissions.dtype,
                device=raw_log_emissions.device)
            initial_logits[0] = self.none_initial_logit
            posterior = torch.softmax(initial_logits, dim=0)
            logits_by_time = []
            none_stay = torch.sigmoid(self.none_stay_logit)
            contact_stay = torch.sigmoid(self.contact_stay_logit)
            stay = torch.cat((
                none_stay.reshape(1),
                contact_stay.repeat(state_count - 1)))
            transition = (1.0 - stay).unsqueeze(1).repeat(
                1, state_count) / (state_count - 1)
            transition = transition * (
                1.0 - torch.eye(
                    state_count, dtype=transition.dtype,
                    device=transition.device))
            transition = transition + torch.diag(stay)
            for features, raw_emission in zip(
                    normalized_features, raw_log_emissions):
                prior = posterior @ transition
                factor_input = torch.cat(
                    (features, torch.log(prior.clamp_min(1e-12)).unsqueeze(1)),
                    dim=1)
                residual = self.residual(factor_input).squeeze(1)
                logits = torch.log(prior.clamp_min(1e-12)) + raw_emission + residual
                posterior = torch.softmax(logits, dim=0)
                logits_by_time.append(logits)
            return torch.stack(logits_by_time, dim=0)

    return SharedContactFactor()


def _normalize_features(
    features: np.ndarray,
    mean: np.ndarray,
    standard_deviation: np.ndarray,
) -> np.ndarray:
    return (features - mean[None, None, :]) / standard_deviation[None, None, :]


def _predict_contact_probabilities(
    torch,
    model,
    raw_log_emissions: np.ndarray,
    features: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
) -> list[dict[str, float]]:
    normalized = _normalize_features(features, feature_mean, feature_std)
    with torch.no_grad():
        logits = model(
            torch.as_tensor(normalized, dtype=torch.float32),
            torch.as_tensor(raw_log_emissions, dtype=torch.float32))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    return [{
        identity: float(probabilities[time_index, state_index])
        for state_index, identity in enumerate(CONTACT_IDENTITIES)
    } for time_index in range(len(probabilities))]


def predict_learned_factor_sequence(
    torch,
    model,
    observation: Mapping,
    program: Mapping,
    scene,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    *,
    entity_motion_parameters: Mapping | None = None,
    temporal_mode_model=None,
    temporal_mode_feature_mean: np.ndarray | None = None,
    temporal_mode_feature_std: np.ndarray | None = None,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    """Predict explicit predicate/contact beliefs before truth access."""

    validate_program(program)
    validate_observation_sequence(observation, program)
    pose_predictions = predict_pose_gaussian_sequence(
        observation, program, scene,
        process_noise_std_m=process_noise_std_m,
        normalized_std_floor=normalized_std_floor)
    analytical = predict_geometry_contact_sequence(
        observation, program, scene,
        process_noise_std_m=process_noise_std_m)
    raw_emissions, token_features = contact_token_features(
        observation, analytical)
    contacts = _predict_contact_probabilities(
        torch, model, raw_emissions, token_features,
        feature_mean, feature_std)
    if entity_motion_parameters is not None:
        interaction_modes = None
        if temporal_mode_model is not None:
            if (temporal_mode_feature_mean is None or
                    temporal_mode_feature_std is None):
                raise ValueError(
                    "temporal mode model requires normalization statistics")
            mode_sequences = build_temporal_mode_sequences(
                observation, program, scene, contacts)
            interaction_modes = predict_temporal_modes(
                torch, temporal_mode_model, mode_sequences,
                temporal_mode_feature_mean, temporal_mode_feature_std,
                len(observation["samples"]))
        return compose_contact_coupled_predictions(
            observation, program, scene, pose_predictions, contacts,
            entity_motion_parameters=entity_motion_parameters,
            interaction_mode_beliefs=interaction_modes)
    graph = ProbabilisticActivationGraph(program)
    predictions = []
    for pose, contact in zip(pose_predictions, contacts):
        active, stage_active = graph.step(pose["predicate_beliefs"])
        predicate_beliefs = []
        for item in pose["predicate_beliefs"]:
            predicate_id = item["predicate_id"]
            probability_active = active[predicate_id]
            probability_negative = _normal_probability_negative(
                float(item["normalized_margin_mean"]),
                float(item["normalized_margin_std"]))
            predicate_beliefs.append({
                "predicate_id": predicate_id,
                "probability_active": probability_active,
                "probability_violation": (
                    probability_active * probability_negative),
                "normalized_margin_mean": float(
                    item["normalized_margin_mean"]),
                "normalized_margin_std": float(
                    item["normalized_margin_std"]),
            })
        predictions.append({
            "sample_index": pose["sample_index"],
            "stage_id": "+".join(sorted(
                stage_id for stage_id, probability in stage_active.items()
                if probability >= 0.5)) or "none_active",
            "predicate_beliefs": predicate_beliefs,
            "contact_identity_probabilities": contact,
        })
    return predictions


def train_and_export_learned_factor(
    corpus_root: Path,
    model_path: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    seed: int = 0,
    hidden_size: int = 16,
    epochs: int = 160,
    learning_rate: float = 1e-3,
    class_weight_power: float = 0.5,
    continuous_entity_motion: bool = False,
    entity_motion_transition_model: str = "contact_normal",
    temporal_mode_hidden_size: int = 32,
    temporal_mode_epochs: int = 120,
    temporal_mode_learning_rate: float = 1e-3,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> tuple[list[dict], dict]:
    """Fit the shared factor on train and export frozen held-out beliefs."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("PyTorch is required for the learned contact factor") from error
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
            or not math.isfinite(learning_rate) or learning_rate <= 0
            or not math.isfinite(class_weight_power)
            or not 0.0 <= class_weight_power <= 1.0
            or entity_motion_transition_model not in {
                "action_vector", "contact_normal", "response_linear",
                "interaction_mixture", "temporal_interaction_mixture"}
            or type(temporal_mode_hidden_size) is not int
            or temporal_mode_hidden_size < 4
            or type(temporal_mode_epochs) is not int
            or temporal_mode_epochs < 1
            or not math.isfinite(temporal_mode_learning_rate)
            or temporal_mode_learning_rate <= 0):
        raise ValueError("invalid learned-factor hyperparameters")
    manifest = _json(root / "estimator_manifest.json")
    train_items = [
        item for item in manifest["cases"] if item["partition"] == "train"]
    evaluation_items = [
        item for item in manifest["cases"] if item["partition"] in requested]
    if not train_items or not evaluation_items:
        raise ValueError("learned factor requires train and evaluation cases")

    training = []
    entity_motion_training_sequences = []
    temporal_training_records = []
    label_counts: Counter[str] = Counter()
    for item in train_items:
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        analytical = predict_geometry_contact_sequence(
            observation, program, scene,
            process_noise_std_m=process_noise_std_m)
        raw_emissions, features = contact_token_features(
            observation, analytical)
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        identities = [
            row["native_contact"]["identity"] for row in labels]
        if len(identities) != len(features):
            raise ValueError(f"case {item['case_id']} label length mismatch")
        label_counts.update(identities)
        training.append((
            raw_emissions,
            features,
            np.asarray([
                CONTACT_IDENTITIES.index(identity) for identity in identities],
                dtype=np.int64)))
        entity_motion_training_sequences.append((program, observation, labels))
        temporal_training_records.append(
            (program, observation, labels, scene, raw_emissions, features))
    if any(label_counts[identity] == 0 for identity in CONTACT_IDENTITIES):
        raise ValueError("training split lacks one or more contact identities")
    feature_values = np.concatenate([
        item[1].reshape(-1, item[1].shape[-1]) for item in training], axis=0)
    feature_mean = feature_values.mean(axis=0)
    feature_std = feature_values.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    # Preserve the binary none/contact role rather than centering it.
    feature_mean[-1] = 0.0
    feature_std[-1] = 1.0
    class_weights = np.asarray([
        label_counts[identity] ** (-class_weight_power)
        for identity in CONTACT_IDENTITIES], dtype=np.float64)
    class_weights /= class_weights.mean()

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = _model(torch, len(token_feature_names()), hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32))
    losses = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        total = torch.zeros((), dtype=torch.float32)
        for raw_emissions, features, targets in training:
            normalized = _normalize_features(
                features, feature_mean, feature_std)
            logits = model(
                torch.as_tensor(normalized, dtype=torch.float32),
                torch.as_tensor(raw_emissions, dtype=torch.float32))
            total = total + criterion(
                logits, torch.as_tensor(targets, dtype=torch.long))
        loss = total / len(training)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    model.eval()
    fitted_transition_model = (
        "interaction_mixture"
        if entity_motion_transition_model == "temporal_interaction_mixture"
        else entity_motion_transition_model)
    entity_motion_parameters = (
        fit_contact_entity_motion(
            entity_motion_training_sequences,
            contact_identities=CONTACT_IDENTITIES,
            transition_model=fitted_transition_model)
        if continuous_entity_motion else None)
    temporal_model = None
    temporal_feature_mean = None
    temporal_feature_std = None
    temporal_class_weights = None
    temporal_losses = None
    temporal_target_count = 0
    if entity_motion_transition_model == "temporal_interaction_mixture":
        if not continuous_entity_motion:
            raise ValueError(
                "temporal interaction modes require continuous entity motion")
        temporal_sequences = []
        for (program, observation, labels, scene,
             raw_emissions, features) in temporal_training_records:
            contacts = _predict_contact_probabilities(
                torch, model, raw_emissions, features,
                feature_mean, feature_std)
            visible_sequences = build_temporal_mode_sequences(
                observation, program, scene, contacts)
            teacher_sequences = attach_privileged_mode_targets(
                visible_sequences, observation, labels,
                entity_motion_parameters)
            temporal_sequences.extend(teacher_sequences)
            temporal_target_count += int(sum(
                np.sum(sequence.target_mask)
                for sequence in teacher_sequences))
        (temporal_model, temporal_feature_mean, temporal_feature_std,
         temporal_class_weights, temporal_losses) = train_temporal_mode_model(
            torch, temporal_sequences,
            seed=seed,
            hidden_size=temporal_mode_hidden_size,
            epochs=temporal_mode_epochs,
            learning_rate=temporal_mode_learning_rate)
    predicted = {}
    for item in evaluation_items:
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        predicted[item["case_id"]] = {
            "program": program,
            "predictions": predict_learned_factor_sequence(
                torch, model, observation, program, scene,
                feature_mean, feature_std,
                entity_motion_parameters=entity_motion_parameters,
                temporal_mode_model=temporal_model,
                temporal_mode_feature_mean=temporal_feature_mean,
                temporal_mode_feature_std=temporal_feature_std,
                process_noise_std_m=process_noise_std_m,
                normalized_std_floor=normalized_std_floor),
        }

    # Only after all held-out predictions are frozen are evaluation labels read.
    samples = []
    for item in evaluation_items:
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        case = predicted[item["case_id"]]
        if len(labels) != len(case["predictions"]):
            raise ValueError(f"case {item['case_id']} evaluation length mismatch")
        for prediction, waypoint in zip(case["predictions"], labels):
            index = int(waypoint["waypoint_index"])
            sample = {
                "schema": "precision_active_constraint_belief_sample_v1",
                "sample_id": f"{item['case_id']}:waypoint_{index:04d}",
                "program_id": case["program"]["program_id"],
                "stage_id": prediction["stage_id"],
                "prediction": {
                    "predicate_beliefs": prediction["predicate_beliefs"],
                    "contact_identity_probabilities": prediction[
                        "contact_identity_probabilities"],
                },
                "truth": {
                    "predicates": [{
                        "predicate_id": predicate_id,
                        "active": bool(value["active"]),
                        "violated": bool(
                            value["active"] and
                            value["normalized_margin"] < 0),
                        "normalized_margin": float(
                            value["normalized_margin"]),
                    } for predicate_id, value in waypoint["margins"].items()],
                    "contact_identity": waypoint["native_contact"]["identity"],
                },
            }
            validate_sample(sample)
            samples.append(sample)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "state_dict": model.state_dict(),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "feature_names": token_feature_names(),
        "contact_identities": CONTACT_IDENTITIES,
        "hidden_size": hidden_size,
        "seed": seed,
        "continuous_entity_motion": bool(continuous_entity_motion),
        "entity_motion_transition_model": entity_motion_transition_model,
        "entity_motion_parameters": entity_motion_parameters,
        "temporal_mode_state_dict": (
            temporal_model.state_dict() if temporal_model is not None else None),
        "temporal_mode_feature_mean": temporal_feature_mean,
        "temporal_mode_feature_std": temporal_feature_std,
        "temporal_mode_feature_names": (
            temporal_mode_feature_names()
            if temporal_model is not None else None),
        "temporal_mode_hidden_size": (
            temporal_mode_hidden_size if temporal_model is not None else None),
    }
    torch.save(artifact, model_path)
    report = {
        "schema": "precision_learned_contact_factor_report_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "corpus_manifest": str(root / "estimator_manifest.json"),
        "corpus_manifest_sha256": _sha256(root / "estimator_manifest.json"),
        "model": "shared_geometry_conditioned_contact_factor",
        "candidate_specific_parameters_or_heads": False,
        "task_case_stage_or_predicate_ids_as_features": False,
        "prediction_before_evaluation_label_read": True,
        "training_contact_counts": dict(sorted(label_counts.items())),
        "class_weights": {
            identity: float(class_weights[index])
            for index, identity in enumerate(CONTACT_IDENTITIES)},
        "training_cases": [item["case_id"] for item in train_items],
        "evaluation_cases": [item["case_id"] for item in evaluation_items],
        "seed": seed,
        "hidden_size": hidden_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "class_weight_power": class_weight_power,
        "continuous_entity_motion": bool(continuous_entity_motion),
        "entity_motion_transition_model": entity_motion_transition_model,
        "entity_motion_parameters": entity_motion_parameters,
        "temporal_mode_teacher_uses_privileged_train_labels_only": (
            temporal_model is not None),
        "temporal_mode_prediction_before_evaluation_label_read": (
            temporal_model is not None),
        "temporal_mode_task_case_stage_or_predicate_ids_as_features": False,
        "temporal_mode_feature_names": (
            temporal_mode_feature_names()
            if temporal_model is not None else None),
        "temporal_mode_hidden_size": (
            temporal_mode_hidden_size if temporal_model is not None else None),
        "temporal_mode_epochs": (
            temporal_mode_epochs if temporal_model is not None else None),
        "temporal_mode_learning_rate": (
            temporal_mode_learning_rate if temporal_model is not None else None),
        "temporal_mode_target_count": temporal_target_count,
        "temporal_mode_class_weights": (
            temporal_class_weights.tolist()
            if temporal_class_weights is not None else None),
        "temporal_mode_loss_first": (
            temporal_losses[0] if temporal_losses else None),
        "temporal_mode_loss_last": (
            temporal_losses[-1] if temporal_losses else None),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "learned_none_stay_probability": float(torch.sigmoid(
            model.none_stay_logit).detach()),
        "learned_contact_stay_probability": float(torch.sigmoid(
            model.contact_stay_logit).detach()),
        "metrics": score_samples(samples),
        **({
            "entity_motion_support_metrics":
                score_entity_motion_support(samples),
        } if continuous_entity_motion else {}),
        "claim_scope": (
            "synthetic_shared_contact_factor_diagnostic_only_not_R2_or_"
            "real_generalization_evidence"),
    }
    return samples, report
