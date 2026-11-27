"""Explicit active-constraint belief for variable-entity precision graphs.

The estimator exposes two physical latent structures instead of hiding all
history in an unconstrained recurrent vector:

* a graph-coupled joint belief over predicate activation and conditional
  signed margin; and
* a categorical contact-entity posterior updated by a shared variable-support
  hidden Markov factor.

The model consumes exactly the deployment-visible features used by the matched
compositional history baseline.  It has no task, case, stage, predicate or
entity identifier feature.  Privileged labels are opened for train cases only;
all held-out predictions are materialized before held-out labels are read.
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
from .compositional_history_baseline import (
    CompositionalHistoryCase,
    _json,
    _probability_logit,
    build_compositional_history_case,
    contact_feature_names,
    predicate_feature_names,
)
from .compositional_point_state_baseline import score_compositional_point_state
from .estimator_corpus import audit_estimator_corpus
from .predicate_graph_history_belief import (
    RELATION_NAMES,
    predicate_relation_matrices,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _predicate_order(program: Mapping) -> tuple[str, ...]:
    return tuple(
        str(predicate["predicate_id"])
        for stage in program["stages"] for predicate in stage["predicates"])


@dataclass
class CompositionalExplicitCase:
    history: CompositionalHistoryCase
    predicate_ids: tuple[str, ...]
    predicate_features: np.ndarray
    point_margins: np.ndarray
    point_margin_stds: np.ndarray
    point_active_probabilities: np.ndarray
    relations: np.ndarray
    predicate_targets: np.ndarray | None


def build_compositional_explicit_case(
    root: Path,
    item: Mapping,
    *,
    read_labels: bool,
    translation_process_std_m: float = 0.0005,
    rotation_process_std_rad: float = 0.005,
    normalized_std_floor: float = 0.05,
) -> CompositionalExplicitCase:
    """Build graph tensors without introducing identifier-valued features."""

    root = Path(root)
    program = _json(root / item["program_path"])
    history = build_compositional_history_case(
        root, item, read_labels=read_labels,
        translation_process_std_m=translation_process_std_m,
        rotation_process_std_rad=rotation_process_std_rad,
        normalized_std_floor=normalized_std_floor)
    predicate_ids = _predicate_order(program)
    if set(predicate_ids) != set(history.predicate_features):
        raise ValueError("program and history predicate support differ")
    features = np.stack(
        [history.predicate_features[value] for value in predicate_ids],
        axis=1)
    point_margins = np.stack(
        [history.point_margins[value] for value in predicate_ids], axis=1)
    point_margin_stds = np.stack(
        [history.point_margin_stds[value] for value in predicate_ids], axis=1)
    point_active = np.stack([
        history.point_active_probabilities[value] for value in predicate_ids
    ], axis=1)
    targets = None
    if read_labels:
        if history.predicate_targets is None:
            raise AssertionError("requested training labels are missing")
        targets = np.stack(
            [history.predicate_targets[value] for value in predicate_ids],
            axis=1)
    return CompositionalExplicitCase(
        history=history,
        predicate_ids=predicate_ids,
        predicate_features=features,
        point_margins=point_margins,
        point_margin_stds=point_margin_stds,
        point_active_probabilities=point_active,
        relations=predicate_relation_matrices(program, predicate_ids),
        predicate_targets=targets)


def _predicate_graph_model(torch, input_size: int, hidden_size: int):
    class ExplicitPredicateGraph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input = torch.nn.Sequential(
                torch.nn.Linear(input_size, hidden_size), torch.nn.Tanh())
            self.relation = torch.nn.ModuleList([
                torch.nn.Linear(hidden_size, hidden_size, bias=False)
                for _ in RELATION_NAMES])
            self.update = torch.nn.GRUCell(hidden_size, hidden_size)
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, hidden_size), torch.nn.Tanh(),
                # inactive residual mean/log-std, active residual
                # mean/log-std, and activation log-odds residual.
                torch.nn.Linear(hidden_size, 5))

        def forward(self, values, relations):
            # values: [time, predicate, feature]
            hidden = torch.zeros(
                values.shape[1], self.update.hidden_size,
                dtype=values.dtype, device=values.device)
            outputs = []
            for value in values:
                message = self.input(value)
                for relation, transform in zip(relations, self.relation):
                    message = message + relation @ transform(hidden)
                hidden = self.update(message, hidden)
                outputs.append(self.head(hidden))
            return torch.stack(outputs)

    return ExplicitPredicateGraph()


def _contact_hmm_model(torch, input_size: int, hidden_size: int):
    class VariableContactHMM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.residual = torch.nn.Sequential(
                torch.nn.Linear(input_size + 1, hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, 1))
            self.none_initial_logit = torch.nn.Parameter(torch.tensor(1.0))
            self.none_stay_logit = torch.nn.Parameter(torch.tensor(2.0))
            self.contact_stay_logit = torch.nn.Parameter(torch.tensor(2.0))
            # The geometry input is a posterior-like probability rather than
            # a calibrated sensor likelihood.  A learned tempering coefficient
            # prevents the temporal prior from being counted at full strength
            # when the current geometric evidence is already informative.
            self.prior_strength_logit = torch.nn.Parameter(
                torch.tensor(-1.0986123))  # sigmoid = 0.25
            torch.nn.init.zeros_(self.residual[-1].weight)
            torch.nn.init.zeros_(self.residual[-1].bias)

        def forward(self, normalized_features, point_probabilities):
            # normalized_features: [candidate, time, feature]
            # point_probabilities: [time, candidate]
            candidate_count = normalized_features.shape[0]
            if candidate_count < 2:
                raise ValueError("contact posterior requires none and an entity")
            initial_logits = torch.zeros(
                candidate_count, dtype=normalized_features.dtype,
                device=normalized_features.device)
            initial_logits[0] = self.none_initial_logit
            posterior = torch.softmax(initial_logits, dim=0)
            none_stay = torch.sigmoid(self.none_stay_logit)
            contact_stay = torch.sigmoid(self.contact_stay_logit)
            stay = torch.cat((
                none_stay.reshape(1),
                contact_stay.repeat(candidate_count - 1)))
            transition = (1.0 - stay).unsqueeze(1).repeat(
                1, candidate_count) / (candidate_count - 1)
            transition = transition * (
                1.0 - torch.eye(
                    candidate_count, dtype=transition.dtype,
                    device=transition.device))
            transition = transition + torch.diag(stay)
            logits_by_time = []
            prior_strength = torch.sigmoid(self.prior_strength_logit)
            for time_index in range(normalized_features.shape[1]):
                prior = posterior @ transition
                features = normalized_features[:, time_index]
                factor_input = torch.cat((
                    features,
                    torch.log(prior.clamp_min(1e-12)).unsqueeze(1)), dim=1)
                residual = self.residual(factor_input).squeeze(1)
                emission = torch.log(
                    point_probabilities[time_index].clamp_min(1e-12))
                logits = (
                    prior_strength * torch.log(prior.clamp_min(1e-12))
                    + emission + residual)
                posterior = torch.softmax(logits, dim=0)
                logits_by_time.append(logits)
            return torch.stack(logits_by_time)

    return VariableContactHMM()


def _normal_probability_negative(
    mean: np.ndarray,
    standard_deviation: np.ndarray,
) -> np.ndarray:
    scaled = mean / (math.sqrt(2.0) * np.maximum(standard_deviation, 1e-12))
    return 0.5 * np.vectorize(math.erfc)(scaled)


def _predicate_prediction_arrays(
    output: np.ndarray,
    point_margins: np.ndarray,
    point_margin_stds: np.ndarray,
    point_active_probabilities: np.ndarray,
    *,
    residual_mean: float,
    residual_std: float,
    margin_std_floor: float,
) -> Dict[str, np.ndarray]:
    inactive_mean = (
        point_margins + residual_mean + residual_std * output[:, :, 0])
    inactive_std = np.maximum(
        point_margin_stds * np.exp(np.clip(output[:, :, 1], -4.0, 4.0)),
        margin_std_floor)
    active_mean = (
        point_margins + residual_mean + residual_std * output[:, :, 2])
    active_std = np.maximum(
        point_margin_stds * np.exp(np.clip(output[:, :, 3], -4.0, 4.0)),
        margin_std_floor)
    active_logit = (
        _probability_logit(point_active_probabilities) + output[:, :, 4])
    active = 1.0 / (1.0 + np.exp(-np.clip(active_logit, -60.0, 60.0)))
    mean = (1.0 - active) * inactive_mean + active * active_mean
    variance = (
        (1.0 - active) * (
            inactive_std ** 2 + (inactive_mean - mean) ** 2)
        + active * (active_std ** 2 + (active_mean - mean) ** 2))
    standard_deviation = np.sqrt(np.maximum(variance, 1e-12))
    violation = active * _normal_probability_negative(active_mean, active_std)
    return {
        "margin_mean": mean,
        "margin_std": standard_deviation,
        "active": active,
        "violation": violation,
        "inactive_mean": inactive_mean,
        "inactive_std": inactive_std,
        "active_mean": active_mean,
        "active_std": active_std,
    }


def train_and_export_compositional_explicit_belief(
    corpus_root: Path,
    model_path: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    seed: int = 0,
    hidden_size: int = 32,
    contact_hidden_size: int = 16,
    epochs: int = 120,
    learning_rate: float = 1e-3,
    margin_std_floor: float = 0.05,
    translation_process_std_m: float = 0.0005,
    rotation_process_std_rad: float = 0.005,
    use_graph_relations: bool = True,
) -> tuple[list[dict], dict]:
    """Fit on train, freeze, then score held-out explicit beliefs."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("PyTorch is required for explicit belief") from error
    root = Path(corpus_root).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    if model_path.exists():
        raise FileExistsError(f"model artifact already exists: {model_path}")
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    requested = set(partitions)
    if not requested or not requested <= {"validation", "test"}:
        raise ValueError("explicit-belief evaluation must be validation/test")
    if (type(seed) is not int or type(hidden_size) is not int or hidden_size < 4
            or type(contact_hidden_size) is not int or contact_hidden_size < 4
            or type(epochs) is not int or epochs < 1
            or not math.isfinite(learning_rate) or learning_rate <= 0
            or not math.isfinite(margin_std_floor) or margin_std_floor <= 0
            or type(use_graph_relations) is not bool):
        raise ValueError("invalid explicit-belief hyperparameters")
    manifest = _json(root / "estimator_manifest.json")
    if manifest.get("observation_model", {}).get("variable_entity_graph") is not True:
        raise ValueError("explicit belief requires a variable-entity corpus")
    train_items = [
        item for item in manifest["cases"] if item["partition"] == "train"]
    evaluation_items = [
        item for item in manifest["cases"] if item["partition"] in requested]
    training = [build_compositional_explicit_case(
        root, item, read_labels=True,
        translation_process_std_m=translation_process_std_m,
        rotation_process_std_rad=rotation_process_std_rad,
        normalized_std_floor=margin_std_floor) for item in train_items]
    if not training or not evaluation_items:
        raise ValueError("explicit belief needs train and evaluation cases")

    predicate_matrix = np.concatenate([
        case.predicate_features.reshape(-1, case.predicate_features.shape[-1])
        for case in training], axis=0)
    predicate_mean = predicate_matrix.mean(axis=0)
    predicate_std = predicate_matrix.std(axis=0)
    predicate_std[predicate_std < 1e-8] = 1.0
    contact_matrix = np.concatenate([
        case.history.contact_features.reshape(
            -1, case.history.contact_features.shape[-1])
        for case in training], axis=0)
    contact_mean = contact_matrix.mean(axis=0)
    contact_std = contact_matrix.std(axis=0)
    contact_std[contact_std < 1e-8] = 1.0
    residuals = np.concatenate([
        case.predicate_targets[:, :, 0].reshape(-1)
        - case.point_margins.reshape(-1)
        for case in training])
    residual_mean = float(np.mean(residuals))
    residual_std = max(float(np.std(residuals)), 1e-6)
    none_count = sum(
        int(np.sum(case.history.contact_targets == 0)) for case in training)
    contact_count = sum(
        int(np.sum(case.history.contact_targets != 0)) for case in training)
    if none_count == 0 or contact_count == 0:
        raise ValueError("explicit belief needs contact and no-contact support")
    event_weights = np.asarray([
        1.0 / math.sqrt(none_count), 1.0 / math.sqrt(contact_count)],
        dtype=float)
    event_weights /= event_weights.mean()

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    predicate_model = _predicate_graph_model(
        torch, len(predicate_feature_names()), hidden_size)
    contact_model = _contact_hmm_model(
        torch, len(contact_feature_names()), contact_hidden_size)
    optimizer = torch.optim.Adam(
        list(predicate_model.parameters()) + list(contact_model.parameters()),
        lr=learning_rate)
    binary = torch.nn.BCEWithLogitsLoss(reduction="none")
    losses = []
    predicate_model.train()
    contact_model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        predicate_loss = torch.zeros((), dtype=torch.float32)
        contact_loss = torch.zeros((), dtype=torch.float32)
        for case in training:
            features = torch.as_tensor(
                (case.predicate_features - predicate_mean) / predicate_std,
                dtype=torch.float32)
            relations = torch.as_tensor(
                case.relations if use_graph_relations else
                np.zeros_like(case.relations), dtype=torch.float32)
            output = predicate_model(features, relations)
            target = torch.as_tensor(
                case.predicate_targets, dtype=torch.float32)
            point_margin = torch.as_tensor(
                case.point_margins, dtype=torch.float32)
            target_residual = (
                target[:, :, 0] - point_margin - residual_mean) / residual_std
            inactive_mean = output[:, :, 0]
            base_log_std = torch.log(torch.clamp(
                torch.as_tensor(case.point_margin_stds, dtype=torch.float32)
                / residual_std, min=1e-6))
            inactive_log_std = base_log_std + torch.clamp(
                output[:, :, 1], -4.0, 4.0)
            active_mean = output[:, :, 2]
            active_log_std = base_log_std + torch.clamp(
                output[:, :, 3], -4.0, 4.0)
            target_active = target[:, :, 1]
            conditional_mean = (
                (1.0 - target_active) * inactive_mean
                + target_active * active_mean)
            conditional_log_std = (
                (1.0 - target_active) * inactive_log_std
                + target_active * active_log_std)
            margin_nll = (
                conditional_log_std
                + 0.5 * ((target_residual - conditional_mean)
                         / torch.exp(conditional_log_std)) ** 2)
            active_logit = output[:, :, 4] + torch.as_tensor(
                _probability_logit(case.point_active_probabilities),
                dtype=torch.float32)
            predicate_loss = predicate_loss + torch.mean(
                margin_nll + 0.5 * binary(active_logit, target_active))

            contact_features = torch.as_tensor(
                (case.history.contact_features - contact_mean) / contact_std,
                dtype=torch.float32)
            point_contact = torch.as_tensor(
                case.history.contact_features[:, :, 0].T,
                dtype=torch.float32)
            contact_logits = contact_model(contact_features, point_contact)
            contact_target = torch.as_tensor(
                case.history.contact_targets, dtype=torch.long)
            row = torch.arange(len(contact_target))
            contact_weights = torch.as_tensor(
                np.where(case.history.contact_targets == 0,
                         event_weights[0], event_weights[1]),
                dtype=torch.float32)
            contact_loss = contact_loss + torch.mean(
                -torch.log_softmax(contact_logits, dim=1)[row, contact_target]
                * contact_weights)
        loss = (
            predicate_loss / len(training) + contact_loss / len(training))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(predicate_model.parameters()) + list(contact_model.parameters()),
            5.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    predicate_model.eval()
    contact_model.eval()
    predicted: Dict[str, dict] = {}
    with torch.no_grad():
        for item in evaluation_items:
            case = build_compositional_explicit_case(
                root, item, read_labels=False,
                translation_process_std_m=translation_process_std_m,
                rotation_process_std_rad=rotation_process_std_rad,
                normalized_std_floor=margin_std_floor)
            features = torch.as_tensor(
                (case.predicate_features - predicate_mean) / predicate_std,
                dtype=torch.float32)
            relations = torch.as_tensor(
                case.relations if use_graph_relations else
                np.zeros_like(case.relations), dtype=torch.float32)
            raw_output = predicate_model(
                features, relations).cpu().numpy()
            predicates = _predicate_prediction_arrays(
                raw_output, case.point_margins,
                case.point_margin_stds,
                case.point_active_probabilities,
                residual_mean=residual_mean, residual_std=residual_std,
                margin_std_floor=margin_std_floor)
            contact_features = torch.as_tensor(
                (case.history.contact_features - contact_mean) / contact_std,
                dtype=torch.float32)
            point_contact = torch.as_tensor(
                case.history.contact_features[:, :, 0].T,
                dtype=torch.float32)
            contact_probabilities = torch.softmax(
                contact_model(contact_features, point_contact),
                dim=1).cpu().numpy()
            predicted[item["case_id"]] = {
                "case": case, "predicates": predicates,
                "contacts": contact_probabilities}

    samples = []
    for item in evaluation_items:
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        prediction = predicted[item["case_id"]]
        case = prediction["case"]
        if len(labels) != len(case.history.stage_ids):
            raise ValueError(f"case {item['case_id']} label length mismatch")
        predicate_offset = {
            predicate_id: index
            for index, predicate_id in enumerate(case.predicate_ids)}
        for time_index, waypoint in enumerate(labels):
            beliefs = []
            truth = []
            for predicate_id, label in waypoint["margins"].items():
                offset = predicate_offset[predicate_id]
                values = prediction["predicates"]
                beliefs.append({
                    "predicate_id": predicate_id,
                    "probability_active": float(
                        values["active"][time_index, offset]),
                    "probability_violation": float(
                        values["violation"][time_index, offset]),
                    "normalized_margin_mean": float(
                        values["margin_mean"][time_index, offset]),
                    "normalized_margin_std": float(
                        values["margin_std"][time_index, offset]),
                })
                margin = float(label["normalized_margin"])
                active = bool(label["active"])
                truth.append({
                    "predicate_id": predicate_id, "active": active,
                    "violated": bool(active and margin < 0),
                    "normalized_margin": margin})
            sample = {
                "schema": "precision_active_constraint_belief_sample_v1",
                "sample_id": f"{item['case_id']}:waypoint_{time_index:04d}",
                "program_id": case.history.program_id,
                "stage_id": case.history.stage_ids[time_index],
                "partition": item["partition"],
                "prediction": {
                    "predicate_beliefs": beliefs,
                    "contact_identity_probabilities": {
                        entity_id: float(
                            prediction["contacts"][time_index, offset])
                        for offset, entity_id in enumerate(
                            case.history.contact_candidates)}},
                "truth": {
                    "predicates": truth,
                    "contact_identity": str(
                        waypoint["native_contact"]["identity"])},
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
        "relation_names": RELATION_NAMES,
        "hidden_size": hidden_size,
        "contact_hidden_size": contact_hidden_size,
        "seed": seed, "use_graph_relations": use_graph_relations,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, model_path)
    report = {
        "schema": "precision_compositional_explicit_belief_report_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "corpus_manifest": str(root / "estimator_manifest.json"),
        "corpus_manifest_sha256": _sha256(root / "estimator_manifest.json"),
        "model": (
            "graph_coupled_conditional_margin_activation_belief_plus_"
            "variable_support_contact_hmm"),
        "explicit_latent_state": {
            "predicate_activation": True,
            "conditional_margin_distribution": True,
            "contact_entity_categorical_posterior": True,
            "interaction_mode": False,
        },
        "violation_derived_from_active_margin_joint": True,
        "task_case_stage_predicate_or_entity_ids_as_features": False,
        "prediction_before_evaluation_label_read": True,
        "training_partitions": ["train"],
        "evaluation_partitions": sorted(requested),
        "training_cases": [item["case_id"] for item in train_items],
        "evaluation_cases": [item["case_id"] for item in evaluation_items],
        "seed": seed, "hidden_size": hidden_size,
        "contact_hidden_size": contact_hidden_size,
        "epochs": epochs, "learning_rate": learning_rate,
        "use_graph_relations": use_graph_relations,
        "loss_first": losses[0], "loss_last": losses[-1],
        "contact_event_weights": {
            "none": float(event_weights[0]),
            "contact": float(event_weights[1])},
        "metrics": score_compositional_point_state(samples),
        "claim_scope": (
            "synthetic_explicit_belief_diagnostic_only_not_R2_or_real_"
            "generalization_evidence"),
    }
    return samples, report
