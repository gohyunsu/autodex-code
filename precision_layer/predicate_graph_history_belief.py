"""Permutation-equivariant recurrent predicate-graph belief diagnostic.

The estimator consumes the same deployment-visible predicate histories as the
strong geometry-history GRU, but it exchanges messages only through program
relations that survive arbitrary identifier renaming.  It exports a Gaussian
signed-margin distribution and an activation probability for every predicate;
violation probability is derived from the joint active/margin distribution
rather than predicted by an unconstrained success head.

This remains a synthetic R2 diagnostic.  It does not yet model a variable-size
contact-entity posterior and therefore cannot by itself pass R2.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .belief_metrics import score_samples, validate_sample
from .estimator_corpus import audit_estimator_corpus
from .geometry_history_baseline import (
    _case_histories,
    _json,
    feature_names,
)
from .structured_graph_belief import score_entity_motion_support


RELATION_NAMES = (
    "shared_entity",
    "activation_dependency",
    "stage_predecessor",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    denominator = values.sum(axis=1, keepdims=True)
    return np.divide(
        values, denominator, out=np.zeros_like(values), where=denominator > 0)


def predicate_relation_matrices(
    program: Mapping,
    predicate_order: Sequence[str],
) -> np.ndarray:
    """Build directed relation matrices without encoding identifier values."""

    predicates = {}
    predicate_stage = {}
    stage_predicates = {}
    stage_predecessors = {}
    for stage in program["stages"]:
        stage_id = stage["stage_id"]
        stage_predecessors[stage_id] = tuple(stage.get("predecessors", ()))
        stage_predicates[stage_id] = []
        for predicate in stage["predicates"]:
            predicate_id = predicate["predicate_id"]
            predicates[predicate_id] = predicate
            predicate_stage[predicate_id] = stage_id
            stage_predicates[stage_id].append(predicate_id)
    if set(predicate_order) != set(predicates):
        raise ValueError("predicate order does not match program support")
    offset = {value: index for index, value in enumerate(predicate_order)}
    count = len(predicate_order)
    relations = np.zeros(
        (len(RELATION_NAMES), count, count), dtype=np.float64)
    for target_id in predicate_order:
        target = predicates[target_id]
        target_index = offset[target_id]
        target_entities = set(target["entities"])
        for source_id in predicate_order:
            if source_id == target_id:
                continue
            source_index = offset[source_id]
            source = predicates[source_id]
            if target_entities & set(source["entities"]):
                relations[0, target_index, source_index] = 1.0
        activation = target.get("activation") or {}
        for source_id in activation.get("depends_on", ()):
            if source_id in offset:
                relations[1, target_index, offset[source_id]] = 1.0
        for predecessor_stage in stage_predecessors[predicate_stage[target_id]]:
            for source_id in stage_predicates[predecessor_stage]:
                relations[2, target_index, offset[source_id]] = 1.0
    return np.stack([_normalize_rows(value) for value in relations])


@dataclass
class GraphHistory:
    case_id: str
    partition: str
    program_id: str
    predicate_ids: tuple[str, ...]
    features: np.ndarray
    point_margins: np.ndarray
    relations: np.ndarray
    stage_ids: list[str]
    observability_contexts: list[list[dict | None]]
    targets: np.ndarray | None


def graph_history(
    root: Path,
    item: Mapping,
    *,
    read_labels: bool,
) -> GraphHistory:
    program = _json(root / item["program_path"])
    histories = _case_histories(root, item, read_labels=read_labels)
    predicate_ids = tuple(history.predicate_id for history in histories)
    features = np.stack([history.features for history in histories], axis=1)
    point_margins = np.stack(
        [history.point_margins for history in histories], axis=1)
    targets = (
        np.stack([history.targets for history in histories], axis=1)
        if read_labels else None)
    return GraphHistory(
        case_id=item["case_id"], partition=item["partition"],
        program_id=program["program_id"], predicate_ids=predicate_ids,
        features=features, point_margins=point_margins,
        relations=predicate_relation_matrices(program, predicate_ids),
        stage_ids=histories[0].stage_ids,
        observability_contexts=[
            history.observability_contexts for history in histories],
        targets=targets)


def graph_model(torch, input_size: int, hidden_size: int):
    class PredicateGraphHistory(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input = torch.nn.Sequential(
                torch.nn.Linear(input_size, hidden_size),
                torch.nn.Tanh())
            self.relation = torch.nn.ModuleList([
                torch.nn.Linear(hidden_size, hidden_size, bias=False)
                for _ in RELATION_NAMES])
            self.update = torch.nn.GRUCell(hidden_size, hidden_size)
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, hidden_size),
                torch.nn.Tanh(),
                # normalized residual mean, log std, activation logit
                # inactive margin mean/log-std, active margin mean/log-std,
                # and active logit.  This represents P(active, margin)
                # without assuming marginal independence.
                torch.nn.Linear(hidden_size, 5),
            )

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

    return PredicateGraphHistory()


def _normal_probability_negative_torch(torch, mean, standard_deviation):
    return 0.5 * torch.erfc(
        mean / (math.sqrt(2.0) * standard_deviation.clamp_min(1e-9)))


def _prediction_arrays(
    output: np.ndarray,
    point_margins: np.ndarray,
    *,
    residual_mean: float,
    residual_std: float,
    margin_std_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inactive_mean = (
        point_margins + residual_mean + residual_std * output[:, :, 0])
    inactive_std = np.maximum(
        residual_std * np.exp(np.clip(output[:, :, 1], -4.0, 4.0)),
        margin_std_floor)
    active_mean = (
        point_margins + residual_mean + residual_std * output[:, :, 2])
    active_std = np.maximum(
        residual_std * np.exp(np.clip(output[:, :, 3], -4.0, 4.0)),
        margin_std_floor)
    active = 1.0 / (1.0 + np.exp(-np.clip(output[:, :, 4], -60.0, 60.0)))
    margin_mean = (1.0 - active) * inactive_mean + active * active_mean
    margin_variance = (
        (1.0 - active) * (
            inactive_std ** 2 + (inactive_mean - margin_mean) ** 2)
        + active * (active_std ** 2 + (active_mean - margin_mean) ** 2))
    margin_std = np.sqrt(np.maximum(margin_variance, 1e-12))
    negative = 0.5 * np.vectorize(math.erfc)(
        active_mean / (math.sqrt(2.0) * active_std))
    violation = active * negative
    return margin_mean, margin_std, active, violation


def train_and_export_predicate_graph(
    corpus_root: Path,
    model_path: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    seed: int = 0,
    hidden_size: int = 32,
    epochs: int = 120,
    learning_rate: float = 1e-3,
    margin_std_floor: float = 0.05,
    use_graph_relations: bool = True,
) -> tuple[list[dict], dict]:
    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("PyTorch is required for graph belief") from error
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
            or not math.isfinite(margin_std_floor)
            or margin_std_floor <= 0
            or type(use_graph_relations) is not bool):
        raise ValueError("invalid graph-belief hyperparameters")
    manifest = _json(root / "estimator_manifest.json")
    train_items = [
        item for item in manifest["cases"] if item["partition"] == "train"]
    evaluation_items = [
        item for item in manifest["cases"] if item["partition"] in requested]
    if not train_items or not evaluation_items:
        raise ValueError("graph belief requires train and evaluation cases")
    training = [
        graph_history(root, item, read_labels=True) for item in train_items]
    feature_matrix = np.concatenate([
        history.features.reshape(-1, history.features.shape[-1])
        for history in training])
    feature_mean = feature_matrix.mean(axis=0)
    feature_std = feature_matrix.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    residuals = np.concatenate([
        (history.targets[:, :, 0] - history.point_margins).reshape(-1)
        for history in training])
    residual_mean = float(np.mean(residuals))
    residual_std = max(float(np.std(residuals)), 1e-6)

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = graph_model(torch, len(feature_names()), hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    binary = torch.nn.BCEWithLogitsLoss()
    losses = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        total = torch.zeros((), dtype=torch.float32)
        for history in training:
            values = torch.as_tensor(
                (history.features - feature_mean) / feature_std,
                dtype=torch.float32)
            relations = torch.as_tensor(
                history.relations if use_graph_relations else
                np.zeros_like(history.relations), dtype=torch.float32)
            target = torch.as_tensor(history.targets, dtype=torch.float32)
            output = model(values, relations)
            target_residual = (
                target[:, :, 0]
                - torch.as_tensor(history.point_margins, dtype=torch.float32)
                - residual_mean) / residual_std
            probability_active = torch.sigmoid(output[:, :, 4])
            active_truth = target[:, :, 1] > 0.5
            residual_mean_prediction = torch.where(
                active_truth, output[:, :, 2], output[:, :, 0])
            residual_log_std = torch.where(
                active_truth,
                torch.clamp(output[:, :, 3], -4.0, 4.0),
                torch.clamp(output[:, :, 1], -4.0, 4.0))
            margin_nll = torch.mean(
                residual_log_std
                + 0.5 * ((target_residual - residual_mean_prediction)
                         / torch.exp(residual_log_std)) ** 2)
            active_margin_mean = (
                torch.as_tensor(history.point_margins, dtype=torch.float32)
                + residual_mean + residual_std * output[:, :, 2])
            active_margin_std = torch.clamp(
                residual_std * torch.exp(torch.clamp(
                    output[:, :, 3], -4.0, 4.0)),
                min=margin_std_floor)
            probability_violation = (
                probability_active * _normal_probability_negative_torch(
                    torch, active_margin_mean,
                    active_margin_std)).clamp(1e-6, 1.0 - 1e-6)
            violation_nll = -torch.mean(
                target[:, :, 2] * torch.log(probability_violation)
                + (1.0 - target[:, :, 2])
                * torch.log(1.0 - probability_violation))
            loss = (
                margin_nll
                + 0.5 * binary(output[:, :, 4], target[:, :, 1])
                + 0.5 * violation_nll)
            total = total + loss
        loss = total / len(training)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    predicted = {}
    model.eval()
    with torch.no_grad():
        for item in evaluation_items:
            history = graph_history(root, item, read_labels=False)
            values = torch.as_tensor(
                (history.features - feature_mean) / feature_std,
                dtype=torch.float32)
            relations = torch.as_tensor(
                history.relations if use_graph_relations else
                np.zeros_like(history.relations), dtype=torch.float32)
            output = model(values, relations).cpu().numpy()
            margin_mean, margin_std, active, violation = _prediction_arrays(
                output, history.point_margins,
                residual_mean=residual_mean, residual_std=residual_std,
                margin_std_floor=margin_std_floor)
            predicted[item["case_id"]] = {
                "history": history,
                "margin_mean": margin_mean,
                "margin_std": margin_std,
                "active": active,
                "violation": violation,
            }

    # Evaluation labels are opened only after every prediction is frozen.
    samples = []
    for item in evaluation_items:
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        case = predicted[item["case_id"]]
        history = case["history"]
        for time_index, waypoint in enumerate(labels):
            beliefs = []
            truths = []
            for predicate_index, predicate_id in enumerate(history.predicate_ids):
                observability = history.observability_contexts[
                    predicate_index][time_index]
                belief = {
                    "predicate_id": predicate_id,
                    "probability_active": float(
                        case["active"][time_index, predicate_index]),
                    "probability_violation": float(
                        case["violation"][time_index, predicate_index]),
                    "normalized_margin_mean": float(
                        case["margin_mean"][time_index, predicate_index]),
                    "normalized_margin_std": float(
                        case["margin_std"][time_index, predicate_index]),
                }
                if observability is not None:
                    belief["observability_context"] = observability
                beliefs.append(belief)
                truth = waypoint["margins"][predicate_id]
                margin = float(truth["normalized_margin"])
                active_truth = bool(truth["active"])
                truths.append({
                    "predicate_id": predicate_id,
                    "active": active_truth,
                    "violated": bool(active_truth and margin < 0),
                    "normalized_margin": margin,
                })
            sample = {
                "schema": "precision_active_constraint_belief_sample_v1",
                "sample_id": (
                    f"{item['case_id']}:waypoint_{time_index:04d}"),
                "program_id": history.program_id,
                "stage_id": history.stage_ids[time_index],
                "prediction": {
                    "predicate_beliefs": beliefs,
                    "contact_identity_probabilities": None,
                },
                "truth": {
                    "predicates": truths,
                    "contact_identity": None,
                    "evaluation_contact_identity": waypoint[
                        "native_contact"]["identity"],
                },
            }
            validate_sample(sample)
            samples.append(sample)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "state_dict": model.state_dict(),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "feature_names": feature_names(),
        "relation_names": RELATION_NAMES,
        "use_graph_relations": use_graph_relations,
        "hidden_size": hidden_size,
        "seed": seed,
    }
    torch.save(artifact, model_path)
    report = {
        "schema": "precision_predicate_graph_history_report_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "corpus_manifest": str(root / "estimator_manifest.json"),
        "corpus_manifest_sha256": _sha256(root / "estimator_manifest.json"),
        "model": "permutation_equivariant_predicate_graph_gru",
        "violation_is_derived_from_margin_and_activation": True,
        "margin_activation_joint": (
            "categorical_active_with_conditional_gaussian_margin"),
        "task_case_stage_or_predicate_ids_as_numeric_features": False,
        "identifier_values_used_only_to_construct_graph_relations": True,
        "use_graph_relations": use_graph_relations,
        "prediction_before_evaluation_label_read": True,
        "relation_names": RELATION_NAMES,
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
            "synthetic_predicate_graph_diagnostic_only_not_R2_or_real_"
            "generalization_evidence"),
    }
    return samples, report
