"""Shared response-only likelihood model for geometry-induced contact patches.

The model is deliberately separated from the geometry contact prior.  It does
not receive the analytical contact probability, current pair distance, or
current relative translation.  It receives candidate physical attributes,
relative/counterpart motion history, the commanded action, robot response and
measured wrench.  A validation-fitted scalar calibration converts its binary
logit to a posterior, and removal of the validation class prior yields the
joint action-response log-likelihood ratio consumed by
``interaction_posterior.bayesian_interaction_update``.

Privileged MuJoCo patch labels are used only for train targets, validation
calibration, and scoring after evaluation predictions have been materialized.
This remains a synthetic diagnostic; it is not an R2 or real-robot result.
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

from .compositional_history_baseline import (
    build_compositional_history_case,
    contact_feature_names,
)
from .estimator_corpus import audit_estimator_corpus


def _json(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: Mapping) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def response_feature_names() -> list[str]:
    """Return features allowed in the response likelihood.

    Current relative translation, its covariance/visibility and the analytical
    point-contact probability are excluded so the learned likelihood cannot
    simply reconstruct the geometry prior that Bayes' rule will add later.
    Geometry kind/size, relative orientation, motion increments and robot
    dynamics remain valid conditioning variables for physical response.
    """

    result = []
    for name in contact_feature_names():
        if name == "point_contact_probability":
            continue
        if name.startswith("candidate_role:") or name == "candidate_is_none":
            continue
        if name.startswith("candidate_relative_translation_"):
            continue
        if name.startswith("candidate_std_"):
            continue
        if name in {"candidate_visible", "candidate_hypothesis_count"}:
            continue
        result.append(name)
    return result


def _response_feature_indices() -> np.ndarray:
    allowed = set(response_feature_names())
    return np.asarray([
        index for index, name in enumerate(contact_feature_names())
        if name in allowed
    ], dtype=np.int64)


@dataclass
class PatchResponseCase:
    case_id: str
    partition: str
    candidates: list[str]
    features: np.ndarray  # C x T x F, excluding the synthetic ``none`` state
    targets: np.ndarray | None = None  # C x T binary patch-presence labels


def _patch_targets(
    privileged_labels: Mapping,
    candidates: Sequence[str],
    sample_count: int,
) -> np.ndarray:
    rows = privileged_labels.get("waypoints")
    if not isinstance(rows, list) or len(rows) != sample_count:
        raise ValueError("privileged patch-label length differs from observations")
    result = np.zeros((len(candidates), sample_count), dtype=np.float32)
    for sample_index, row in enumerate(rows):
        measurement = row.get("native_contact") or {}
        patches = measurement.get("patches")
        if not isinstance(patches, list):
            raise ValueError(
                "response likelihood requires revision-v4 sparse patch labels")
        active = {
            str(patch.get("counterpart_entity_id")) for patch in patches}
        unknown = active - set(candidates)
        if unknown:
            raise ValueError(f"patch labels reference unknown candidates: {unknown}")
        for candidate_index, candidate in enumerate(candidates):
            result[candidate_index, sample_index] = float(candidate in active)
    return result


def build_patch_response_case(
    corpus_root: Path,
    estimator_item: Mapping,
    *,
    read_labels: bool,
) -> PatchResponseCase:
    history = build_compositional_history_case(
        corpus_root, estimator_item, read_labels=False)
    candidates = list(history.contact_candidates[1:])
    if not candidates:
        raise ValueError("patch likelihood requires a non-none candidate")
    indices = _response_feature_indices()
    features = np.asarray(
        history.contact_features[1:, :, indices], dtype=np.float32)
    if (features.shape != (
            len(candidates), history.contact_features.shape[1], len(indices))
            or not np.isfinite(features).all()):
        raise AssertionError("response-only feature contract violated")
    targets = None
    if read_labels:
        labels = _json(
            Path(corpus_root) / estimator_item["privileged_labels_path"])
        if labels.get("case_id") != history.case_id:
            raise ValueError("privileged patch-label case ID differs")
        targets = _patch_targets(labels, candidates, features.shape[1])
    return PatchResponseCase(
        case_id=history.case_id,
        partition=history.partition,
        candidates=candidates,
        features=features,
        targets=targets,
    )


def _model(torch, input_size: int, hidden_size: int):
    class SharedPatchResponseGRU(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                batch_first=True,
            )
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, 1),
            )

        def forward(self, value):
            encoded, _ = self.gru(value)
            return self.head(encoded)[..., 0]

    return SharedPatchResponseGRU()


def _normalize(
    features: np.ndarray,
    mean: np.ndarray,
    standard_deviation: np.ndarray,
) -> np.ndarray:
    return (features - mean[None, None, :]) / standard_deviation[None, None, :]


def _predict_raw_logits(
    torch,
    model,
    case: PatchResponseCase,
    mean: np.ndarray,
    standard_deviation: np.ndarray,
) -> np.ndarray:
    with torch.no_grad():
        result = model(torch.as_tensor(
            _normalize(case.features, mean, standard_deviation),
            dtype=torch.float32,
        )).cpu().numpy()
    if result.shape != case.features.shape[:2] or not np.isfinite(result).all():
        raise AssertionError("patch response model returned invalid logits")
    return result


def fit_logit_calibration(
    torch,
    raw_logits: np.ndarray,
    targets: np.ndarray,
    *,
    steps: int = 500,
    learning_rate: float = 0.03,
) -> dict[str, float]:
    """Fit one ranking-preserving Platt map on validation predictions."""

    logits = np.asarray(raw_logits, dtype=np.float32).reshape(-1)
    labels = np.asarray(targets, dtype=np.float32).reshape(-1)
    if (logits.shape != labels.shape or not len(labels)
            or not np.isfinite(logits).all()
            or not np.isin(labels, (0.0, 1.0)).all()):
        raise ValueError("calibration logits/targets are invalid")
    prior = float(labels.mean())
    if not 0.0 < prior < 1.0:
        raise ValueError("validation calibration needs both contact classes")
    if type(steps) is not int or steps < 1:
        raise ValueError("calibration steps must be a positive integer")
    torch.manual_seed(0)
    raw_scale = torch.nn.Parameter(torch.tensor(0.54132485))
    bias = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.Adam((raw_scale, bias), lr=learning_rate)
    x = torch.as_tensor(logits)
    y = torch.as_tensor(labels)
    for _ in range(steps):
        optimizer.zero_grad()
        scale = torch.nn.functional.softplus(raw_scale)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            scale * x + bias, y)
        loss.backward()
        optimizer.step()
    scale = float(torch.nn.functional.softplus(raw_scale).detach())
    return {
        "logit_scale": scale,
        "logit_bias": float(bias.detach()),
        "validation_contact_prior": prior,
        "validation_count": int(len(labels)),
        "validation_positive_count": int(labels.sum()),
    }


def calibrated_posterior_and_likelihood_ratio(
    raw_logits: np.ndarray,
    calibration: Mapping,
) -> tuple[np.ndarray, np.ndarray]:
    """Return calibrated posterior and response-history log likelihood ratio."""

    raw = np.asarray(raw_logits, dtype=float)
    scale = float(calibration["logit_scale"])
    bias = float(calibration["logit_bias"])
    prior = float(calibration["validation_contact_prior"])
    if (not np.isfinite(raw).all() or not math.isfinite(scale) or scale <= 0.0
            or not math.isfinite(bias) or not 0.0 < prior < 1.0):
        raise ValueError("invalid calibrated likelihood parameters")
    calibrated_logit = scale * raw + bias
    posterior = np.empty_like(calibrated_logit)
    positive = calibrated_logit >= 0.0
    posterior[positive] = 1.0 / (1.0 + np.exp(-calibrated_logit[positive]))
    exponential = np.exp(calibrated_logit[~positive])
    posterior[~positive] = exponential / (1.0 + exponential)
    prior_logit = math.log(prior) - math.log1p(-prior)
    return posterior, calibrated_logit - prior_logit


def _metrics(probability: np.ndarray, target: np.ndarray) -> dict:
    values = np.clip(np.asarray(probability, dtype=float).reshape(-1),
                     1e-9, 1.0 - 1e-9)
    labels = np.asarray(target, dtype=float).reshape(-1)
    predicted = values >= 0.5
    positive = labels == 1.0
    negative = ~positive
    positive_count = int(positive.sum())
    negative_count = int(negative.sum())
    if positive_count and negative_count:
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        ranks = np.empty(len(values), dtype=float)
        start = 0
        while start < len(values):
            end = start + 1
            while (end < len(values)
                   and sorted_values[end] == sorted_values[start]):
                end += 1
            ranks[order[start:end]] = 0.5 * (start + 1 + end)
            start = end
        auroc = (
            float(ranks[positive].sum())
            - positive_count * (positive_count + 1) / 2.0
        ) / (positive_count * negative_count)
        descending = np.argsort(-values, kind="stable")
        sorted_positive = positive[descending]
        cumulative = np.cumsum(sorted_positive)
        precision = cumulative / np.arange(1, len(values) + 1)
        average_precision = float(
            precision[sorted_positive].sum() / positive_count)
    else:
        auroc = None
        average_precision = None
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        mask = (values >= lower) & (values < lower + 0.1)
        if np.any(mask):
            ece += float(mask.mean()) * abs(
                float(values[mask].mean()) - float(labels[mask].mean()))
    return {
        "count": int(len(labels)),
        "positive_count": positive_count,
        "positive_rate": float(positive.mean()),
        "brier": float(np.mean((values - labels) ** 2)),
        "nll": float(-np.mean(
            labels * np.log(values) + (1.0 - labels) * np.log1p(-values))),
        "ece_10_bin": ece,
        "auroc": auroc,
        "average_precision": average_precision,
        "positive_probability_mean": (
            float(values[positive].mean()) if positive_count else None),
        "negative_probability_mean": (
            float(values[negative].mean()) if negative_count else None),
        "accuracy_at_0_5": float(np.mean(predicted == positive)),
        "contact_recall_at_0_5": (
            float(np.mean(predicted[positive])) if np.any(positive) else None),
        "separation_recall_at_0_5": (
            float(np.mean(~predicted[negative])) if np.any(negative) else None),
    }


def train_patch_response_likelihood(
    corpus_root: Path,
    output_dir: Path,
    *,
    seed: int = 0,
    hidden_size: int = 32,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    calibration_steps: int = 500,
) -> Path:
    """Train, validation-calibrate, and evaluate a shared patch likelihood."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("PyTorch is required") from error
    root = Path(corpus_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    if (type(seed) is not int or type(hidden_size) is not int or hidden_size < 4
            or type(epochs) is not int or epochs < 1
            or not math.isfinite(learning_rate) or learning_rate <= 0.0):
        raise ValueError("invalid patch-likelihood hyperparameters")
    manifest = _json(root / "estimator_manifest.json")
    by_partition = {
        partition: [item for item in manifest["cases"]
                    if item["partition"] == partition]
        for partition in ("train", "validation", "test")
    }
    if any(not by_partition[name] for name in by_partition):
        raise ValueError("train, validation and test partitions are required")

    training = [build_patch_response_case(root, item, read_labels=True)
                for item in by_partition["train"]]
    all_training = np.concatenate(
        [case.features.reshape(-1, case.features.shape[-1])
         for case in training], axis=0)
    feature_mean = all_training.mean(axis=0)
    feature_std = all_training.std(axis=0)
    feature_std = np.where(feature_std < 1e-6, 1.0, feature_std)

    torch.manual_seed(seed)
    model = _model(torch, len(response_feature_names()), hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = torch.zeros((), dtype=torch.float32)
        for case in training:
            logits = model(torch.as_tensor(
                _normalize(case.features, feature_mean, feature_std),
                dtype=torch.float32))
            loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(
                logits, torch.as_tensor(case.targets, dtype=torch.float32))
        loss = loss / len(training)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()

    # Materialize validation logits before reading validation labels.
    validation_cases = [
        build_patch_response_case(root, item, read_labels=False)
        for item in by_partition["validation"]]
    validation_logits = [
        _predict_raw_logits(
            torch, model, case, feature_mean, feature_std)
        for case in validation_cases]
    raw_validation_path = output / "validation_raw_logits.jsonl"
    with raw_validation_path.open("w", encoding="utf-8") as stream:
        for case, logits in zip(validation_cases, validation_logits):
            for candidate_index, candidate in enumerate(case.candidates):
                for sample_index, value in enumerate(logits[candidate_index]):
                    stream.write(json.dumps({
                        "case_id": case.case_id,
                        "partition": "validation",
                        "candidate": candidate,
                        "sample_index": sample_index,
                        "raw_logit": float(value),
                    }, sort_keys=True) + "\n")
    validation_targets = [
        build_patch_response_case(root, item, read_labels=True).targets
        for item in by_partition["validation"]]
    calibration = fit_logit_calibration(
        torch,
        np.concatenate([value.reshape(-1) for value in validation_logits]),
        np.concatenate([value.reshape(-1) for value in validation_targets]),
        steps=calibration_steps,
    )

    # Materialize sealed test predictions before opening test labels.
    test_cases = [
        build_patch_response_case(root, item, read_labels=False)
        for item in by_partition["test"]]
    test_logits = [
        _predict_raw_logits(
            torch, model, case, feature_mean, feature_std)
        for case in test_cases]
    prediction_path = output / "test_predictions.jsonl"
    test_probabilities = []
    with prediction_path.open("w", encoding="utf-8") as stream:
        for case, logits in zip(test_cases, test_logits):
            probability, log_lr = calibrated_posterior_and_likelihood_ratio(
                logits, calibration)
            test_probabilities.append(probability)
            for candidate_index, candidate in enumerate(case.candidates):
                for sample_index in range(logits.shape[1]):
                    stream.write(json.dumps({
                        "case_id": case.case_id,
                        "partition": "test",
                        "candidate": candidate,
                        "sample_index": sample_index,
                        "response_posterior": float(
                            probability[candidate_index, sample_index]),
                        "response_log_likelihood_ratio": float(
                            log_lr[candidate_index, sample_index]),
                    }, sort_keys=True) + "\n")
    test_targets = [
        build_patch_response_case(root, item, read_labels=True).targets
        for item in by_partition["test"]]

    model_path = output / "patch_response_likelihood.pt"
    torch.save({
        "schema": "precision_patch_response_likelihood_v1",
        "state_dict": model.state_dict(),
        "feature_names": response_feature_names(),
        "feature_mean": feature_mean.tolist(),
        "feature_std": feature_std.tolist(),
        "hidden_size": hidden_size,
        "calibration": calibration,
    }, model_path)
    validation_probability = [
        calibrated_posterior_and_likelihood_ratio(value, calibration)[0]
        for value in validation_logits]
    validation_probability_flat = np.concatenate([
        value.reshape(-1) for value in validation_probability])
    validation_target_flat = np.concatenate([
        value.reshape(-1) for value in validation_targets])
    test_probability_flat = np.concatenate([
        value.reshape(-1) for value in test_probabilities])
    test_target_flat = np.concatenate([
        value.reshape(-1) for value in test_targets])
    validation_prior = float(calibration["validation_contact_prior"])
    report = {
        "schema": "precision_patch_response_likelihood_report_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "claim_scope": (
            "synthetic_response_likelihood_diagnostic_only_not_R2_not_"
            "real_robot_evidence"),
        "feature_contract": {
            "geometry_prior_excluded": True,
            "current_relative_translation_excluded": True,
            "current_pose_uncertainty_and_visibility_excluded": True,
            "response_feature_names": response_feature_names(),
        },
        "training": {
            "seed": seed,
            "hidden_size": hidden_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "final_loss": losses[-1],
            "train_case_count": len(training),
        },
        "calibration": calibration,
        "validation_metrics": _metrics(
            validation_probability_flat,
            validation_target_flat,
        ),
        "test_metrics": _metrics(
            test_probability_flat,
            test_target_flat,
        ),
        "test_constant_validation_prior_baseline": _metrics(
            np.full(test_target_flat.shape, validation_prior, dtype=float),
            test_target_flat,
        ),
        "artifacts": {
            "model": model_path.name,
            "model_sha256": _sha256(model_path),
            "validation_raw_logits": raw_validation_path.name,
            "validation_raw_logits_sha256": _sha256(raw_validation_path),
            "test_predictions": prediction_path.name,
            "test_predictions_sha256": _sha256(prediction_path),
        },
        "passes_R2": False,
        "R2_missing": [
            "calibrated_real_response_likelihood",
            "validated_mesh_geometry_families",
            "multi_seed_held_out_mechanism_evidence",
            "matched_raw_history_and_explicit_belief_decision_test",
        ],
    }
    report_path = output / "patch_response_likelihood_report.json"
    _write_json(report_path, report)
    return report_path
