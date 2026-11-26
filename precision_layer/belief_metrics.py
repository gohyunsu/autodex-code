"""Calibration metrics for task-name-free active-constraint beliefs."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Dict, List, Mapping, Sequence


_Z_SCORES = {
    "50pct": 0.6744897501960817,
    "90pct": 1.6448536269514722,
    "95pct": 1.959963984540054,
}


def _finite(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _probability(value: object, name: str) -> float:
    result = _finite(value, name)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return result


def _index(items: object, *, kind: str) -> Dict[str, Mapping]:
    if not isinstance(items, list) or not items:
        raise ValueError(f"{kind} must be a non-empty list")
    result: Dict[str, Mapping] = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"{kind} item must be an object")
        predicate_id = item.get("predicate_id")
        if not isinstance(predicate_id, str) or not predicate_id:
            raise ValueError(f"{kind} predicate_id must be non-empty")
        if predicate_id in result:
            raise ValueError(f"duplicate {kind} predicate_id: {predicate_id}")
        result[predicate_id] = item
    return result


def validate_sample(sample: Mapping) -> None:
    """Validate semantic invariants beyond the companion JSON Schema."""

    if sample.get("schema") != "precision_active_constraint_belief_sample_v1":
        raise ValueError("unsupported active-constraint belief sample")
    prediction = sample.get("prediction")
    truth = sample.get("truth")
    if not isinstance(prediction, dict) or not isinstance(truth, dict):
        raise ValueError("sample requires prediction and truth objects")
    predictions = _index(
        prediction.get("predicate_beliefs"), kind="prediction")
    labels = _index(truth.get("predicates"), kind="truth")
    if set(predictions) != set(labels):
        raise ValueError("prediction and truth predicate IDs differ")
    for predicate_id, item in predictions.items():
        _probability(item.get("probability_active"),
                     f"{predicate_id}.probability_active")
        _probability(item.get("probability_violation"),
                     f"{predicate_id}.probability_violation")
        _finite(item.get("normalized_margin_mean"),
                f"{predicate_id}.normalized_margin_mean")
        standard_deviation = _finite(
            item.get("normalized_margin_std"),
            f"{predicate_id}.normalized_margin_std")
        if standard_deviation <= 0:
            raise ValueError("normalized_margin_std must be positive")
    for predicate_id, item in labels.items():
        if type(item.get("active")) is not bool:
            raise ValueError(f"{predicate_id}.active must be boolean")
        if type(item.get("violated")) is not bool:
            raise ValueError(f"{predicate_id}.violated must be boolean")
        if item["violated"] and not item["active"]:
            raise ValueError(
                f"{predicate_id}.violated cannot be true while inactive")
        _finite(item.get("normalized_margin"),
                f"{predicate_id}.normalized_margin")
    contact_probabilities = prediction.get("contact_identity_probabilities")
    contact_truth = truth.get("contact_identity")
    if contact_truth is not None:
        if not isinstance(contact_truth, str) or not contact_truth:
            raise ValueError("contact_identity must be a non-empty string or null")
        if not isinstance(contact_probabilities, dict) or not contact_probabilities:
            raise ValueError("contact identity truth requires predicted probabilities")
        probabilities = {
            key: _probability(value, f"contact_identity_probabilities.{key}")
            for key, value in contact_probabilities.items()
        }
        if contact_truth not in probabilities:
            raise ValueError("true contact identity is absent from prediction support")
        if not math.isclose(sum(probabilities.values()), 1.0,
                            rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("contact identity probabilities must sum to one")


def _ece(probabilities: Sequence[float], labels: Sequence[int], bins: int) -> float:
    error = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        members = [
            item for item, value in enumerate(probabilities)
            if lower <= value < upper or (index == bins - 1 and value == 1.0)
        ]
        if not members:
            continue
        confidence = sum(probabilities[item] for item in members) / len(members)
        frequency = sum(labels[item] for item in members) / len(members)
        error += len(members) / len(probabilities) * abs(confidence - frequency)
    return error


def score_samples(
    samples: Sequence[Mapping],
    *,
    ece_bins: int = 10,
    violation_alert_threshold: float = 0.5,
) -> dict:
    """Score explicit margins, activations, violations, and contact identity."""

    if not samples:
        raise ValueError("at least one belief sample is required")
    if ece_bins < 2:
        raise ValueError("ece_bins must be at least two")
    violation_alert_threshold = _probability(
        violation_alert_threshold, "violation_alert_threshold")
    active_probabilities: List[float] = []
    active_labels: List[int] = []
    violation_probabilities: List[float] = []
    violation_labels: List[int] = []
    absolute_errors: List[float] = []
    margin_nlls: List[float] = []
    coverage = {name: [] for name in _Z_SCORES}
    active_recalls: List[float] = []
    contact_nlls: List[float] = []
    contact_correct: List[bool] = []
    contact_labels: List[str] = []
    contact_predictions: List[str] = []

    for sample in samples:
        validate_sample(sample)
        predictions = _index(
            sample["prediction"]["predicate_beliefs"], kind="prediction")
        labels = _index(sample["truth"]["predicates"], kind="truth")
        true_active = {key for key, value in labels.items() if value["active"]}
        ranked = sorted(
            predictions,
            key=lambda key: (-float(predictions[key]["probability_active"]), key))
        if true_active:
            selected = set(ranked[:len(true_active)])
            active_recalls.append(len(selected & true_active) / len(true_active))

        for predicate_id, predicted in predictions.items():
            actual = labels[predicate_id]
            active_probabilities.append(float(predicted["probability_active"]))
            active_labels.append(int(actual["active"]))
            violation_probabilities.append(float(predicted["probability_violation"]))
            violation_labels.append(int(actual["violated"]))
            mean = float(predicted["normalized_margin_mean"])
            standard_deviation = float(predicted["normalized_margin_std"])
            error = float(actual["normalized_margin"]) - mean
            absolute_errors.append(abs(error))
            margin_nlls.append(
                0.5 * math.log(2.0 * math.pi * standard_deviation ** 2)
                + 0.5 * (error / standard_deviation) ** 2)
            for name, z_score in _Z_SCORES.items():
                coverage[name].append(abs(error) <= z_score * standard_deviation)

        contact_truth = sample["truth"].get("contact_identity")
        if contact_truth is not None:
            probabilities = sample["prediction"]["contact_identity_probabilities"]
            contact_nlls.append(-math.log(max(float(probabilities[contact_truth]), 1e-12)))
            best = sorted(probabilities, key=lambda key: (-probabilities[key], key))[0]
            contact_correct.append(best == contact_truth)
            contact_labels.append(contact_truth)
            contact_predictions.append(best)

    count = len(active_labels)
    physically_violated = [
        probability for probability, label in
        zip(violation_probabilities, violation_labels) if label == 1]
    physically_satisfied = [
        probability for probability, label in
        zip(violation_probabilities, violation_labels) if label == 0]
    contact_classes = sorted(set(contact_labels))
    contact_per_class_recall = {
        identity: (
            sum(prediction == identity
                for truth, prediction in zip(
                    contact_labels, contact_predictions)
                if truth == identity)
            / sum(truth == identity for truth in contact_labels))
        for identity in contact_classes
    }
    contact_only_indices = [
        index for index, truth in enumerate(contact_labels)
        if truth != "none"]
    contact_confusion = Counter(zip(contact_labels, contact_predictions))
    return {
        "schema": "precision_active_constraint_belief_metrics_v1",
        "samples": len(samples),
        "predicate_predictions": count,
        "active_constraint_brier": sum(
            (probability - label) ** 2
            for probability, label in zip(active_probabilities, active_labels)) / count,
        "active_constraint_ece": _ece(
            active_probabilities, active_labels, ece_bins),
        "violation_probability_brier": sum(
            (probability - label) ** 2
            for probability, label in zip(violation_probabilities, violation_labels)) / count,
        "violation_probability_ece": _ece(
            violation_probabilities, violation_labels, ece_bins),
        "violation_alert_threshold": violation_alert_threshold,
        "false_safe_rate": (
            sum(value < violation_alert_threshold for value in physically_violated)
            / len(physically_violated) if physically_violated else None),
        "false_alarm_rate": (
            sum(value >= violation_alert_threshold for value in physically_satisfied)
            / len(physically_satisfied) if physically_satisfied else None),
        "normalized_margin_mae": sum(absolute_errors) / count,
        "normalized_margin_gaussian_nll": sum(margin_nlls) / count,
        "credible_interval_coverage": {
            name: sum(values) / len(values) for name, values in coverage.items()},
        "active_set_recall_at_true_count": (
            sum(active_recalls) / len(active_recalls) if active_recalls else None),
        "contact_identity_samples": len(contact_nlls),
        "contact_identity_top1_accuracy": (
            sum(contact_correct) / len(contact_correct) if contact_correct else None),
        "contact_identity_nll": (
            sum(contact_nlls) / len(contact_nlls) if contact_nlls else None),
        "contact_identity_per_class_recall": (
            contact_per_class_recall if contact_labels else None),
        "contact_identity_macro_recall": (
            sum(contact_per_class_recall.values()) / len(contact_per_class_recall)
            if contact_per_class_recall else None),
        "contact_only_samples": len(contact_only_indices),
        "contact_only_top1_accuracy": (
            sum(contact_correct[index] for index in contact_only_indices)
            / len(contact_only_indices) if contact_only_indices else None),
        "contact_only_nll": (
            sum(contact_nlls[index] for index in contact_only_indices)
            / len(contact_only_indices) if contact_only_indices else None),
        "contact_identity_confusion": ({
            truth: {
                prediction: contact_confusion[(truth, prediction)]
                for prediction in contact_classes
                if contact_confusion[(truth, prediction)]
            }
            for truth in contact_classes
        } if contact_labels else None),
        "ece_bins": ece_bins,
    }


def load_jsonl(path: Path) -> List[dict]:
    samples: List[dict] = []
    for line_number, line in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"line {line_number} is not a JSON object")
        samples.append(value)
    if not samples:
        raise ValueError("belief JSONL contains no samples")
    return samples
