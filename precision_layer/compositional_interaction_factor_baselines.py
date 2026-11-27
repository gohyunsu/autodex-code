"""Matched point-state and causal-history interaction-factor baselines.

Both baselines use the same candidate-conditioned GRU and factor heads.  The
point-state baseline resets recurrent state at every sample by presenting a
sequence of length one; the history baseline processes each complete causal
sequence.  Parameter counts and deployment-visible features are therefore
matched while temporal memory is the only architectural difference.

The model predicts a variable-support contact identity and three reusable
physical factors: contact phase, relative motion and counterpart response.
It never receives a task, case, stage, predicate or entity identifier.  Mode
sidecars are opened for training cases, while held-out sidecars are not read
until every held-out prediction has been materialized.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np

from .compositional_history_baseline import (
    CompositionalHistoryCase,
    build_compositional_history_case,
    contact_feature_names,
)
from .compositional_interaction_modes import (
    CONTACT_PHASES,
    COUNTERPART_RESPONSES,
    RELATIVE_MOTION_MODES,
    validate_interaction_mode_sidecar,
)
from .estimator_corpus import audit_estimator_corpus


CONTACT_PHASE_CONDITIONAL = ("onset", "sustained")
RELATIVE_MOTION_CONDITIONAL = ("sticking", "sliding")
MOVABLE_RESPONSE_CONDITIONAL = ("no_transfer", "transfer")


def _json(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: Mapping | Sequence) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class InteractionFactorCase:
    history: CompositionalHistoryCase
    contact_targets: np.ndarray | None = None
    phase_targets: np.ndarray | None = None
    relative_targets: np.ndarray | None = None
    response_targets: np.ndarray | None = None


def _mode_case_map(mode_manifest: Mapping) -> Dict[str, Mapping]:
    result = {}
    for item in mode_manifest["cases"]:
        case_id = str(item["case_id"])
        if case_id in result:
            raise ValueError(f"duplicate interaction-mode case: {case_id}")
        result[case_id] = item
    return result


def build_interaction_factor_case(
    corpus_root: Path,
    estimator_item: Mapping,
    *,
    mode_root: Path | None = None,
    mode_item: Mapping | None = None,
    read_labels: bool,
) -> InteractionFactorCase:
    """Build features before optionally opening a privileged mode sidecar."""

    history = build_compositional_history_case(
        corpus_root, estimator_item, read_labels=False)
    result = InteractionFactorCase(history=history)
    if not read_labels:
        return result
    if mode_root is None or mode_item is None:
        raise ValueError("mode root and item are required when reading labels")
    if str(mode_item["case_id"]) != history.case_id:
        raise ValueError("estimator and interaction-mode case IDs differ")
    sidecar_path = Path(mode_root) / mode_item["interaction_mode_labels_path"]
    sidecar = _json(sidecar_path)
    errors = validate_interaction_mode_sidecar(sidecar)
    if errors:
        raise ValueError(
            f"invalid interaction-mode sidecar {history.case_id}: {errors}")
    rows = sidecar["waypoints"]
    if len(rows) != history.contact_features.shape[1]:
        raise ValueError(f"case {history.case_id} mode length mismatch")
    candidates = history.contact_candidates
    result.contact_targets = np.asarray([
        candidates.index(str(row["contact_identity"])) for row in rows],
        dtype=np.int64)
    result.phase_targets = np.asarray([
        CONTACT_PHASES.index(str(row["contact_phase"])) for row in rows],
        dtype=np.int64)
    result.relative_targets = np.asarray([
        RELATIVE_MOTION_MODES.index(str(row["relative_motion_mode"]))
        for row in rows], dtype=np.int64)
    result.response_targets = np.asarray([
        COUNTERPART_RESPONSES.index(str(row["counterpart_response"]))
        for row in rows], dtype=np.int64)
    return result


def _candidate_factor_model(torch, input_size: int, hidden_size: int):
    class CandidateFactorGRU(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(
                input_size=input_size, hidden_size=hidden_size,
                batch_first=True)
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, hidden_size), torch.nn.Tanh())
            self.contact_head = torch.nn.Linear(hidden_size, 1)
            self.phase_head = torch.nn.Linear(hidden_size, 2)
            self.relative_head = torch.nn.Linear(hidden_size, 2)
            self.response_head = torch.nn.Linear(hidden_size, 2)

        def forward(self, value):
            encoded, _ = self.gru(value)
            hidden = self.trunk(encoded)
            return {
                "contact": self.contact_head(hidden)[..., 0],
                "phase": self.phase_head(hidden),
                "relative": self.relative_head(hidden),
                "response": self.response_head(hidden),
            }

    return CandidateFactorGRU()


def _forward(torch, model, value, *, use_history: bool):
    """Return CxTx... outputs with or without recurrent memory."""

    if use_history:
        return model(value)
    candidate_count, sample_count, feature_count = value.shape
    flattened = value.reshape(candidate_count * sample_count, 1, feature_count)
    raw = model(flattened)
    return {
        key: tensor.reshape(
            candidate_count, sample_count, *tensor.shape[2:])
        for key, tensor in raw.items()
    }


def _balanced_weights(
    targets: Sequence[int],
    class_count: int,
    *,
    exponent: float = 0.5,
) -> np.ndarray:
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=class_count)
    if np.any(counts == 0):
        raise ValueError(f"training factor is missing classes: {counts.tolist()}")
    if not math.isfinite(exponent) or not 0.0 < exponent <= 1.0:
        raise ValueError("class-weight exponent must be in (0, 1]")
    weights = counts.astype(float) ** -exponent
    return weights / weights.mean()


def _candidate_movable_flags(case: CompositionalHistoryCase) -> np.ndarray:
    feature_index = contact_feature_names().index("candidate_movable")
    values = case.contact_features[:, 0, feature_index]
    return np.asarray(values > 0.5, dtype=bool)


def _train_model(
    torch,
    training: Sequence[InteractionFactorCase],
    *,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    hidden_size: int,
    seed: int,
    epochs: int,
    learning_rate: float,
    use_history: bool,
    response_class_weight_exponent: float,
):
    torch.manual_seed(seed)
    model = _candidate_factor_model(
        torch, len(contact_feature_names()), hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    contact_event_targets = np.concatenate([
        np.asarray(case.contact_targets != 0, dtype=np.int64)
        for case in training])
    event_weights = _balanced_weights(contact_event_targets, 2)
    phase_targets = np.concatenate([
        case.phase_targets[case.contact_targets != 0] - 1
        for case in training])
    relative_targets = np.concatenate([
        case.relative_targets[case.contact_targets != 0] - 1
        for case in training])
    response_targets = np.concatenate([
        case.response_targets[np.isin(case.response_targets, (2, 3))] - 2
        for case in training])
    phase_weights = _balanced_weights(phase_targets, 2)
    relative_weights = _balanced_weights(relative_targets, 2)
    response_weights = _balanced_weights(
        response_targets, 2, exponent=response_class_weight_exponent)

    phase_loss = torch.nn.CrossEntropyLoss(
        weight=torch.as_tensor(phase_weights, dtype=torch.float32))
    relative_loss = torch.nn.CrossEntropyLoss(
        weight=torch.as_tensor(relative_weights, dtype=torch.float32))
    response_loss = torch.nn.CrossEntropyLoss(
        weight=torch.as_tensor(response_weights, dtype=torch.float32))
    losses = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = torch.zeros((), dtype=torch.float32)
        for case in training:
            history = case.history
            value = torch.as_tensor(
                (history.contact_features - feature_mean) / feature_std,
                dtype=torch.float32)
            output = _forward(
                torch, model, value, use_history=use_history)
            point = torch.as_tensor(
                history.contact_features[:, :, 0].T,
                dtype=torch.float32)
            contact_logits = (
                torch.log(torch.clamp(point, min=1e-6))
                + output["contact"].transpose(0, 1))
            contact_target = torch.as_tensor(
                case.contact_targets, dtype=torch.long)
            contact_log_probability = torch.log_softmax(contact_logits, dim=1)
            row = torch.arange(len(contact_target))
            sample_weights = torch.as_tensor(
                np.where(case.contact_targets == 0,
                         event_weights[0], event_weights[1]),
                dtype=torch.float32)
            case_loss = torch.mean(
                -contact_log_probability[row, contact_target] * sample_weights)

            contact_mask = contact_target != 0
            if bool(torch.any(contact_mask)):
                contact_rows = row[contact_mask]
                contact_candidates = contact_target[contact_mask]
                selected_phase = output["phase"].permute(1, 0, 2)[
                    contact_rows, contact_candidates]
                selected_relative = output["relative"].permute(1, 0, 2)[
                    contact_rows, contact_candidates]
                case_loss = case_loss + phase_loss(
                    selected_phase,
                    torch.as_tensor(
                        case.phase_targets[case.contact_targets != 0] - 1,
                        dtype=torch.long))
                case_loss = case_loss + relative_loss(
                    selected_relative,
                    torch.as_tensor(
                        case.relative_targets[case.contact_targets != 0] - 1,
                        dtype=torch.long))

            movable_response_mask = np.isin(case.response_targets, (2, 3))
            if np.any(movable_response_mask):
                response_rows = row[torch.as_tensor(movable_response_mask)]
                response_candidates = contact_target[
                    torch.as_tensor(movable_response_mask)]
                selected_response = output["response"].permute(1, 0, 2)[
                    response_rows, response_candidates]
                case_loss = case_loss + response_loss(
                    selected_response,
                    torch.as_tensor(
                        case.response_targets[movable_response_mask] - 2,
                        dtype=torch.long))
            loss = loss + case_loss
        loss = loss / len(training)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return model, losses, {
        "contact_event": event_weights.tolist(),
        "phase": phase_weights.tolist(),
        "relative_motion": relative_weights.tolist(),
        "movable_response": response_weights.tolist(),
    }


def _predict_case(
    torch,
    model,
    case: CompositionalHistoryCase,
    *,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    use_history: bool,
) -> dict:
    value = torch.as_tensor(
        (case.contact_features - feature_mean) / feature_std,
        dtype=torch.float32)
    with torch.no_grad():
        output = _forward(torch, model, value, use_history=use_history)
        point = torch.as_tensor(
            case.contact_features[:, :, 0].T, dtype=torch.float32)
        contact_logits = (
            torch.log(torch.clamp(point, min=1e-6))
            + output["contact"].transpose(0, 1))
        contact = torch.softmax(contact_logits, dim=1).cpu().numpy()
        phase_conditional = torch.softmax(
            output["phase"], dim=2).permute(1, 0, 2).cpu().numpy()
        relative_conditional = torch.softmax(
            output["relative"], dim=2).permute(1, 0, 2).cpu().numpy()
        response_conditional = torch.softmax(
            output["response"], dim=2).permute(1, 0, 2).cpu().numpy()

    sample_count, candidate_count = contact.shape
    phase = np.zeros((sample_count, len(CONTACT_PHASES)), dtype=float)
    relative = np.zeros(
        (sample_count, len(RELATIVE_MOTION_MODES)), dtype=float)
    response = np.zeros(
        (sample_count, len(COUNTERPART_RESPONSES)), dtype=float)
    phase[:, 0] = contact[:, 0]
    relative[:, 0] = contact[:, 0]
    response[:, 0] = contact[:, 0]
    movable = _candidate_movable_flags(case)
    for candidate in range(1, candidate_count):
        probability = contact[:, candidate]
        phase[:, 1:] += probability[:, None] * phase_conditional[:, candidate]
        relative[:, 1:] += (
            probability[:, None] * relative_conditional[:, candidate])
        if movable[candidate]:
            response[:, 2:] += (
                probability[:, None] * response_conditional[:, candidate])
        else:
            response[:, 1] += probability
    for name, probability in (
            ("contact phase", phase), ("relative motion", relative),
            ("counterpart response", response)):
        if not np.allclose(probability.sum(axis=1), 1.0, atol=1e-6):
            raise AssertionError(f"{name} probabilities do not normalize")
    return {
        "contact": contact,
        "phase": phase,
        "relative": relative,
        "response": response,
        "phase_by_candidate": phase_conditional,
        "relative_by_candidate": relative_conditional,
        "response_by_candidate": response_conditional,
        "candidate_movable": movable,
    }


def _ece(probabilities: np.ndarray, targets: np.ndarray, bins: int = 10) -> float:
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == targets
    result = 0.0
    for lower in np.linspace(0.0, 1.0, bins, endpoint=False):
        upper = lower + 1.0 / bins
        mask = (confidence >= lower) & (
            confidence <= upper if upper >= 1.0 else confidence < upper)
        if np.any(mask):
            result += float(np.mean(mask)) * abs(
                float(np.mean(correct[mask])) - float(np.mean(confidence[mask])))
    return result


def _multiclass_metrics(
    probabilities: np.ndarray,
    targets: np.ndarray,
    vocabulary: Sequence[str],
) -> dict:
    probabilities = np.asarray(probabilities, dtype=float)
    targets = np.asarray(targets, dtype=np.int64)
    if probabilities.shape != (len(targets), len(vocabulary)):
        raise ValueError("probability/target shape mismatch")
    prediction = probabilities.argmax(axis=1)
    one_hot = np.eye(len(vocabulary), dtype=float)[targets]
    recalls = {}
    f1s = []
    supports = {}
    for index, name in enumerate(vocabulary):
        truth = targets == index
        guessed = prediction == index
        tp = int(np.sum(truth & guessed))
        support = int(np.sum(truth))
        predicted_count = int(np.sum(guessed))
        recall = float(tp / support) if support else None
        precision = float(tp / predicted_count) if predicted_count else None
        if support:
            denominator = (
                0.0 if precision is None or recall is None
                else precision + recall)
            f1s.append(0.0 if denominator == 0 else 2 * precision * recall / denominator)
        recalls[name] = recall
        supports[name] = support
    row = np.arange(len(targets))
    return {
        "accuracy": float(np.mean(prediction == targets)),
        "macro_f1_supported_classes": float(np.mean(f1s)),
        "nll": float(np.mean(-np.log(np.clip(
            probabilities[row, targets], 1e-9, 1.0)))),
        "multiclass_brier": float(np.mean(np.sum(
            (probabilities - one_hot) ** 2, axis=1))),
        "ece_10_bin": _ece(probabilities, targets),
        "support": supports,
        "recall": recalls,
    }


def _score_records(records: Sequence[Mapping]) -> dict:
    factor_contracts = (
        ("phase", CONTACT_PHASES),
        ("relative", RELATIVE_MOTION_MODES),
        ("response", COUNTERPART_RESPONSES),
    )
    result = {}
    for name, vocabulary in factor_contracts:
        probabilities = np.asarray([
            row["prediction"][name] for row in records], dtype=float)
        targets = np.asarray([
            row["truth"][name] for row in records], dtype=np.int64)
        result[name] = _multiclass_metrics(probabilities, targets, vocabulary)

    contact_correct = []
    contact_only = []
    joint = []
    for row in records:
        candidates = row["contact_candidates"]
        contact_prediction = int(np.argmax(row["prediction"]["contact"]))
        contact_target = int(row["truth"]["contact"])
        contact_correct.append(contact_prediction == contact_target)
        if candidates[contact_target] != "none":
            contact_only.append(contact_prediction == contact_target)
        joint.append(
            contact_prediction == contact_target and
            int(np.argmax(row["prediction"]["phase"])) == row["truth"]["phase"] and
            int(np.argmax(row["prediction"]["relative"])) == row["truth"]["relative"] and
            int(np.argmax(row["prediction"]["response"])) == row["truth"]["response"])
    result["contact_identity_top1"] = float(np.mean(contact_correct))
    result["contact_identity_top1_contact_only"] = float(np.mean(contact_only))
    result["joint_contact_and_factor_accuracy"] = float(np.mean(joint))

    contact_mask = np.asarray([
        row["contact_candidates"][row["truth"]["contact"]] != "none"
        for row in records], dtype=bool)
    for name, vocabulary in factor_contracts:
        probabilities = np.asarray([
            row["prediction"][name] for row in records], dtype=float)[contact_mask]
        targets = np.asarray([
            row["truth"][name] for row in records], dtype=np.int64)[contact_mask]
        result[f"{name}_contact_only"] = _multiclass_metrics(
            probabilities, targets, vocabulary)
        oracle_key = f"{name}_given_oracle_contact"
        oracle_probabilities = np.asarray([
            row["prediction"][oracle_key] for row in records],
            dtype=float)[contact_mask]
        result[f"{name}_oracle_contact_only"] = _multiclass_metrics(
            oracle_probabilities, targets, vocabulary)
    return result


def _score_records_by_partition(records: Sequence[Mapping]) -> dict:
    """Keep validation and sealed-test evidence separate in every report."""

    partitions = sorted({str(row["partition"]) for row in records})
    return {
        partition: _score_records([
            row for row in records if row["partition"] == partition])
        for partition in partitions
    }


def _materialize_records(
    predictions: Mapping[str, Mapping],
    mode_root: Path,
    mode_items: Mapping[str, Mapping],
) -> list[dict]:
    """Open evaluation sidecars only after all predictions already exist."""

    records = []
    for case_id, prediction in predictions.items():
        case = prediction["case"]
        sidecar = _json(
            Path(mode_root) /
            mode_items[case_id]["interaction_mode_labels_path"])
        errors = validate_interaction_mode_sidecar(sidecar)
        if errors:
            raise ValueError(
                f"invalid interaction-mode sidecar {case_id}: {errors}")
        rows = sidecar["waypoints"]
        if len(rows) != case.contact_features.shape[1]:
            raise ValueError(f"case {case_id} mode length mismatch")
        for index, row in enumerate(rows):
            contact_target = case.contact_candidates.index(
                str(row["contact_identity"]))
            if contact_target == 0:
                phase_given_contact = [1.0, 0.0, 0.0]
                relative_given_contact = [1.0, 0.0, 0.0]
                response_given_contact = [1.0, 0.0, 0.0, 0.0]
            else:
                phase_given_contact = [
                    0.0,
                    *prediction["values"]["phase_by_candidate"][
                        index, contact_target].tolist(),
                ]
                relative_given_contact = [
                    0.0,
                    *prediction["values"]["relative_by_candidate"][
                        index, contact_target].tolist(),
                ]
                if prediction["values"]["candidate_movable"][contact_target]:
                    response_given_contact = [
                        0.0, 0.0,
                        *prediction["values"]["response_by_candidate"][
                            index, contact_target].tolist(),
                    ]
                else:
                    response_given_contact = [0.0, 1.0, 0.0, 0.0]
            records.append({
                "sample_id": f"{case_id}:waypoint_{index:04d}",
                "partition": case.partition,
                "contact_candidates": case.contact_candidates,
                "candidate_movable": prediction["values"][
                    "candidate_movable"].tolist(),
                "prediction": {
                    "contact": prediction["values"]["contact"][index].tolist(),
                    "phase": prediction["values"]["phase"][index].tolist(),
                    "relative": prediction["values"]["relative"][index].tolist(),
                    "response": prediction["values"]["response"][index].tolist(),
                    "phase_given_oracle_contact": phase_given_contact,
                    "relative_given_oracle_contact": relative_given_contact,
                    "response_given_oracle_contact": response_given_contact,
                },
                "truth": {
                    "contact": contact_target,
                    "phase": CONTACT_PHASES.index(
                        str(row["contact_phase"])),
                    "relative": RELATIVE_MOTION_MODES.index(
                        str(row["relative_motion_mode"])),
                    "response": COUNTERPART_RESPONSES.index(
                        str(row["counterpart_response"])),
                },
            })
    return records


def run_interaction_factor_baselines(
    corpus_root: Path,
    mode_root: Path,
    output_dir: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    seed: int = 0,
    hidden_size: int = 32,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    response_class_weight_exponent: float = 0.5,
) -> Path:
    """Train matched point/history models and export held-out evidence."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("PyTorch is required") from error
    corpus = Path(corpus_root).expanduser().resolve()
    modes = Path(mode_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    errors = audit_estimator_corpus(corpus)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    requested = set(partitions)
    if not requested or not requested <= {"validation", "test"}:
        raise ValueError("evaluation partitions must be validation/test")
    if (type(seed) is not int or type(hidden_size) is not int or hidden_size < 4
            or type(epochs) is not int or epochs < 1
            or not math.isfinite(learning_rate) or learning_rate <= 0
            or not math.isfinite(response_class_weight_exponent)
            or not 0.0 < response_class_weight_exponent <= 1.0):
        raise ValueError("invalid interaction-factor hyperparameters")

    estimator_manifest_path = corpus / "estimator_manifest.json"
    mode_manifest_path = modes / "interaction_mode_manifest.json"
    estimator_manifest = _json(estimator_manifest_path)
    mode_manifest = _json(mode_manifest_path)
    if mode_manifest.get("privileged_evaluation_only") is not True:
        raise ValueError("interaction labels must be privileged sidecars")
    mode_items = _mode_case_map(mode_manifest)
    estimator_items = {
        str(item["case_id"]): item for item in estimator_manifest["cases"]}
    if set(mode_items) != set(estimator_items):
        raise ValueError("estimator and interaction-mode case sets differ")

    training = [build_interaction_factor_case(
        corpus, item, mode_root=modes, mode_item=mode_items[str(item["case_id"])],
        read_labels=True)
        for item in estimator_manifest["cases"] if item["partition"] == "train"]
    evaluation_items = [
        item for item in estimator_manifest["cases"]
        if item["partition"] in requested]
    if not training or not evaluation_items:
        raise ValueError("train and evaluation cases are required")
    # Feature materialization includes multi-view SE(3) filtering.  It is
    # independent of the baseline and is intentionally shared so runtime and
    # numerical inputs cannot differ between the matched comparisons.
    evaluation_cases = [build_interaction_factor_case(
        corpus, item, read_labels=False).history
        for item in evaluation_items]

    matrix = np.concatenate([
        case.history.contact_features.reshape(
            -1, case.history.contact_features.shape[-1])
        for case in training], axis=0)
    feature_mean = matrix.mean(axis=0)
    feature_std = matrix.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    baseline_contracts = {
        "point_state": False,
        "causal_history": True,
    }
    reports = {}
    for baseline, use_history in baseline_contracts.items():
        model, losses, class_weights = _train_model(
            torch, training, feature_mean=feature_mean,
            feature_std=feature_std, hidden_size=hidden_size,
            seed=seed, epochs=epochs, learning_rate=learning_rate,
            use_history=use_history,
            response_class_weight_exponent=response_class_weight_exponent)
        model.eval()
        predictions = {}
        for case in evaluation_cases:
            predictions[case.case_id] = {
                "case": case,
                "values": _predict_case(
                    torch, model, case, feature_mean=feature_mean,
                    feature_std=feature_std, use_history=use_history),
            }
        records = _materialize_records(
            predictions, modes, mode_items)
        sample_path = output / f"{baseline}_samples.json"
        _write_json(sample_path, records)
        model_path = output / f"{baseline}_model.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "feature_names": contact_feature_names(),
            "hidden_size": hidden_size,
            "use_history": use_history,
            "seed": seed,
            "response_class_weight_exponent": (
                response_class_weight_exponent),
        }, model_path)
        reports[baseline] = {
            "model_path": str(model_path),
            "model_sha256": _sha256(model_path),
            "sample_path": str(sample_path),
            "sample_sha256": _sha256(sample_path),
            "parameter_count": int(sum(
                parameter.numel() for parameter in model.parameters())),
            "uses_causal_history": use_history,
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "class_weights": class_weights,
            "metrics": _score_records(records),
            "metrics_by_partition": _score_records_by_partition(records),
        }

    report = {
        "schema": "precision_compositional_interaction_factor_baselines_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "corpus_manifest": str(estimator_manifest_path),
        "corpus_manifest_sha256": _sha256(estimator_manifest_path),
        "interaction_mode_manifest": str(mode_manifest_path),
        "interaction_mode_manifest_sha256": _sha256(mode_manifest_path),
        "training_partitions": ["train"],
        "evaluation_partitions": sorted(requested),
        "prediction_before_evaluation_label_read": True,
        "task_case_stage_predicate_or_entity_ids_as_features": False,
        "same_features_heads_parameter_count_and_optimizer": True,
        "only_architectural_difference": (
            "recurrent_state_reset_each_sample_vs_causal_sequence_history"),
        "seed": seed,
        "hidden_size": hidden_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "response_class_weight_exponent": response_class_weight_exponent,
        "feature_names": contact_feature_names(),
        "factor_vocabularies": {
            "contact_phase": CONTACT_PHASES,
            "relative_motion": RELATIVE_MOTION_MODES,
            "counterpart_response": COUNTERPART_RESPONSES,
        },
        "baselines": reports,
        "claim_scope": (
            "synthetic_matched_interaction_factor_identifiability_diagnostic_"
            "not_R2_or_real_generalization_evidence"),
    }
    report_path = output / "interaction_factor_baseline_report.json"
    _write_json(report_path, report)
    return report_path
