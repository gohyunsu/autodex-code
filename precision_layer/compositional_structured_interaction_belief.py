"""Explicit variable-support belief over reusable interaction factors.

The belief consumes only already-materialized point-state emissions.  It does
not receive task, case, stage, predicate or entity identifiers.  Contact
identity is filtered with a variable-size HMM; contact phase is derived from
the posterior transition joint; and candidate-conditioned relative-motion and
movable-response substates persist only while the same contact persists.

Privileged interaction labels are opened only after every structured
prediction has been materialized.  This makes the module suitable for a
validation-selected development run followed by one separately sealed run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .compositional_history_baseline import contact_feature_names
from .compositional_interaction_factor_baselines import (
    _candidate_factor_model,
    _json,
    _materialize_records,
    _mode_case_map,
    _predict_case,
    _score_records,
    _score_records_by_partition,
    _sha256,
    _write_json,
    build_interaction_factor_case,
)
from .estimator_corpus import audit_estimator_corpus


@dataclass(frozen=True)
class StructuredInteractionBeliefConfig:
    """Frozen transition and likelihood powers for the explicit belief."""

    none_stay_probability: float = 0.90
    contact_stay_probability: float = 0.90
    contact_release_probability: float = 0.08
    relative_stay_probability: float = 0.75
    response_stay_probability: float = 0.75
    contact_emission_power: float = 1.0
    factor_emission_power: float = 1.0

    def validate(self) -> None:
        probabilities = (
            self.none_stay_probability,
            self.contact_stay_probability,
            self.contact_release_probability,
            self.relative_stay_probability,
            self.response_stay_probability,
        )
        if any(not math.isfinite(value) or not 0.0 < value < 1.0
               for value in probabilities):
            raise ValueError("all transition probabilities must be in (0, 1)")
        if (self.contact_stay_probability
                + self.contact_release_probability > 1.0):
            raise ValueError("contact stay and release probabilities exceed one")
        for value in (
                self.contact_emission_power, self.factor_emission_power):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("emission powers must be finite and positive")


def _normalize(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    total = float(array.sum())
    if not math.isfinite(total) or total <= 0.0:
        return np.full(array.shape, 1.0 / array.size, dtype=float)
    return array / total


def _contact_transition(
    candidate_count: int,
    config: StructuredInteractionBeliefConfig,
) -> np.ndarray:
    if candidate_count < 2:
        raise ValueError("contact support requires none and at least one entity")
    result = np.zeros((candidate_count, candidate_count), dtype=float)
    result[0, 0] = config.none_stay_probability
    result[0, 1:] = (
        (1.0 - config.none_stay_probability) / (candidate_count - 1))
    for previous in range(1, candidate_count):
        result[previous, previous] = config.contact_stay_probability
        result[previous, 0] = config.contact_release_probability
        remaining = (
            1.0 - config.contact_stay_probability
            - config.contact_release_probability)
        alternatives = [
            current for current in range(1, candidate_count)
            if current != previous]
        if alternatives:
            result[previous, alternatives] = remaining / len(alternatives)
        else:
            result[previous, 0] += remaining
    if not np.allclose(result.sum(axis=1), 1.0, atol=1e-12):
        raise AssertionError("contact transition does not normalize")
    return result


def _binary_transition(stay_probability: float) -> np.ndarray:
    return np.asarray([
        [stay_probability, 1.0 - stay_probability],
        [1.0 - stay_probability, stay_probability],
    ], dtype=float)


def _latched_response_transition(
    no_transfer_stay_probability: float,
) -> np.ndarray:
    """Transition for an interval-latched physical response.

    A contact interval starts before significant counterpart displacement.
    Once its accumulated displacement crosses the program precision scale,
    the latent response cannot return to no-transfer until contact releases.
    Observation likelihoods may still change posterior confidence, but the
    state transition itself respects this causal contract.
    """

    return np.asarray([
        [no_transfer_stay_probability,
         1.0 - no_transfer_stay_probability],
        [0.0, 1.0],
    ], dtype=float)


def _validate_point_prediction(values: Mapping) -> tuple[int, int]:
    contact = np.asarray(values["contact"], dtype=float)
    phase = np.asarray(values["phase_by_candidate"], dtype=float)
    relative = np.asarray(values["relative_by_candidate"], dtype=float)
    response = np.asarray(values["response_by_candidate"], dtype=float)
    movable = np.asarray(values["candidate_movable"], dtype=bool)
    if contact.ndim != 2:
        raise ValueError("contact emissions must have shape TxC")
    sample_count, candidate_count = contact.shape
    expected = (sample_count, candidate_count, 2)
    if phase.shape != expected or relative.shape != expected:
        raise ValueError("phase/relative emissions must have shape TxCx2")
    if response.shape != expected:
        raise ValueError("response emissions must have shape TxCx2")
    if movable.shape != (candidate_count,) or bool(movable[0]):
        raise ValueError("candidate movability contract is invalid")
    if not all(np.isfinite(value).all() for value in (
            contact, phase, relative, response)):
        raise ValueError("point-state emissions must be finite")
    if not np.allclose(contact.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("contact emissions do not normalize")
    return sample_count, candidate_count


def structure_point_prediction(
    values: Mapping,
    config: StructuredInteractionBeliefConfig,
) -> dict:
    """Filter one case without reading any label or semantic identifier."""

    config.validate()
    sample_count, candidate_count = _validate_point_prediction(values)
    contact_emission = np.asarray(values["contact"], dtype=float)
    phase_emission = np.asarray(values["phase_by_candidate"], dtype=float)
    relative_emission = np.asarray(
        values["relative_by_candidate"], dtype=float)
    response_emission = np.asarray(
        values["response_by_candidate"], dtype=float)
    movable = np.asarray(values["candidate_movable"], dtype=bool)

    contact_transition = _contact_transition(candidate_count, config)
    relative_transition = _latched_response_transition(
        config.relative_stay_probability)
    response_transition = _latched_response_transition(
        config.response_stay_probability)
    relative_initial = np.asarray([1.0, 0.0], dtype=float)
    response_initial = np.asarray([1.0, 0.0], dtype=float)

    contact = np.zeros_like(contact_emission)
    phase = np.zeros((sample_count, 3), dtype=float)
    relative = np.zeros((sample_count, 3), dtype=float)
    response = np.zeros((sample_count, 4), dtype=float)
    phase_conditional = np.full(
        (sample_count, candidate_count, 2), 0.5, dtype=float)
    relative_conditional = np.full_like(relative_emission, 0.5)
    response_conditional = np.full_like(response_emission, 0.5)

    # A precision-critical interval starts outside contact.  This is a state
    # contract, not a task identity or a privileged label.
    contact_previous = np.zeros(candidate_count, dtype=float)
    contact_previous[0] = 1.0
    relative_previous = np.tile(relative_initial, (candidate_count, 1))
    response_previous = np.tile(response_initial, (candidate_count, 1))

    for index in range(sample_count):
        likelihood = np.clip(
            contact_emission[index], 1e-12, 1.0
        ) ** config.contact_emission_power
        joint = (
            contact_previous[:, None] * contact_transition
            * likelihood[None, :])
        joint = _normalize(joint)
        current = joint.sum(axis=0)
        contact[index] = current

        phase[index, 0] = current[0]
        for candidate in range(1, candidate_count):
            sustained_mass = float(joint[candidate, candidate])
            onset_mass = float(
                joint[:, candidate].sum() - sustained_mass)
            phase[index, 1] += onset_mass
            phase[index, 2] += sustained_mass
            denominator = float(current[candidate])
            if denominator > 1e-15:
                phase_conditional[index, candidate] = np.asarray([
                    onset_mass / denominator,
                    sustained_mass / denominator,
                ])

            relative_prior = (
                sustained_mass
                * (relative_previous[candidate] @ relative_transition)
                + onset_mass * relative_initial)
            if denominator > 1e-15:
                relative_prior /= denominator
            else:
                relative_prior = relative_initial
            relative_likelihood = np.clip(
                relative_emission[index, candidate], 1e-12, 1.0
            ) ** config.factor_emission_power
            relative_current = _normalize(
                relative_prior * relative_likelihood)
            relative_conditional[index, candidate] = relative_current
            relative_previous[candidate] = relative_current

            if movable[candidate]:
                response_prior = (
                    sustained_mass
                    * (response_previous[candidate] @ response_transition)
                    + onset_mass * response_initial)
                if denominator > 1e-15:
                    response_prior /= denominator
                else:
                    response_prior = response_initial
                response_likelihood = np.clip(
                    response_emission[index, candidate], 1e-12, 1.0
                ) ** config.factor_emission_power
                response_current = _normalize(
                    response_prior * response_likelihood)
                response_conditional[index, candidate] = response_current
                response_previous[candidate] = response_current

            relative[index, 1:] += (
                current[candidate]
                * relative_conditional[index, candidate])
            if movable[candidate]:
                response[index, 2:] += (
                    current[candidate]
                    * response_conditional[index, candidate])
            else:
                response[index, 1] += current[candidate]

        relative[index, 0] = current[0]
        response[index, 0] = current[0]
        contact_previous = current

    for name, probability in (
            ("contact", contact), ("phase", phase),
            ("relative", relative), ("response", response)):
        if not np.allclose(probability.sum(axis=1), 1.0, atol=1e-6):
            raise AssertionError(f"structured {name} does not normalize")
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


def _load_point_model(torch, model_path: Path):
    checkpoint = torch.load(
        Path(model_path).expanduser().resolve(), map_location="cpu",
        weights_only=False)
    if checkpoint.get("use_history") is not False:
        raise ValueError("structured belief requires a point-state checkpoint")
    if list(checkpoint.get("feature_names", ())) != contact_feature_names():
        raise ValueError("point-state checkpoint feature contract differs")
    model = _candidate_factor_model(
        torch, len(contact_feature_names()), int(checkpoint["hidden_size"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def run_structured_interaction_belief(
    corpus_root: Path,
    mode_root: Path,
    point_model_path: Path,
    output_dir: Path,
    *,
    config: StructuredInteractionBeliefConfig = (
        StructuredInteractionBeliefConfig()),
    partitions: Sequence[str] = ("validation", "test"),
) -> Path:
    """Apply a frozen structured belief and compare it with point state."""

    config.validate()
    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("PyTorch is required") from error
    corpus = Path(corpus_root).expanduser().resolve()
    modes = Path(mode_root).expanduser().resolve()
    model_path = Path(point_model_path).expanduser().resolve()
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

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, checkpoint = _load_point_model(torch, model_path)
    point_predictions = {}
    structured_predictions = {}
    for item in estimator_manifest["cases"]:
        if item["partition"] not in requested:
            continue
        case = build_interaction_factor_case(
            corpus, item, read_labels=False).history
        values = _predict_case(
            torch, model, case,
            feature_mean=np.asarray(checkpoint["feature_mean"], dtype=float),
            feature_std=np.asarray(checkpoint["feature_std"], dtype=float),
            use_history=False)
        point_predictions[case.case_id] = {"case": case, "values": values}
        structured_predictions[case.case_id] = {
            "case": case,
            "values": structure_point_prediction(values, config),
        }

    # Labels remain unopened until both point and structured predictions for
    # every requested case have been fully materialized.
    point_records = _materialize_records(
        point_predictions, modes, mode_items)
    structured_records = _materialize_records(
        structured_predictions, modes, mode_items)
    point_sample_path = output / "point_state_samples.json"
    structured_sample_path = output / "structured_belief_samples.json"
    _write_json(point_sample_path, point_records)
    _write_json(structured_sample_path, structured_records)
    report = {
        "schema": "precision_structured_interaction_belief_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "corpus_manifest": str(estimator_manifest_path),
        "corpus_manifest_sha256": _sha256(estimator_manifest_path),
        "interaction_mode_manifest": str(mode_manifest_path),
        "interaction_mode_manifest_sha256": _sha256(mode_manifest_path),
        "point_model": str(model_path),
        "point_model_sha256": _sha256(model_path),
        "evaluation_partitions": sorted(requested),
        "prediction_before_evaluation_label_read": True,
        "task_case_stage_predicate_or_entity_ids_as_features": False,
        "contact_phase_derived_from_transition_joint": True,
        "no_contact_factor_compatibility_enforced": True,
        "fixed_movable_response_compatibility_enforced": True,
        "counterpart_response_transition_latched_within_contact": True,
        "relative_motion_transition_latched_within_contact": True,
        "config": asdict(config),
        "point_state": {
            "sample_path": str(point_sample_path),
            "sample_sha256": _sha256(point_sample_path),
            "metrics": _score_records(point_records),
            "metrics_by_partition": _score_records_by_partition(
                point_records),
        },
        "structured_belief": {
            "sample_path": str(structured_sample_path),
            "sample_sha256": _sha256(structured_sample_path),
            "metrics": _score_records(structured_records),
            "metrics_by_partition": _score_records_by_partition(
                structured_records),
        },
        "claim_scope": (
            "synthetic_explicit_interaction_belief_diagnostic_not_R2_or_real_"
            "generalization_evidence"),
    }
    report_path = output / "structured_interaction_belief_report.json"
    _write_json(report_path, report)
    return report_path


def development_config_grid() -> tuple[StructuredInteractionBeliefConfig, ...]:
    """Return the declared finite development grid used before sealed testing."""

    # Low-persistence rows are essential controls: a structured prior should
    # not be allowed to erase a sharp point-state likelihood merely because a
    # case contains many candidate counterparts.
    contact_regimes = (
        (0.20, 0.20, 0.20),
        (0.40, 0.40, 0.20),
        (0.60, 0.60, 0.15),
        (0.80, 0.80, 0.15),
        (0.90, 0.90, 0.08),
    )
    contact_emission_powers = (1.0, 2.0, 4.0)
    factor_persistence = (0.55, 0.75, 0.90)
    return tuple(
        StructuredInteractionBeliefConfig(
            none_stay_probability=none_stay,
            contact_stay_probability=contact_stay,
            contact_release_probability=release,
            relative_stay_probability=relative_stay,
            response_stay_probability=response_stay,
            contact_emission_power=contact_emission_power,
            factor_emission_power=1.0,
        )
        for none_stay, contact_stay, release in contact_regimes
        for contact_emission_power in contact_emission_powers
        for relative_stay in factor_persistence
        for response_stay in factor_persistence)


def _development_objective(metrics: Mapping) -> float:
    """Predeclared validation objective that excludes separation dominance."""

    return float(np.mean([
        metrics["contact_identity_top1_contact_only"],
        metrics["phase_contact_only"]["macro_f1_supported_classes"],
        metrics["relative_contact_only"]["macro_f1_supported_classes"],
        metrics["response_contact_only"]["macro_f1_supported_classes"],
    ]))


def select_structured_interaction_belief_config(
    corpus_root: Path,
    mode_root: Path,
    point_model_path: Path,
    output_dir: Path,
    *,
    configs: Iterable[StructuredInteractionBeliefConfig] | None = None,
) -> Path:
    """Select a frozen config on validation only, never on a test partition."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("PyTorch is required") from error
    corpus = Path(corpus_root).expanduser().resolve()
    modes = Path(mode_root).expanduser().resolve()
    model_path = Path(point_model_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    errors = audit_estimator_corpus(corpus)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    candidates = tuple(configs or development_config_grid())
    if not candidates:
        raise ValueError("at least one development config is required")
    for config in candidates:
        config.validate()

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

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, checkpoint = _load_point_model(torch, model_path)
    point_predictions = {}
    for item in estimator_manifest["cases"]:
        if item["partition"] != "validation":
            continue
        case = build_interaction_factor_case(
            corpus, item, read_labels=False).history
        point_predictions[case.case_id] = {
            "case": case,
            "values": _predict_case(
                torch, model, case,
                feature_mean=np.asarray(
                    checkpoint["feature_mean"], dtype=float),
                feature_std=np.asarray(
                    checkpoint["feature_std"], dtype=float),
                use_history=False),
        }
    if not point_predictions:
        raise ValueError("development corpus has no validation cases")

    # Materialize every grid prediction before opening any validation label.
    structured_by_trial = []
    for config in candidates:
        structured_by_trial.append({
            case_id: {
                "case": item["case"],
                "values": structure_point_prediction(item["values"], config),
            }
            for case_id, item in point_predictions.items()
        })

    point_records = _materialize_records(
        point_predictions, modes, mode_items)
    trials = []
    trial_records = []
    for index, (config, prediction) in enumerate(zip(
            candidates, structured_by_trial)):
        records = _materialize_records(prediction, modes, mode_items)
        metrics = _score_records(records)
        trial_records.append(records)
        trials.append({
            "trial_index": index,
            "config": asdict(config),
            "objective": _development_objective(metrics),
            "metrics": metrics,
        })
    # Stable first-index tie breaking is part of the selection contract.
    selected_index = max(
        range(len(trials)), key=lambda index: trials[index]["objective"])
    selected_config = candidates[selected_index]
    selected_path = output / "selected_structured_belief_config.json"
    _write_json(selected_path, asdict(selected_config))
    selected_samples = output / "selected_validation_samples.json"
    _write_json(selected_samples, trial_records[selected_index])
    report = {
        "schema": "precision_structured_interaction_belief_selection_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_partition": "validation",
        "test_partition_read": False,
        "all_grid_predictions_before_validation_label_read": True,
        "objective": (
            "mean(contact_identity_contact_only_accuracy, phase_contact_only_"
            "macro_f1, relative_contact_only_macro_f1, response_contact_only_"
            "macro_f1)"),
        "tie_break": "first_trial_index",
        "grid_size": len(candidates),
        "corpus_manifest": str(estimator_manifest_path),
        "corpus_manifest_sha256": _sha256(estimator_manifest_path),
        "interaction_mode_manifest": str(mode_manifest_path),
        "interaction_mode_manifest_sha256": _sha256(mode_manifest_path),
        "point_model": str(model_path),
        "point_model_sha256": _sha256(model_path),
        "point_state_validation_metrics": _score_records(point_records),
        "trials": trials,
        "selected_trial_index": selected_index,
        "selected_config": asdict(selected_config),
        "selected_config_path": str(selected_path),
        "selected_config_sha256": _sha256(selected_path),
        "selected_validation_samples": str(selected_samples),
        "selected_validation_samples_sha256": _sha256(selected_samples),
        "claim_scope": (
            "development_validation_selection_only_no_test_or_real_evidence"),
    }
    report_path = output / "structured_belief_selection_report.json"
    _write_json(report_path, report)
    return report_path
