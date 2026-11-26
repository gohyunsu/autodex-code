"""Explicit task-ID-free active-constraint/contact belief diagnostic.

The estimator keeps two interpretable latent structures rather than hiding
them in an unconstrained recurrent state:

* a categorical contact counterpart filtered through a learned transition
  model and known-geometry emission likelihoods; and
* a probabilistic stage/predicate activation graph driven by calibrated
  Gaussian margin beliefs.

Only training labels fit the contact dynamics and emission temperature.
Held-out predictions are materialized before their privileged labels are
opened.  This is an R2 diagnostic, not yet the final learned RSS model.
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
from .estimator_corpus import audit_estimator_corpus
from .entity_motion_belief import (
    fit_contact_entity_motion,
    predict_entity_motion_sequence,
)
from .point_state_baseline import (
    _json,
    _normal_probability_negative,
    _scene,
    predict_pose_gaussian_sequence,
)
from .program import validate_program


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize(values: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite vector")
    total = float(result.sum())
    if total <= 0:
        raise ValueError(f"{name} must have positive mass")
    return result / total


def _topological_stages(program: Mapping) -> list[Mapping]:
    remaining = {stage["stage_id"]: stage for stage in program["stages"]}
    ordered: list[Mapping] = []
    emitted: set[str] = set()
    while remaining:
        ready = sorted(
            stage_id for stage_id, stage in remaining.items()
            if set(stage.get("predecessors", ())) <= emitted)
        if not ready:
            raise ValueError("stage graph is not a DAG")
        for stage_id in ready:
            ordered.append(remaining.pop(stage_id))
            emitted.add(stage_id)
    return ordered


class ProbabilisticActivationGraph:
    """Forward belief over stage completion and predicate activation."""

    def __init__(self, program: Mapping):
        validate_program(program)
        self.program = program
        self.stages = _topological_stages(program)
        self.stage_completion = {
            stage["stage_id"]: 0.0 for stage in self.stages}
        self.satisfied_once = {
            predicate["predicate_id"]: 0.0
            for stage in self.stages for predicate in stage["predicates"]}

    def step(
        self,
        predicate_beliefs: Sequence[Mapping],
        *,
        satisfaction_probabilities: Mapping[str, float] | None = None,
    ) -> tuple[dict, dict]:
        beliefs = {
            item["predicate_id"]: item for item in predicate_beliefs}
        if set(beliefs) != set(self.satisfied_once):
            raise ValueError("predicate belief support differs from program")
        overrides = dict(satisfaction_probabilities or {})
        if not set(overrides) <= set(self.satisfied_once):
            raise ValueError(
                "satisfaction override support differs from program")
        for predicate_id, value in overrides.items():
            probability = float(value)
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(
                    f"satisfaction probability for {predicate_id} must be "
                    "in [0, 1]")
        satisfied_now = {
            predicate_id: (
                float(overrides[predicate_id])
                if predicate_id in overrides else
                1.0 - _normal_probability_negative(
                    float(item["normalized_margin_mean"]),
                    float(item["normalized_margin_std"])))
            for predicate_id, item in beliefs.items()
        }
        active: dict[str, float] = {}
        stage_active: dict[str, float] = {}
        updated_satisfied = dict(self.satisfied_once)

        # The topological pass permits a successor to receive probability mass
        # at the same sample in which its predecessor completes, matching the
        # declarative simulator semantics without a named-task state machine.
        for stage in self.stages:
            stage_id = stage["stage_id"]
            availability = math.prod(
                self.stage_completion[item]
                for item in stage.get("predecessors", ()))
            probability_stage_active = max(
                0.0, min(1.0, availability *
                         (1.0 - self.stage_completion[stage_id])))
            stage_active[stage_id] = probability_stage_active

            for predicate in stage["predicates"]:
                predicate_id = predicate["predicate_id"]
                activation = predicate.get("activation") or {
                    "mode": "stage_active"}
                mode = activation.get("mode", "stage_active")
                if mode == "belief_event":
                    probability_active = 0.0
                elif mode == "after_predicate":
                    probability_active = probability_stage_active * math.prod(
                        updated_satisfied[item]
                        for item in activation.get("depends_on", ()))
                else:
                    probability_active = probability_stage_active
                probability_active = max(0.0, min(1.0, probability_active))
                active[predicate_id] = probability_active
                satisfaction_event = (
                    probability_active * satisfied_now[predicate_id])
                previous = self.satisfied_once[predicate_id]
                updated_satisfied[predicate_id] = (
                    1.0 - (1.0 - previous) *
                    (1.0 - satisfaction_event))

            terminal = stage.get("terminal_success", ())
            if terminal:
                if probability_stage_active > 0:
                    terminal_event = probability_stage_active
                    for predicate_id in terminal:
                        conditional_activation = min(
                            1.0,
                            active[predicate_id] / probability_stage_active)
                        terminal_event *= (
                            conditional_activation *
                            satisfied_now[predicate_id])
                else:
                    terminal_event = 0.0
                previous = self.stage_completion[stage_id]
                self.stage_completion[stage_id] = max(
                    0.0, min(1.0,
                             1.0 - (1.0 - previous) *
                             (1.0 - terminal_event)))

        self.satisfied_once = updated_satisfied
        return active, stage_active


def contact_semantic_satisfaction(
    program: Mapping,
    contact_identity_probabilities: Mapping[str, float],
) -> dict[str, float]:
    """Map contact identity evidence to declared contact predicates.

    Candidate names come from the program entities and posterior support; no
    task, stage or predicate identifier is interpreted.  The current corpus
    groups static obstacles under the ``boundary`` entity, but the mapping is
    variable-size and also supports arbitrary entity names when the contact
    posterior exposes those names.
    """

    validate_program(program)
    probabilities = {
        str(identity): float(value)
        for identity, value in contact_identity_probabilities.items()}
    if (not probabilities or any(
            not identity or not math.isfinite(value) or not 0 <= value <= 1
            for identity, value in probabilities.items()) or
            not math.isclose(sum(probabilities.values()), 1.0,
                             rel_tol=1e-6, abs_tol=1e-6)):
        raise ValueError(
            "contact identity probabilities must be normalized in [0, 1]")
    manipulated = {
        entity["entity_id"] for entity in program["entities"]
        if entity["role"] == "manipulated"}
    result = {}
    for stage in program["stages"]:
        for predicate in stage["predicates"]:
            predicate_type = predicate["type"]
            if predicate_type not in {"required_contact", "forbidden_contact"}:
                continue
            candidates = [
                entity_id for entity_id in predicate["entities"]
                if entity_id not in manipulated and
                entity_id in probabilities and entity_id != "none"]
            if len(candidates) != 1:
                raise ValueError(
                    f"contact predicate {predicate['predicate_id']} must bind "
                    "exactly one posterior contact candidate")
            probability_contact = probabilities[candidates[0]]
            result[predicate["predicate_id"]] = (
                probability_contact
                if predicate_type == "required_contact"
                else 1.0 - probability_contact)
    return result


def _contact_counterpart(
    program: Mapping,
    predicate: Mapping,
    contact_identities: Sequence[str],
) -> str:
    """Return the non-manipulated predicate entity represented by contact."""

    manipulated = {
        entity["entity_id"] for entity in program["entities"]
        if entity["role"] == "manipulated"}
    support = set(contact_identities) - {"none"}
    candidates = [
        entity_id for entity_id in predicate["entities"]
        if entity_id not in manipulated and entity_id in support]
    if len(candidates) != 1:
        raise ValueError(
            f"predicate {predicate['predicate_id']} must bind exactly one "
            "posterior contact candidate")
    return candidates[0]


def fit_disturbance_contact_dynamics(
    training_sequences: Sequence[tuple[Mapping, Sequence[Mapping]]],
    *,
    dirichlet_alpha: float = 1.0,
) -> dict:
    """Fit a task-ID-free contact-to-disturbance transition model.

    The two-state latent records whether an active disturbance-budget
    predicate is currently satisfied or violated.  Its transition is shared
    across programs and conditioned only on whether contact is with the entity
    bound by that predicate.  Program, case, stage and predicate identifiers
    are never model features.
    """

    if not training_sequences:
        raise ValueError("training_sequences cannot be empty")
    if not math.isfinite(dirichlet_alpha) or dirichlet_alpha <= 0:
        raise ValueError("dirichlet_alpha must be finite and positive")
    counts = np.full((2, 2, 2), dirichlet_alpha, dtype=np.float64)
    observed = 0
    for program, labels in training_sequences:
        validate_program(program)
        predicates = [
            predicate for stage in program["stages"]
            for predicate in stage["predicates"]
            if predicate["type"] == "disturbance_budget"]
        for predicate in predicates:
            predicate_id = predicate["predicate_id"]
            counterpart = _contact_counterpart(
                program, predicate, CONTACT_IDENTITIES)
            previous = 0
            for waypoint in labels:
                margin = waypoint["margins"][predicate_id]
                if not bool(margin["active"]):
                    continue
                current = int(float(margin["normalized_margin"]) < 0.0)
                in_contact = int(
                    waypoint["native_contact"]["identity"] == counterpart)
                counts[in_contact, previous, current] += 1.0
                previous = current
                observed += 1
    if observed == 0:
        raise ValueError(
            "training split has no active disturbance-budget observations")
    probabilities = counts / counts.sum(axis=2, keepdims=True)
    return {
        "schema": "precision_disturbance_contact_dynamics_v1",
        "states": ["satisfied", "violated"],
        "conditions": ["no_bound_entity_contact", "bound_entity_contact"],
        "transition_probabilities": probabilities.tolist(),
        "smoothed_transition_counts": counts.tolist(),
        "dirichlet_alpha": dirichlet_alpha,
        "training_active_observations": observed,
        "task_case_stage_or_predicate_ids_as_features": False,
    }


def propagate_disturbance_probability(
    previous_violation_probability: float,
    bound_entity_contact_probability: float,
    parameters: Mapping,
) -> float:
    """Propagate one disturbance state under uncertain contact identity."""

    previous = float(previous_violation_probability)
    contact = float(bound_entity_contact_probability)
    if (not math.isfinite(previous) or not 0 <= previous <= 1 or
            not math.isfinite(contact) or not 0 <= contact <= 1):
        raise ValueError("disturbance and contact probabilities must be in [0, 1]")
    transitions = np.asarray(
        parameters["transition_probabilities"], dtype=np.float64)
    if (transitions.shape != (2, 2, 2) or
            not np.isfinite(transitions).all() or
            np.any(transitions < 0) or
            not np.allclose(transitions.sum(axis=2), 1.0)):
        raise ValueError("disturbance transitions must be 2x2 row stochastic")
    prior = np.asarray([1.0 - previous, previous], dtype=np.float64)
    no_contact = float(prior @ transitions[0, :, 1])
    with_contact = float(prior @ transitions[1, :, 1])
    return (1.0 - contact) * no_contact + contact * with_contact


def apply_logit_calibration(probability: float, parameters: Mapping) -> float:
    """Apply one frozen scalar logit calibration map."""

    value = float(probability)
    scale = float(parameters["logit_scale"])
    bias = float(parameters["logit_bias"])
    if (not math.isfinite(value) or not 0 <= value <= 1 or
            not math.isfinite(scale) or scale <= 0 or
            not math.isfinite(bias)):
        raise ValueError("calibration values must be finite and valid")
    clipped = min(max(value, 1e-9), 1.0 - 1e-9)
    logit = math.log(clipped / (1.0 - clipped))
    transformed = scale * logit + bias
    if transformed >= 0:
        return 1.0 / (1.0 + math.exp(-transformed))
    exponential = math.exp(transformed)
    return exponential / (1.0 + exponential)


def apply_disturbance_calibration(
    probability: float,
    parameters: Mapping,
    *,
    entity_motion_belief: Mapping | None = None,
) -> float:
    """Apply a frozen global or observability-conditioned calibration map.

    The conditional map uses only two deployment-visible quantities from the
    explicit entity belief: whether a pose measurement was available and the
    posterior probability of contact with the bound entity.  It never reads a
    task, case, stage, predicate, or evaluation label.
    """

    schema = parameters.get("schema")
    calibrated = apply_logit_calibration(probability, parameters)
    if schema == "precision_shared_logit_calibration_v1":
        return calibrated
    if schema != "precision_observability_logit_calibration_v1":
        raise ValueError("unsupported disturbance calibration schema")
    if entity_motion_belief is None:
        raise ValueError(
            "observability calibration requires an entity-motion belief")
    measurement_used = entity_motion_belief.get("measurement_used")
    contact = float(entity_motion_belief.get(
        "bound_entity_contact_probability"))
    if type(measurement_used) is not bool or not math.isfinite(contact) or not (
            0.0 <= contact <= 1.0):
        raise ValueError("invalid observability calibration context")
    gate = (1.0 - float(measurement_used)) * contact
    base = min(max(calibrated, 1e-9), 1.0 - 1e-9)
    logit = math.log(base / (1.0 - base))
    transformed = logit + float(parameters["occluded_contact_logit_bias"]) * gate
    if transformed >= 0:
        return 1.0 / (1.0 + math.exp(-transformed))
    exponential = math.exp(transformed)
    return exponential / (1.0 + exponential)


def _binary_ece(
    probabilities: Sequence[float],
    labels: Sequence[int],
    *,
    bins: int = 10,
) -> float:
    result = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        members = [
            item for item, value in enumerate(probabilities)
            if lower <= value < upper or
            (index == bins - 1 and value == 1.0)]
        if members:
            confidence = sum(
                probabilities[item] for item in members) / len(members)
            frequency = sum(labels[item] for item in members) / len(members)
            result += len(members) / len(probabilities) * abs(
                confidence - frequency)
    return result


def fit_logit_calibration(
    probabilities: Sequence[float],
    labels: Sequence[int],
) -> dict:
    """Select one shared calibration map by validation NLL only."""

    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("calibration probabilities and labels must align")
    values = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray(labels, dtype=np.float64)
    if (not np.isfinite(values).all() or np.any(values < 0) or
            np.any(values > 1) or not set(truth.tolist()) <= {0.0, 1.0} or
            len(set(truth.tolist())) != 2):
        raise ValueError(
            "calibration requires finite probabilities and both labels")
    clipped = np.clip(values, 1e-9, 1.0 - 1e-9)
    logits = np.log(clipped / (1.0 - clipped))
    best = None
    # The shared two-parameter map is deliberately lower-capacity than an
    # entity-, case-, stage- or predicate-specific calibrator.
    for scale in np.linspace(0.1, 4.0, 79):
        for bias in np.linspace(-3.0, 3.0, 121):
            transformed = scale * logits + bias
            predicted = np.where(
                transformed >= 0,
                1.0 / (1.0 + np.exp(-transformed)),
                np.exp(transformed) / (1.0 + np.exp(transformed)))
            nll = float(np.mean(
                -truth * np.log(np.clip(predicted, 1e-12, 1.0))
                -(1.0 - truth) * np.log(
                    np.clip(1.0 - predicted, 1e-12, 1.0))))
            candidate = (nll, abs(scale - 1.0), abs(bias), scale, bias)
            if best is None or candidate < best:
                best = candidate
    _, _, _, scale, bias = best
    parameters = {
        "schema": "precision_shared_logit_calibration_v1",
        "logit_scale": float(scale),
        "logit_bias": float(bias),
        "selected_on_partition": "validation",
        "selection_objective": "binary_nll",
        "sample_count": len(labels),
        "positive_count": int(np.sum(truth)),
        "task_case_stage_or_predicate_ids_as_features": False,
    }
    calibrated = [
        apply_logit_calibration(value, parameters) for value in probabilities]
    parameters["validation_before"] = {
        "brier": float(np.mean((values - truth) ** 2)),
        "ece": _binary_ece(probabilities, labels),
    }
    parameters["validation_after"] = {
        "brier": float(np.mean(
            (np.asarray(calibrated) - truth) ** 2)),
        "ece": _binary_ece(calibrated, labels),
    }
    return parameters


def fit_observability_logit_calibration(
    probabilities: Sequence[float],
    labels: Sequence[int],
    measurement_used: Sequence[bool],
    bound_entity_contact_probabilities: Sequence[float],
) -> dict:
    """Fit a validation-only global map plus one observable interaction bias.

    This is deliberately a three-parameter diagnostic.  It first freezes the
    existing shared scale/bias map and then selects a single additional bias
    multiplied by ``(not visible) * P(bound contact)``.  It is therefore much
    lower capacity than entity-, predicate-, task- or case-specific
    calibration while testing the concrete failure mode exposed by epsilon.
    """

    if not (len(probabilities) == len(labels) == len(measurement_used) ==
            len(bound_entity_contact_probabilities)):
        raise ValueError("observability calibration inputs must align")
    global_parameters = fit_logit_calibration(probabilities, labels)
    truth = np.asarray(labels, dtype=np.float64)
    contact = np.asarray(
        bound_entity_contact_probabilities, dtype=np.float64)
    visible = np.asarray(measurement_used)
    if (visible.dtype != np.bool_ or not np.isfinite(contact).all() or
            np.any(contact < 0) or np.any(contact > 1)):
        raise ValueError("invalid observability calibration context")
    gate = (~visible).astype(np.float64) * contact
    if not np.any(gate > 0):
        raise ValueError(
            "observability calibration requires occluded contact support")
    global_values = np.asarray([
        apply_logit_calibration(value, global_parameters)
        for value in probabilities], dtype=np.float64)
    base_logits = np.log(
        np.clip(global_values, 1e-9, 1.0 - 1e-9) /
        np.clip(1.0 - global_values, 1e-9, 1.0))
    best = None
    for bias in np.linspace(-6.0, 6.0, 241):
        transformed = base_logits + bias * gate
        predicted = np.where(
            transformed >= 0,
            1.0 / (1.0 + np.exp(-transformed)),
            np.exp(transformed) / (1.0 + np.exp(transformed)))
        nll = float(np.mean(
            -truth * np.log(np.clip(predicted, 1e-12, 1.0))
            -(1.0 - truth) * np.log(
                np.clip(1.0 - predicted, 1e-12, 1.0))))
        candidate = (nll, abs(float(bias)), float(bias))
        if best is None or candidate < best:
            best = candidate
    _, _, selected_bias = best
    parameters = {
        **global_parameters,
        "schema": "precision_observability_logit_calibration_v1",
        "occluded_contact_logit_bias": selected_bias,
        "observability_gate": (
            "(1 - measurement_used) * bound_entity_contact_probability"),
        "conditional_parameter_count": 1,
        "task_case_stage_or_predicate_ids_as_features": False,
    }
    calibrated = [
        apply_disturbance_calibration(
            value, parameters,
            entity_motion_belief={
                "measurement_used": bool(visible[index]),
                "bound_entity_contact_probability": float(contact[index]),
            })
        for index, value in enumerate(probabilities)]
    parameters["validation_after"] = {
        "brier": float(np.mean(
            (np.asarray(calibrated) - truth) ** 2)),
        "ece": _binary_ece(calibrated, labels),
    }
    parameters["validation_observable_support"] = {
        "occluded_contact_weight_sum": float(np.sum(gate)),
        "occluded_contact_sample_count": int(np.sum(gate > 0)),
    }
    return parameters


def filter_contact_sequence(
    emissions: Sequence[Mapping[str, float]],
    parameters: Mapping,
) -> list[dict[str, float]]:
    """Run a causal categorical Bayes filter over contact counterparts."""

    identities = tuple(parameters.get("contact_identities", ()))
    if identities != CONTACT_IDENTITIES:
        raise ValueError("contact parameter identity order differs")
    initial = _normalize(
        np.asarray(parameters["initial_probabilities"], dtype=float),
        "initial probabilities")
    transition = np.asarray(parameters["transition_probabilities"], dtype=float)
    if (transition.shape != (len(identities), len(identities)) or
            not np.isfinite(transition).all() or
            np.any(transition < 0) or
            not np.allclose(transition.sum(axis=1), 1.0)):
        raise ValueError("transition probabilities are not row stochastic")
    power = float(parameters["emission_power"])
    if not math.isfinite(power) or power <= 0:
        raise ValueError("emission_power must be finite and positive")

    belief = initial
    filtered = []
    for emission in emissions:
        if set(emission) != set(identities):
            raise ValueError("emission support differs from contact identities")
        predicted = belief @ transition
        likelihood = np.asarray([
            max(float(emission[identity]), 1e-12) ** power
            for identity in identities], dtype=np.float64)
        belief = _normalize(predicted * likelihood, "contact posterior")
        filtered.append({
            identity: float(belief[index])
            for index, identity in enumerate(identities)})
    return filtered


def _balanced_nll(
    probabilities: Sequence[Mapping[str, float]],
    labels: Sequence[str],
) -> float:
    per_class = {identity: [] for identity in CONTACT_IDENTITIES}
    for probability, label in zip(probabilities, labels):
        if label not in per_class:
            raise ValueError(f"unknown contact label: {label}")
        per_class[label].append(
            -math.log(max(float(probability[label]), 1e-12)))
    if any(not values for values in per_class.values()):
        raise ValueError("balanced contact NLL requires every class")
    return sum(
        sum(values) / len(values) for values in per_class.values()
    ) / len(per_class)


def fit_contact_dynamics(
    training_sequences: Sequence[tuple[
        Sequence[Mapping[str, float]], Sequence[str]]],
    *,
    dirichlet_alpha: float = 1.0,
    emission_powers: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    transition_tying: str = "identity_specific",
) -> tuple[dict, list[dict]]:
    """Fit categorical dynamics and select emission temperature on train."""

    if not training_sequences:
        raise ValueError("training_sequences cannot be empty")
    if not math.isfinite(dirichlet_alpha) or dirichlet_alpha <= 0:
        raise ValueError("dirichlet_alpha must be finite and positive")
    if transition_tying not in {"identity_specific", "shared_contact"}:
        raise ValueError(
            "transition_tying must be identity_specific or shared_contact")
    candidates = [float(value) for value in emission_powers]
    if (not candidates or any(
            not math.isfinite(value) or value <= 0 for value in candidates)):
        raise ValueError("emission powers must be finite and positive")
    identity_index = {
        identity: index for index, identity in enumerate(CONTACT_IDENTITIES)}
    initial_counts = np.full(len(CONTACT_IDENTITIES), dirichlet_alpha)
    transition_counts = np.full(
        (len(CONTACT_IDENTITIES), len(CONTACT_IDENTITIES)),
        dirichlet_alpha)
    label_counts: Counter[str] = Counter()
    for emissions, labels in training_sequences:
        if len(emissions) != len(labels) or not labels:
            raise ValueError("training contact sequence length mismatch")
        indices = []
        for label in labels:
            if label not in identity_index:
                raise ValueError(f"unknown contact label: {label}")
            label_counts[label] += 1
            indices.append(identity_index[label])
        initial_counts[indices[0]] += 1.0
        for left, right in zip(indices, indices[1:]):
            transition_counts[left, right] += 1.0
    if any(label_counts[identity] == 0 for identity in CONTACT_IDENTITIES):
        raise ValueError("training split lacks a contact identity")
    if transition_tying == "identity_specific":
        initial_probabilities = initial_counts / initial_counts.sum()
        transition_probabilities = (
            transition_counts /
            transition_counts.sum(axis=1, keepdims=True))
    else:
        # Preserve only the physical none/contact distinction. All contact
        # rows are tied so role-specific dwell statistics cannot be memorized.
        initial_none = initial_counts[0]
        initial_contact = initial_counts[1:].sum()
        initial_probabilities = np.asarray([
            initial_none,
            *(initial_contact / 3.0 for _ in range(3)),
        ], dtype=np.float64)
        initial_probabilities /= initial_probabilities.sum()

        none_stay = transition_counts[0, 0]
        none_to_contact = transition_counts[0, 1:].sum()
        none_total = none_stay + none_to_contact
        none_row = np.asarray([
            none_stay / none_total,
            *(none_to_contact / none_total / 3.0 for _ in range(3)),
        ], dtype=np.float64)

        contact_stay = sum(
            transition_counts[index, index] for index in range(1, 4))
        contact_to_none = transition_counts[1:, 0].sum()
        contact_to_other = sum(
            transition_counts[source, target]
            for source in range(1, 4) for target in range(1, 4)
            if source != target)
        contact_total = contact_stay + contact_to_none + contact_to_other
        probability_stay = contact_stay / contact_total
        probability_none = contact_to_none / contact_total
        probability_other = contact_to_other / contact_total / 2.0
        transition_probabilities = np.empty((4, 4), dtype=np.float64)
        transition_probabilities[0] = none_row
        for source in range(1, 4):
            transition_probabilities[source] = [
                probability_none,
                *(probability_stay if target == source
                  else probability_other for target in range(1, 4)),
            ]

    parameters = {
        "schema": "precision_structured_contact_filter_v1",
        "contact_identities": list(CONTACT_IDENTITIES),
        "initial_probabilities": initial_probabilities.tolist(),
        "transition_probabilities": transition_probabilities.tolist(),
        "dirichlet_alpha": dirichlet_alpha,
        "transition_tying": transition_tying,
    }
    selection = []
    for power in candidates:
        candidate = dict(parameters, emission_power=power)
        probabilities = []
        labels = []
        for emissions, sequence_labels in training_sequences:
            probabilities.extend(filter_contact_sequence(emissions, candidate))
            labels.extend(sequence_labels)
        score = _balanced_nll(probabilities, labels)
        selection.append({
            "emission_power": power,
            "training_balanced_contact_nll": score,
        })
    selected = min(
        selection,
        key=lambda item: (
            item["training_balanced_contact_nll"],
            item["emission_power"]))
    parameters["emission_power"] = selected["emission_power"]
    parameters["training_contact_counts"] = dict(sorted(label_counts.items()))
    return parameters, selection


def predict_structured_sequence(
    observation: Mapping,
    program: Mapping,
    scene,
    contact_parameters: Mapping,
    *,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    """Predict margins, activation and contact as an explicit belief."""

    pose_predictions = predict_pose_gaussian_sequence(
        observation, program, scene,
        process_noise_std_m=process_noise_std_m,
        normalized_std_floor=normalized_std_floor)
    contact_emissions = predict_geometry_contact_sequence(
        observation, program, scene,
        process_noise_std_m=process_noise_std_m)
    contact_beliefs = filter_contact_sequence(
        contact_emissions, contact_parameters)
    if not (len(pose_predictions) == len(contact_beliefs) ==
            len(observation["samples"])):
        raise AssertionError("structured prediction stream length mismatch")
    graph = ProbabilisticActivationGraph(program)
    predictions = []
    for pose, contact in zip(pose_predictions, contact_beliefs):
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
            "stage_active_probabilities": stage_active,
            "predicate_beliefs": predicate_beliefs,
            "contact_identity_probabilities": contact,
        })
    return predictions


def compose_contact_coupled_predictions(
    observation: Mapping,
    program: Mapping,
    scene,
    pose_predictions: Sequence[Mapping],
    contact_beliefs: Sequence[Mapping[str, float]],
    *,
    disturbance_parameters: Mapping | None = None,
    disturbance_calibration: Mapping | None = None,
    entity_motion_parameters: Mapping | None = None,
    interaction_mode_beliefs: Sequence[
        Mapping[str, Sequence[float]]] | None = None,
) -> list[dict]:
    """Compose explicit predicate posteriors from frozen contact beliefs.

    This is the common boundary between the contact observation model and the
    interpretable graph/entity state.  Analytical, learned-factor and future
    sensor likelihoods can therefore be compared without changing the margin,
    activation or entity-motion semantics downstream.
    """

    if not (len(pose_predictions) == len(contact_beliefs) ==
            len(observation["samples"])):
        raise AssertionError("joint prediction stream length mismatch")
    if contact_beliefs:
        contact_identities = tuple(contact_beliefs[0])
        if any(tuple(item) != contact_identities for item in contact_beliefs):
            raise ValueError("contact posterior support must remain fixed")
    else:
        contact_identities = ()
    predicate_types = {
        predicate["predicate_id"]: predicate["type"]
        for stage in program["stages"]
        for predicate in stage["predicates"]}
    predicates = {
        predicate["predicate_id"]: predicate
        for stage in program["stages"]
        for predicate in stage["predicates"]}
    disturbance_counterparts = {
        predicate_id: _contact_counterpart(
            program, predicate, contact_identities)
        for predicate_id, predicate in predicates.items()
        if predicate["type"] == "disturbance_budget"}
    if (disturbance_counterparts and disturbance_parameters is None and
            entity_motion_parameters is None):
        disturbance_counterparts = {}
    disturbance_violation = {
        predicate_id: 0.0 for predicate_id in disturbance_counterparts}
    entity_motion = (
        predict_entity_motion_sequence(
            observation, program, scene, contact_beliefs,
            entity_motion_parameters,
            interaction_mode_beliefs=interaction_mode_beliefs)
        if entity_motion_parameters is not None else
        [{} for _ in observation["samples"]])
    graph = ProbabilisticActivationGraph(program)
    predictions = []
    for pose, contact, entity in zip(
            pose_predictions, contact_beliefs, entity_motion):
        contact_satisfaction = contact_semantic_satisfaction(program, contact)
        for predicate_id, counterpart in disturbance_counterparts.items():
            raw_probability = (
                float(entity[predicate_id]["probability_violation"])
                if predicate_id in entity else
                propagate_disturbance_probability(
                    disturbance_violation[predicate_id],
                    float(contact[counterpart]),
                    disturbance_parameters))
            disturbance_violation[predicate_id] = raw_probability
            probability = (
                apply_disturbance_calibration(
                    raw_probability, disturbance_calibration,
                    entity_motion_belief=entity.get(predicate_id))
                if disturbance_calibration is not None else raw_probability)
            contact_satisfaction[predicate_id] = 1.0 - probability
        active, stage_active = graph.step(
            pose["predicate_beliefs"],
            satisfaction_probabilities=contact_satisfaction)
        predicate_beliefs = []
        for item in pose["predicate_beliefs"]:
            predicate_id = item["predicate_id"]
            probability_active = active[predicate_id]
            if predicate_id in disturbance_violation:
                raw_probability_negative = disturbance_violation[predicate_id]
                probability_negative = (
                    apply_disturbance_calibration(
                        raw_probability_negative, disturbance_calibration,
                        entity_motion_belief=entity.get(predicate_id))
                    if disturbance_calibration is not None else
                    raw_probability_negative)
                probability_source = (
                    "continuous_entity_motion_belief"
                    if predicate_id in entity else
                    "validation_calibrated_contact_conditioned_disturbance_hmm"
                    if disturbance_calibration is not None else
                    "contact_conditioned_disturbance_hmm")
            elif predicate_id in contact_satisfaction:
                probability_negative = 1.0 - contact_satisfaction[predicate_id]
                probability_source = "contact_identity_posterior"
            else:
                probability_negative = _normal_probability_negative(
                    float(item["normalized_margin_mean"]),
                    float(item["normalized_margin_std"]))
                probability_source = "pose_margin_posterior"
            margin_mean = (
                float(entity[predicate_id]["normalized_margin_mean"])
                if predicate_id in entity else
                float(item["normalized_margin_mean"]))
            margin_std = (
                float(entity[predicate_id]["normalized_margin_std"])
                if predicate_id in entity else
                float(item["normalized_margin_std"]))
            predicate_beliefs.append({
                "predicate_id": predicate_id,
                "probability_active": probability_active,
                "probability_violation": (
                    probability_active * probability_negative),
                "normalized_margin_mean": margin_mean,
                "normalized_margin_std": margin_std,
                "probability_satisfied_from": probability_source,
                **({
                    "raw_disturbance_violation_probability":
                        raw_probability_negative,
                } if predicate_id in disturbance_violation else {}),
                **({
                    "entity_motion_belief": entity[predicate_id],
                } if predicate_id in entity else {}),
            })
        predictions.append({
            "sample_index": pose["sample_index"],
            "stage_id": "+".join(sorted(
                stage_id for stage_id, probability in stage_active.items()
                if probability >= 0.5)) or "none_active",
            "stage_active_probabilities": stage_active,
            "predicate_beliefs": predicate_beliefs,
            "contact_identity_probabilities": contact,
        })
    return predictions


def predict_contact_coupled_sequence(
    observation: Mapping,
    program: Mapping,
    scene,
    contact_parameters: Mapping,
    *,
    disturbance_parameters: Mapping | None = None,
    disturbance_calibration: Mapping | None = None,
    entity_motion_parameters: Mapping | None = None,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    """Predict a graph belief whose contact state drives graph semantics."""

    pose_predictions = predict_pose_gaussian_sequence(
        observation, program, scene,
        process_noise_std_m=process_noise_std_m,
        normalized_std_floor=normalized_std_floor)
    contact_emissions = predict_geometry_contact_sequence(
        observation, program, scene,
        process_noise_std_m=process_noise_std_m)
    contact_beliefs = filter_contact_sequence(
        contact_emissions, contact_parameters)
    return compose_contact_coupled_predictions(
        observation, program, scene, pose_predictions, contact_beliefs,
        disturbance_parameters=disturbance_parameters,
        disturbance_calibration=disturbance_calibration,
        entity_motion_parameters=entity_motion_parameters)


def score_entity_motion_support(samples: Sequence[Mapping]) -> dict:
    """Score disturbance belief by visibility/contact evaluation subsets.

    The subset assignment uses privileged labels only after predictions have
    been frozen. It is evaluation metadata and never enters the estimator.
    """

    records = []
    for sample in samples:
        truth = {
            item["predicate_id"]: item
            for item in sample["truth"]["predicates"]}
        contact_identity = sample["truth"].get("contact_identity")
        if contact_identity is None:
            contact_identity = sample["truth"].get(
                "evaluation_contact_identity")
        for belief in sample["prediction"]["predicate_beliefs"]:
            entity = belief.get("entity_motion_belief")
            observability = belief.get("observability_context")
            if entity is None and observability is None:
                continue
            context = entity if entity is not None else observability
            predicate_truth = truth[belief["predicate_id"]]
            if not predicate_truth["active"]:
                continue
            probability = float(belief["probability_violation"])
            margin_mean = float(belief["normalized_margin_mean"])
            margin_std = max(
                float(belief["normalized_margin_std"]), 1e-6)
            margin_truth = float(predicate_truth["normalized_margin"])
            records.append({
                "probability": probability,
                "violated": int(predicate_truth["violated"]),
                "margin_mean": margin_mean,
                "margin_std": margin_std,
                "margin_truth": margin_truth,
                "visible": bool(context["measurement_used"]),
                "bound_contact": (
                    contact_identity == context["entity_id"]),
            })

    def score(subset: Sequence[Mapping]) -> dict:
        count = len(subset)
        if count == 0:
            return {"count": 0}
        probabilities = np.asarray(
            [item["probability"] for item in subset], dtype=np.float64)
        labels = np.asarray(
            [item["violated"] for item in subset], dtype=np.float64)
        means = np.asarray(
            [item["margin_mean"] for item in subset], dtype=np.float64)
        stds = np.asarray(
            [item["margin_std"] for item in subset], dtype=np.float64)
        truth = np.asarray(
            [item["margin_truth"] for item in subset], dtype=np.float64)
        positives = labels == 1.0
        negatives = ~positives
        gaussian_nll = (
            0.5 * np.log(2.0 * math.pi * stds ** 2) +
            0.5 * ((truth - means) / stds) ** 2)
        return {
            "count": count,
            "positive_count": int(positives.sum()),
            "violation_brier": float(np.mean((probabilities - labels) ** 2)),
            "false_safe": (
                float(np.mean(probabilities[positives] < 0.5))
                if positives.any() else None),
            "false_alarm": (
                float(np.mean(probabilities[negatives] >= 0.5))
                if negatives.any() else None),
            "margin_mae": float(np.mean(np.abs(means - truth))),
            "margin_nll": float(np.mean(gaussian_nll)),
        }

    return {
        "all_active_disturbance": score(records),
        "visible": score([item for item in records if item["visible"]]),
        "occluded": score([item for item in records if not item["visible"]]),
        "occluded_bound_contact": score([
            item for item in records
            if not item["visible"] and item["bound_contact"]]),
        "subset_assignment_uses_evaluation_labels_only": True,
    }


def train_and_export_structured_belief(
    corpus_root: Path,
    artifact_path: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    dirichlet_alpha: float = 1.0,
    emission_powers: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    transition_tying: str = "identity_specific",
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
    couple_contact_semantics: bool = False,
    calibrate_disturbance_on_validation: bool = False,
    observability_conditioned_calibration: bool = False,
    continuous_entity_motion: bool = False,
    entity_motion_mode: str = "full",
    entity_motion_transition_model: str = "action_vector",
) -> tuple[list[dict], dict]:
    """Fit on train, freeze, then export held-out structured beliefs."""

    root = Path(corpus_root).expanduser().resolve()
    artifact_path = Path(artifact_path).expanduser().resolve()
    if artifact_path.exists():
        raise FileExistsError(f"belief artifact already exists: {artifact_path}")
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    requested = set(partitions)
    if not requested or not requested <= {"validation", "test"}:
        raise ValueError("evaluation partitions must be validation/test")
    if calibrate_disturbance_on_validation and not couple_contact_semantics:
        raise ValueError(
            "disturbance calibration requires contact-semantic coupling")
    if (observability_conditioned_calibration and
            not calibrate_disturbance_on_validation):
        raise ValueError(
            "observability-conditioned calibration requires validation "
            "calibration")
    if observability_conditioned_calibration and not continuous_entity_motion:
        raise ValueError(
            "observability-conditioned calibration requires continuous "
            "entity motion")
    if calibrate_disturbance_on_validation and "validation" in requested:
        raise ValueError(
            "validation cannot be both calibration and evaluation partition")
    if continuous_entity_motion and not couple_contact_semantics:
        raise ValueError(
            "continuous entity motion requires contact-semantic coupling")
    if entity_motion_mode not in {"full", "vision_only", "contact_only"}:
        raise ValueError(
            "entity_motion_mode must be full, vision_only or contact_only")
    if not continuous_entity_motion and entity_motion_mode != "full":
        raise ValueError(
            "entity_motion_mode ablations require continuous entity motion")
    if entity_motion_transition_model not in {
            "action_vector", "contact_normal", "response_linear",
            "interaction_mixture"}:
        raise ValueError(
            "entity_motion_transition_model must be action_vector, "
            "contact_normal, response_linear or interaction_mixture")
    if (not continuous_entity_motion and
            entity_motion_transition_model != "action_vector"):
        raise ValueError(
            "entity motion transition ablations require continuous entity motion")
    manifest = _json(root / "estimator_manifest.json")
    train_items = [
        item for item in manifest["cases"] if item["partition"] == "train"]
    evaluation_items = [
        item for item in manifest["cases"] if item["partition"] in requested]
    if not train_items or not evaluation_items:
        raise ValueError("structured belief needs train and evaluation cases")

    training_sequences = []
    disturbance_training_sequences = []
    entity_motion_training_sequences = []
    for item in train_items:
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        emissions = predict_geometry_contact_sequence(
            observation, program, scene,
            process_noise_std_m=process_noise_std_m)
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        identities = [
            row["native_contact"]["identity"] for row in labels]
        training_sequences.append((emissions, identities))
        disturbance_training_sequences.append((program, labels))
        entity_motion_training_sequences.append(
            (program, observation, labels))
    contact_parameters, selection = fit_contact_dynamics(
        training_sequences,
        dirichlet_alpha=dirichlet_alpha,
        emission_powers=emission_powers,
        transition_tying=transition_tying)
    disturbance_parameters = (
        fit_disturbance_contact_dynamics(
            disturbance_training_sequences,
            dirichlet_alpha=dirichlet_alpha)
        if couple_contact_semantics else None)
    entity_motion_parameters = (
        fit_contact_entity_motion(
            entity_motion_training_sequences,
            contact_identities=CONTACT_IDENTITIES,
            transition_model=entity_motion_transition_model)
        if continuous_entity_motion else None)
    if entity_motion_parameters is not None:
        entity_motion_parameters["mode"] = entity_motion_mode
        entity_motion_parameters["use_contact_transition"] = (
            entity_motion_mode != "vision_only")
        entity_motion_parameters["use_pose_measurements"] = (
            entity_motion_mode != "contact_only")

    disturbance_calibration = None
    if calibrate_disturbance_on_validation:
        validation_items = [
            item for item in manifest["cases"]
            if item["partition"] == "validation"]
        if not validation_items:
            raise ValueError("disturbance calibration requires validation cases")
        probabilities = []
        labels = []
        measurement_used = []
        bound_contact_probabilities = []
        for item in validation_items:
            program = _json(root / item["program_path"])
            observation = _json(root / item["observation_path"])
            scene = _scene(_json(root / item["scene_path"]), program)
            predictions = predict_contact_coupled_sequence(
                observation, program, scene, contact_parameters,
                disturbance_parameters=disturbance_parameters,
                entity_motion_parameters=entity_motion_parameters,
                process_noise_std_m=process_noise_std_m,
                normalized_std_floor=normalized_std_floor)
            # Freeze this sequence before opening its validation labels.
            truth = _json(
                root / item["privileged_labels_path"])["waypoints"]
            predicate_types = {
                predicate["predicate_id"]: predicate["type"]
                for stage in program["stages"]
                for predicate in stage["predicates"]}
            for prediction, waypoint in zip(predictions, truth):
                for belief in prediction["predicate_beliefs"]:
                    predicate_id = belief["predicate_id"]
                    margin = waypoint["margins"][predicate_id]
                    if (predicate_types[predicate_id] ==
                            "disturbance_budget" and margin["active"]):
                        probabilities.append(float(belief[
                            "raw_disturbance_violation_probability"]))
                        labels.append(int(
                            float(margin["normalized_margin"]) < 0.0))
                        entity_belief = belief.get("entity_motion_belief")
                        if entity_belief is not None:
                            measurement_used.append(bool(
                                entity_belief["measurement_used"]))
                            bound_contact_probabilities.append(float(
                                entity_belief[
                                    "bound_entity_contact_probability"]))
        disturbance_calibration = (
            fit_observability_logit_calibration(
                probabilities, labels, measurement_used,
                bound_contact_probabilities)
            if observability_conditioned_calibration else
            fit_logit_calibration(probabilities, labels))

    artifact = {
        **contact_parameters,
        "process_noise_std_m": process_noise_std_m,
        "normalized_std_floor": normalized_std_floor,
        "task_case_stage_or_predicate_ids_as_features": False,
        "fitted_from_partition": "train",
        "couple_contact_semantics": bool(couple_contact_semantics),
        "disturbance_contact_dynamics": disturbance_parameters,
        "disturbance_validation_calibration": disturbance_calibration,
        "observability_conditioned_calibration": bool(
            observability_conditioned_calibration),
        "continuous_entity_motion": bool(continuous_entity_motion),
        "entity_motion_mode": entity_motion_mode,
        "entity_motion_transition_model": entity_motion_transition_model,
        "entity_motion_parameters": entity_motion_parameters,
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    # Freeze every held-out prediction before opening any held-out label file.
    predicted = {}
    for item in evaluation_items:
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        predictor = (
            predict_contact_coupled_sequence
            if couple_contact_semantics else predict_structured_sequence)
        predictor_kwargs = {
            "process_noise_std_m": process_noise_std_m,
            "normalized_std_floor": normalized_std_floor,
        }
        if couple_contact_semantics:
            predictor_kwargs["disturbance_parameters"] = (
                disturbance_parameters)
            predictor_kwargs["disturbance_calibration"] = (
                disturbance_calibration)
            predictor_kwargs["entity_motion_parameters"] = (
                entity_motion_parameters)
        predicted[item["case_id"]] = {
            "program": program,
            "predictions": predictor(
                observation, program, scene, artifact,
                **predictor_kwargs),
        }

    samples = []
    for item in evaluation_items:
        case = predicted[item["case_id"]]
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        if len(labels) != len(case["predictions"]):
            raise ValueError(f"case {item['case_id']} label length mismatch")
        for prediction, waypoint in zip(case["predictions"], labels):
            index = int(waypoint["waypoint_index"])
            if prediction["sample_index"] != index:
                raise ValueError(f"case {item['case_id']} index mismatch")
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

    report = {
        "schema": (
            "precision_contact_coupled_graph_belief_report_v1"
            if couple_contact_semantics else
            "precision_structured_graph_belief_report_v1"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact_path": str(artifact_path),
        "artifact_sha256": _sha256(artifact_path),
        "corpus_manifest": str(root / "estimator_manifest.json"),
        "corpus_manifest_sha256": _sha256(root / "estimator_manifest.json"),
        "model": (
            "contact_semantic_coupled_hmm_and_probabilistic_activation_graph"
            if couple_contact_semantics else
            "explicit_contact_hmm_and_probabilistic_activation_graph"),
        "contact_semantics_coupled_into_stage_transition": bool(
            couple_contact_semantics),
        "disturbance_calibrated_on_validation": bool(
            disturbance_calibration is not None),
        "disturbance_validation_calibration": disturbance_calibration,
        "observability_conditioned_calibration": bool(
            observability_conditioned_calibration),
        "continuous_entity_motion": bool(continuous_entity_motion),
        "entity_motion_mode": entity_motion_mode,
        "entity_motion_transition_model": entity_motion_transition_model,
        "entity_motion_parameters": entity_motion_parameters,
        "task_case_stage_or_predicate_ids_as_features": False,
        "prediction_before_evaluation_label_read": True,
        "emission_power_selection": selection,
        "selected_emission_power": contact_parameters["emission_power"],
        "transition_tying": transition_tying,
        "training_contact_counts": contact_parameters[
            "training_contact_counts"],
        "training_cases": [item["case_id"] for item in train_items],
        "evaluation_cases": [item["case_id"] for item in evaluation_items],
        "metrics": score_samples(samples),
        "entity_motion_support_metrics": (
            score_entity_motion_support(samples)
            if continuous_entity_motion else None),
        "claim_scope": (
            "synthetic_contact_coupled_belief_diagnostic_only_not_R2_or_"
            "real_generalization_evidence"
            if couple_contact_semantics else
            "synthetic_structured_belief_diagnostic_only_not_R2_or_"
            "real_generalization_evidence"),
    }
    return samples, report
