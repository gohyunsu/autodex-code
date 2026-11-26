"""Task-name-free posterior-aware residual action selection.

The selector is deliberately a small analytical controller primitive.  It
compares a fixed set of residual Cartesian actions under the same nominal
action, state hypotheses, constraint evaluator, and budget.  It never aborts
execution: if no candidate satisfies every requested chance constraint, the
least-violating candidate is returned and the infeasibility is recorded for
evaluation.

This module is an R3 interface scaffold, not real-robot or closed-loop R3
evidence.  A caller must supply calibrated state hypotheses and a geometry or
physics evaluator appropriate to the benchmark.
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

import numpy as np


MarginEvaluator = Callable[[np.ndarray], Mapping[str, object]]


def _vector(value: Sequence[float], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    return result


def _matrix(value: Sequence[Sequence[float]], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if (result.ndim != 2 or result.shape[1:] != (3,) or
            result.shape[0] < 1 or not np.isfinite(result).all()):
        raise ValueError(f"{name} must be a non-empty finite Nx3 matrix")
    return result


def _weights(value: Sequence[float], count: int) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if (result.shape != (count,) or not np.isfinite(result).all() or
            np.any(result < 0) or float(result.sum()) <= 0):
        raise ValueError("hypothesis_weights must be finite non-negative mass")
    return result / result.sum()


def _normalized_margin(value: object, predicate_id: str) -> float:
    if isinstance(value, Mapping):
        if "normalized_margin" not in value:
            raise ValueError(
                f"evaluator result for {predicate_id} lacks normalized_margin")
        value = value["normalized_margin"]
    elif hasattr(value, "normalized_margin"):
        value = getattr(value, "normalized_margin")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(
            f"evaluator result for {predicate_id} must be finite")
    return result


def _decision_hypotheses(
    hypotheses: np.ndarray,
    weights: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    if mode == "map_point":
        index = int(np.argmax(weights))
        return hypotheses[index:index + 1], np.ones(1)
    if mode == "posterior_mean":
        mean = np.sum(hypotheses * weights[:, None], axis=0)
        return mean[None, :], np.ones(1)
    if mode == "posterior_chance":
        return hypotheses, weights
    raise ValueError(
        "mode must be map_point, posterior_mean, or posterior_chance")


def evaluate_residual_candidates(
    *,
    nominal_action: Sequence[float],
    residual_candidates: Sequence[Sequence[float]],
    state_hypotheses: Sequence[Sequence[float]],
    hypothesis_weights: Sequence[float],
    target_position: Sequence[float],
    evaluator: MarginEvaluator,
    hard_predicate_ids: Sequence[str],
    predicate_active_probabilities: Mapping[str, float],
    chance_alpha: float | Mapping[str, float] = 0.1,
    mode: str = "posterior_chance",
    goal_weight: float = 1.0,
    violation_weight: float = 10.0,
    intervention_weight: float = 0.1,
    goal_scale_m: float = 1.0,
    intervention_scale_m: float = 1.0,
) -> list[dict]:
    """Score a shared residual candidate set under one belief reduction.

    ``predicate_active_probabilities`` comes from the declared constraint
    belief, not from a task name.  Violation risk for predicate ``k`` is
    ``P(active_k) * P(margin_k < 0 | active_k)`` under the supplied state
    hypotheses.  Costs use the same hypotheses as the chance constraints.
    """

    nominal = _vector(nominal_action, "nominal_action")
    candidates = _matrix(residual_candidates, "residual_candidates")
    hypotheses = _matrix(state_hypotheses, "state_hypotheses")
    weights = _weights(hypothesis_weights, len(hypotheses))
    target = _vector(target_position, "target_position")
    if not hard_predicate_ids:
        raise ValueError("hard_predicate_ids cannot be empty")
    if len(set(hard_predicate_ids)) != len(hard_predicate_ids):
        raise ValueError("hard_predicate_ids must be unique")
    for name, value in {
            "goal_weight": goal_weight,
            "violation_weight": violation_weight,
            "intervention_weight": intervention_weight}.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    for name, value in {
            "goal_scale_m": goal_scale_m,
            "intervention_scale_m": intervention_scale_m}.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    active = {}
    alpha = {}
    for predicate_id in hard_predicate_ids:
        if predicate_id not in predicate_active_probabilities:
            raise ValueError(
                f"missing active probability for {predicate_id}")
        probability = float(predicate_active_probabilities[predicate_id])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("active probabilities must be in [0, 1]")
        active[predicate_id] = probability
        threshold = (
            float(chance_alpha[predicate_id])
            if isinstance(chance_alpha, Mapping) else float(chance_alpha))
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("chance_alpha must be in [0, 1]")
        alpha[predicate_id] = threshold

    decision_states, decision_weights = _decision_hypotheses(
        hypotheses, weights, mode)
    records = []
    for candidate_index, residual in enumerate(candidates):
        next_states = decision_states + nominal + residual
        goal_errors = np.sum((next_states - target) ** 2, axis=1)
        expected_goal_error = float(decision_weights @ goal_errors)
        normalized_goal_error = expected_goal_error / (goal_scale_m ** 2)
        margins = {predicate_id: [] for predicate_id in hard_predicate_ids}
        for state in next_states:
            evaluated = evaluator(state)
            for predicate_id in hard_predicate_ids:
                if predicate_id not in evaluated:
                    raise ValueError(
                        f"evaluator omitted hard predicate {predicate_id}")
                margins[predicate_id].append(_normalized_margin(
                    evaluated[predicate_id], predicate_id))

        violation_risk = {}
        expected_violation = {}
        chance_excess = {}
        for predicate_id, values in margins.items():
            values_array = np.asarray(values, dtype=np.float64)
            probability_negative = float(
                decision_weights @ (values_array < 0).astype(np.float64))
            negative_magnitude = float(
                decision_weights @ np.maximum(-values_array, 0.0))
            violation_risk[predicate_id] = (
                active[predicate_id] * probability_negative)
            expected_violation[predicate_id] = (
                active[predicate_id] * negative_magnitude)
            chance_excess[predicate_id] = max(
                0.0, violation_risk[predicate_id] - alpha[predicate_id])

        total_expected_violation = float(sum(expected_violation.values()))
        intervention = float(residual @ residual)
        normalized_intervention = (
            intervention / (intervention_scale_m ** 2))
        objective = (
            goal_weight * normalized_goal_error +
            violation_weight * total_expected_violation +
            intervention_weight * normalized_intervention)
        max_excess = max(chance_excess.values())
        total_excess = float(sum(chance_excess.values()))
        records.append({
            "candidate_index": candidate_index,
            "residual_action": residual.tolist(),
            "feasible": max_excess <= 0.0,
            "objective": objective,
            "expected_goal_error_m2": expected_goal_error,
            "normalized_goal_error_squared": normalized_goal_error,
            "intervention_squared_m2": intervention,
            "normalized_intervention_squared": normalized_intervention,
            "expected_normalized_violation": total_expected_violation,
            "violation_risk": violation_risk,
            "chance_excess": chance_excess,
            "max_chance_excess": max_excess,
            "total_chance_excess": total_excess,
        })
    return records


def select_residual_action(**kwargs) -> dict:
    """Return the best candidate and a complete auditable score table.

    Feasible candidates are preferred.  When none are feasible, sorting first
    minimizes maximum and total chance excess, rather than creating an abort
    condition.  Remaining ties use objective, intervention magnitude and the
    caller's stable candidate order.
    """

    mode = str(kwargs.get("mode", "posterior_chance"))
    records = evaluate_residual_candidates(**kwargs)
    feasible = [record for record in records if record["feasible"]]
    pool = feasible or records
    selected = min(pool, key=lambda record: (
        0.0 if feasible else record["max_chance_excess"],
        0.0 if feasible else record["total_chance_excess"],
        record["objective"],
        record["intervention_squared_m2"],
        record["candidate_index"],
    ))
    return {
        "schema": "precision_residual_action_decision_v1",
        "mode": mode,
        "chance_feasible_candidate_exists": bool(feasible),
        "selected_candidate_index": selected["candidate_index"],
        "selected_residual_action": selected["residual_action"],
        "selected_candidate": selected,
        "candidate_scores": records,
        "claim_scope": (
            "analytical_one_step_selector_only_not_closed_loop_or_R3_"
            "or_real_robot_evidence"),
    }
