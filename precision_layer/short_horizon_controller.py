"""Task-name-free short-horizon residual selection under a state belief.

The controller evaluates the same first-step residual candidates under a
caller-supplied dynamics rollout.  A branch then follows the remaining
nominal Cartesian increments for a fixed horizon.  Constraint risk is the
probability that a hard predicate becomes negative at least once anywhere in
that branch.  This makes future reachability and contact response visible to
the decision without introducing a named skill or task-specific controller.

The module is deliberately agnostic to the dynamics backend.  The R3-gamma
diagnostic supplies MuJoCo rollouts; a deployed system may instead supply a
learned or hybrid contact model after calibrating it on validation data.
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

import numpy as np

from .posterior_controller import (
    _decision_hypotheses,
    _matrix,
    _normalized_margin,
    _vector,
    _weights,
)


DynamicsRollout = Callable[
    [np.ndarray, np.ndarray],
    Mapping[str, object],
]


def evaluate_short_horizon_candidates(
    *,
    nominal_actions: Sequence[Sequence[float]],
    residual_candidates: Sequence[Sequence[float]],
    state_hypotheses: Sequence[Sequence[float]],
    hypothesis_weights: Sequence[float],
    target_position: Sequence[float],
    rollout: DynamicsRollout,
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
    """Score first-step residuals through a fixed future action horizon.

    ``rollout(initial_state, actions)`` must return ``final_position`` and an
    ``evaluations`` sequence with one predicate-result mapping per action.
    Only the first nominal action receives the candidate residual; all later
    increments are shared across candidates.
    """

    actions = _matrix(nominal_actions, "nominal_actions")
    candidates = _matrix(residual_candidates, "residual_candidates")
    hypotheses = _matrix(state_hypotheses, "state_hypotheses")
    weights = _weights(hypothesis_weights, len(hypotheses))
    target = _vector(target_position, "target_position")
    if not callable(rollout):
        raise ValueError("rollout must be callable")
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
            raise ValueError(f"missing active probability for {predicate_id}")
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
        branch_actions = actions.copy()
        branch_actions[0] += residual
        goal_errors = []
        worst_margins = {
            predicate_id: [] for predicate_id in hard_predicate_ids}
        for state in decision_states:
            branch = rollout(state.copy(), branch_actions.copy())
            if not isinstance(branch, Mapping):
                raise ValueError("rollout must return a mapping")
            final_position = _vector(
                branch.get("final_position"), "rollout final_position")
            evaluations = branch.get("evaluations")
            if (not isinstance(evaluations, Sequence) or
                    len(evaluations) != len(branch_actions)):
                raise ValueError(
                    "rollout evaluations must match the action horizon")
            goal_errors.append(float(np.sum((final_position - target) ** 2)))
            for predicate_id in hard_predicate_ids:
                values = []
                for evaluation in evaluations:
                    if not isinstance(evaluation, Mapping):
                        raise ValueError(
                            "each rollout evaluation must be a mapping")
                    if predicate_id not in evaluation:
                        raise ValueError(
                            f"rollout omitted hard predicate {predicate_id}")
                    values.append(_normalized_margin(
                        evaluation[predicate_id], predicate_id))
                worst_margins[predicate_id].append(min(values))

        expected_goal_error = float(
            decision_weights @ np.asarray(goal_errors, dtype=float))
        normalized_goal_error = expected_goal_error / (goal_scale_m ** 2)
        violation_risk = {}
        expected_violation = {}
        chance_excess = {}
        for predicate_id, values in worst_margins.items():
            values_array = np.asarray(values, dtype=float)
            probability_negative = float(
                decision_weights @ (values_array < 0).astype(float))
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
        normalized_intervention = intervention / (intervention_scale_m ** 2)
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
            "horizon_steps": len(branch_actions),
        })
    return records


def select_short_horizon_residual_action(**kwargs) -> dict:
    """Return the least-risk short-horizon candidate without an abort rule."""

    mode = str(kwargs.get("mode", "posterior_chance"))
    records = evaluate_short_horizon_candidates(**kwargs)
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
        "schema": "precision_short_horizon_residual_decision_v1",
        "mode": mode,
        "chance_feasible_candidate_exists": bool(feasible),
        "selected_candidate_index": selected["candidate_index"],
        "selected_residual_action": selected["residual_action"],
        "selected_candidate": selected,
        "candidate_scores": records,
        "claim_scope": (
            "analytical_short_horizon_selector_only_not_R3_or_real_robot_"
            "evidence"),
    }
