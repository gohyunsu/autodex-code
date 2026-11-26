import numpy as np
import pytest

from precision_layer.posterior_controller import (
    evaluate_residual_candidates,
    select_residual_action,
)


def _two_corridor_evaluator(state):
    # Safe outside a narrow forbidden strip around y=0.  This is a generic
    # signed margin, not a named manipulation task.
    return {"clearance": abs(float(state[1])) - 0.2}


def _decision(mode):
    return select_residual_action(
        nominal_action=[0.0, 0.0, 0.0],
        residual_candidates=[
            [0.0, -0.5, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0],
        ],
        state_hypotheses=[
            [0.0, -0.5, 0.0],
            [0.0, 0.5, 0.0],
        ],
        hypothesis_weights=[0.5, 0.5],
        target_position=[0.0, 0.5, 0.0],
        evaluator=_two_corridor_evaluator,
        hard_predicate_ids=["clearance"],
        predicate_active_probabilities={"clearance": 1.0},
        chance_alpha=0.1,
        mode=mode,
        violation_weight=10.0,
        intervention_weight=0.0,
    )


def test_posterior_chance_uses_all_modes_while_mean_collapses_them():
    mean = _decision("posterior_mean")
    posterior = _decision("posterior_chance")

    assert mean["selected_residual_action"] == [0.0, 0.5, 0.0]
    assert posterior["selected_residual_action"] == [0.0, 0.0, 0.0]
    selected = posterior["selected_candidate"]
    assert selected["violation_risk"]["clearance"] == 0.0
    shifted = posterior["candidate_scores"][2]
    assert shifted["violation_risk"]["clearance"] == 0.5
    assert shifted["feasible"] is False


def test_no_feasible_candidate_returns_least_violating_action_without_abort():
    decision = select_residual_action(
        nominal_action=[0.0, 0.0, 0.0],
        residual_candidates=[[0.0, 0.0, 0.0], [0.0, 0.05, 0.0]],
        state_hypotheses=[[0.0, 0.0, 0.0]],
        hypothesis_weights=[1.0],
        target_position=[0.0, 0.0, 0.0],
        evaluator=_two_corridor_evaluator,
        hard_predicate_ids=["clearance"],
        predicate_active_probabilities={"clearance": 1.0},
        chance_alpha=0.0,
        mode="posterior_chance",
    )

    assert decision["chance_feasible_candidate_exists"] is False
    assert decision["selected_residual_action"] == [0.0, 0.05, 0.0]
    assert len(decision["candidate_scores"]) == 2


def test_map_point_uses_stable_highest_weight_hypothesis():
    decision = select_residual_action(
        nominal_action=[0.0, 0.0, 0.0],
        residual_candidates=[[0.0, 0.0, 0.0]],
        state_hypotheses=[[0.0, -0.4, 0.0], [0.0, 0.7, 0.0]],
        hypothesis_weights=[0.7, 0.3],
        target_position=[0.0, -0.4, 0.0],
        evaluator=_two_corridor_evaluator,
        hard_predicate_ids=["clearance"],
        predicate_active_probabilities={"clearance": 1.0},
        mode="map_point",
    )

    assert decision["selected_candidate"]["expected_goal_error_m2"] == 0.0


def test_selector_validates_probability_contracts():
    with pytest.raises(ValueError, match="active probabilities"):
        evaluate_residual_candidates(
            nominal_action=np.zeros(3),
            residual_candidates=[np.zeros(3)],
            state_hypotheses=[np.zeros(3)],
            hypothesis_weights=[1.0],
            target_position=np.zeros(3),
            evaluator=_two_corridor_evaluator,
            hard_predicate_ids=["clearance"],
            predicate_active_probabilities={"clearance": 1.1},
        )


def test_objective_normalizes_metric_terms_before_weighting():
    records = evaluate_residual_candidates(
        nominal_action=[0.0, 0.0, 0.0],
        residual_candidates=[[0.0, 0.001, 0.0]],
        state_hypotheses=[[0.0, 0.0, 0.0]],
        hypothesis_weights=[1.0],
        target_position=[0.0, 0.0, 0.0],
        evaluator=lambda _: {"clearance": 1.0},
        hard_predicate_ids=["clearance"],
        predicate_active_probabilities={"clearance": 1.0},
        goal_weight=1.0,
        violation_weight=0.0,
        intervention_weight=1.0,
        goal_scale_m=0.001,
        intervention_scale_m=0.001,
    )

    assert records[0]["normalized_goal_error_squared"] == pytest.approx(1.0)
    assert records[0]["normalized_intervention_squared"] == pytest.approx(1.0)
    assert records[0]["objective"] == pytest.approx(2.0)
