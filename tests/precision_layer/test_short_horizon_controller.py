import numpy as np

from precision_layer.short_horizon_controller import (
    evaluate_short_horizon_candidates,
    select_short_horizon_residual_action,
)


def _delayed_obstacle_rollout(initial_state, actions):
    position = np.asarray(initial_state, dtype=float).copy()
    evaluations = []
    for action in actions:
        position += action
        margin = 1.0 if position[0] < 1.5 else abs(position[1]) - 0.5
        evaluations.append({"delayed_clearance": {
            "normalized_margin": margin,
        }})
    return {
        "final_position": position,
        "evaluations": evaluations,
    }


def test_short_horizon_anticipates_violation_beyond_first_step():
    common = {
        "residual_candidates": [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "state_hypotheses": [[0.0, 0.0, 0.0]],
        "hypothesis_weights": [1.0],
        "rollout": _delayed_obstacle_rollout,
        "hard_predicate_ids": ["delayed_clearance"],
        "predicate_active_probabilities": {"delayed_clearance": 1.0},
        "chance_alpha": 0.1,
        "mode": "posterior_chance",
        "goal_scale_m": 1.0,
        "intervention_scale_m": 1.0,
    }
    one_step = select_short_horizon_residual_action(
        nominal_actions=[[1.0, 0.0, 0.0]],
        target_position=[1.0, 0.0, 0.0],
        **common,
    )
    two_step = select_short_horizon_residual_action(
        nominal_actions=[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        target_position=[2.0, 0.0, 0.0],
        **common,
    )

    assert one_step["selected_residual_action"] == [0.0, 0.0, 0.0]
    assert two_step["selected_residual_action"] == [0.0, 1.0, 0.0]
    assert two_step["selected_candidate"]["horizon_steps"] == 2


def test_horizon_risk_is_probability_of_any_branch_violation():
    records = evaluate_short_horizon_candidates(
        nominal_actions=[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        residual_candidates=[[0.0, 0.0, 0.0]],
        state_hypotheses=[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        hypothesis_weights=[0.25, 0.75],
        target_position=[2.0, 0.0, 0.0],
        rollout=_delayed_obstacle_rollout,
        hard_predicate_ids=["delayed_clearance"],
        predicate_active_probabilities={"delayed_clearance": 1.0},
        chance_alpha=0.3,
        mode="posterior_chance",
    )

    assert records[0]["violation_risk"]["delayed_clearance"] == 0.25
    assert records[0]["feasible"] is True
