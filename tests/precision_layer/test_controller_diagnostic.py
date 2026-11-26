import numpy as np
import pytest

from precision_layer.controller_diagnostic import (
    _aggregate,
    _belief_support,
    _hard_predicates,
    transverse_residual_candidates,
    transverse_residual_grid,
)


def test_transverse_candidates_share_a_task_name_free_action_basis():
    candidates = np.asarray(transverse_residual_candidates(
        [0.01, 0.0, 0.0], 0.001))

    assert candidates.shape == (9, 3)
    np.testing.assert_allclose(candidates[0], np.zeros(3))
    np.testing.assert_allclose(candidates @ np.asarray([1.0, 0.0, 0.0]), 0.0)
    assert len({tuple(row) for row in candidates}) == len(candidates)


def test_transverse_candidates_have_deterministic_basis_for_zero_action():
    first = transverse_residual_candidates([0.0, 0.0, 0.0], 0.002)
    second = transverse_residual_candidates([0.0, 0.0, 0.0], 0.002)

    assert first == second
    assert first[0] == [0.0, 0.0, 0.0]


def test_transverse_grid_covers_combined_two_axis_corrections():
    candidates = np.asarray(transverse_residual_grid(
        [0.01, 0.0, 0.0], 0.001))

    assert candidates.shape == (25, 3)
    np.testing.assert_allclose(candidates[0], np.zeros(3))
    assert sum(np.count_nonzero(np.abs(row) > 1e-12) == 2
               for row in candidates) == 16


def test_counterfactual_metric_aggregation_keeps_modes_separate():
    records = []
    for mode, violation in (("base_only", True), ("posterior_chance", False)):
        records.append({
            "mode": mode,
            "realized_any_active_hard_violation": violation,
            "realized_active_hard_violation_count": int(violation),
            "realized_normalized_violation": 2.0 if violation else 0.0,
            "target_error_m": 0.003,
            "intervention_norm_m": 0.001,
            "chance_feasible_candidate_exists": not violation,
        })

    metrics = _aggregate(records)

    assert metrics["base_only"][
        "realized_any_active_hard_violation_rate"] == 1.0
    assert metrics["posterior_chance"][
        "realized_any_active_hard_violation_rate"] == 0.0


def test_transverse_candidate_contract_rejects_invalid_scale():
    with pytest.raises(ValueError, match="scale_m"):
        transverse_residual_candidates([1.0, 0.0, 0.0], 0.0)


def test_hard_success_predicate_is_not_a_preterminal_violation():
    program = {
        "stages": [{
            "predicates": [
                {
                    "predicate_id": "clearance",
                    "hard": True,
                    "terminal_role": "failure",
                    "tolerance": {"value": 0.001},
                },
                {
                    "predicate_id": "target_contact",
                    "hard": True,
                    "terminal_role": "success",
                    "tolerance": {"value": 0.0005},
                },
            ],
        }],
    }

    predicate_ids, scale = _hard_predicates(program)

    assert predicate_ids == ["clearance"]
    assert scale == 0.001


def test_missing_visual_pose_propagates_existing_belief_without_aborting():
    means, weights, particles = _belief_support(
        {
            "base_action": {
                "kind": "cartesian_delta",
                "values": [0.01, -0.02, 0.03],
            },
            "vision": {"entity_hypotheses": []},
        },
        particle_count=32,
        rng=np.random.default_rng(3),
        prior_component_means=np.asarray([[0.1, 0.2, 0.3]]),
        prior_component_weights=np.ones(1),
        prior_particles=np.tile([0.1, 0.2, 0.3], (32, 1)),
        process_noise_std_m=0.0,
    )

    np.testing.assert_allclose(means, [[0.11, 0.18, 0.33]])
    np.testing.assert_allclose(weights, [1.0])
    np.testing.assert_allclose(particles, np.tile([0.11, 0.18, 0.33], (32, 1)))
