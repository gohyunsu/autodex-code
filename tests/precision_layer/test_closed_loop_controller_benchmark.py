from dataclasses import replace

import numpy as np
import pytest

from precision_layer.closed_loop_controller_benchmark import (
    _aggregate,
    _append_tracking_candidate,
    _budgeted_particles,
    _observe_and_update,
    _rollout,
    select_validation_chance_alpha,
)
from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.procedural_mujoco import make_scene


pytest.importorskip("mujoco")


def test_budgeted_particles_use_deterministic_mid_bin_subset():
    particles = np.arange(24, dtype=float).reshape(8, 3)

    selected = _budgeted_particles(particles, 4)

    np.testing.assert_array_equal(selected, particles[[1, 3, 5, 7]])


def test_observation_dropout_propagates_previous_executed_action():
    means, weights, particles, visible = _observe_and_update(
        np.asarray([0.5, 0.5, 0.5]),
        np.asarray([0.01, -0.02, 0.03]),
        np.asarray([[0.1, 0.2, 0.3]]),
        np.ones(1),
        np.tile([0.1, 0.2, 0.3], (32, 1)),
        rng=np.random.default_rng(2),
        view_count=4,
        translation_noise_std_m=0.001,
        view_dropout_probability=1.0,
        process_noise_std_m=0.0,
    )

    assert visible == 0
    np.testing.assert_allclose(means, [[0.11, 0.18, 0.33]])
    np.testing.assert_allclose(weights, [1.0])
    np.testing.assert_allclose(particles, np.tile([0.11, 0.18, 0.33], (32, 1)))


def test_visible_independent_views_form_one_calibrated_gaussian():
    sigma = 0.002
    means, weights, particles, visible = _observe_and_update(
        np.zeros(3),
        np.zeros(3),
        np.zeros((1, 3)),
        np.ones(1),
        np.zeros((20000, 3)),
        rng=np.random.default_rng(13),
        view_count=4,
        translation_noise_std_m=sigma,
        view_dropout_probability=0.0,
        process_noise_std_m=0.0,
    )

    assert visible == 4
    assert means.shape == (1, 3)
    np.testing.assert_allclose(weights, [1.0])
    np.testing.assert_allclose(
        np.std(particles, axis=0, ddof=1),
        [sigma / 2.0] * 3,
        rtol=0.03)


def test_tracking_candidate_recovers_all_axis_error_with_bounded_norm():
    values = _append_tracking_candidate(
        [[0.0, 0.0, 0.0]],
        belief_mean=np.asarray([0.1, -0.1, 0.1]),
        nominal_action=np.asarray([0.01, 0.0, 0.0]),
        target_position=np.asarray([0.12, 0.0, 0.0]),
        maximum_norm_m=0.02,
    )

    assert len(values) == 2
    assert np.linalg.norm(values[1]) == pytest.approx(0.02)
    assert all(np.sign(values[1]) == np.asarray([1.0, 1.0, -1.0]))


def test_short_closed_loop_rollout_changes_future_state_and_records_contacts():
    case = generate_cases(GeneratorConfig(
        seed=31, train_count=3, validation_count=1, test_count=1))[0]
    full = make_scene(case, seed=9, contact_profile="beta")
    short = replace(full, trajectory_positions=full.trajectory_positions[:5])

    episode = _rollout(
        short,
        mode="posterior_chance",
        particle_count=32,
        seed=7,
        chance_alpha=0.1,
        residual_multipliers=(-1.0, 1.0),
        physics_steps_per_action=1,
        view_count=2,
        translation_noise_std_m=0.0015,
        view_dropout_probability=0.0,
        process_noise_std_m=0.0005,
        normalized_std_floor=0.05,
    )

    assert episode["step_count"] == 4
    assert len(episode["records"]) == 4
    assert all("realized_position" in record for record in episode["records"])
    assert all("contact_identity" in record for record in episode["records"])
    previous = np.asarray(episode["records"][0]["realized_position"])
    nominal = np.asarray(episode["records"][1]["nominal_action"])
    residual = np.asarray(
        episode["records"][1]["selected_residual_action"])
    np.testing.assert_allclose(
        episode["records"][1]["commanded_position"],
        previous + nominal + residual)
    assert episode["records"][1]["commanded_position"] != pytest.approx(
        list(short.trajectory_positions[2]))


def test_closed_loop_aggregation_keeps_episode_outcomes_separate():
    values = []
    for mode, success in (("base_only", False), ("posterior_chance", True)):
        values.append({
            "mode": mode,
            "episode_success": success,
            "terminal_complete": success,
            "any_active_hard_violation": not success,
            "active_hard_violation_step_rate": 0.5 if not success else 0.0,
            "active_hard_normalized_violation_mean": 1.0 if not success else 0.0,
            "final_goal_error_m": 0.002,
            "intervention_norm_m_mean": 0.001,
            "chance_feasible_candidate_exists_rate": 0.75,
            "decision_elapsed_s_mean": 0.01,
            "decision_elapsed_s_p95": 0.02,
            "maximum_neighbour_displacement_m": 0.0,
        })

    metrics = _aggregate(values)

    assert metrics["base_only"]["episode_success_rate"] == 0.0
    assert metrics["posterior_chance"]["episode_success_rate"] == 1.0


def test_chance_alpha_selection_uses_validation_only_lexicographic_rule():
    def report(alpha, magnitude, goal):
        return {
            "schema": "precision_closed_loop_controller_benchmark_v1",
            "partitions": ["validation"],
            "configuration": {"chance_alpha": alpha, "seed": 7},
            "metrics": {"posterior_chance": {
                "episode_success_rate": 0.3,
                "episode_any_active_hard_violation_rate": 0.7,
                "terminal_completion_rate": 0.6,
                "active_hard_normalized_violation_mean": magnitude,
                "final_goal_error_m_mean": goal,
            }},
        }

    selection = select_validation_chance_alpha([
        report(0.1, 1.3, 0.001),
        report(0.5, 1.2, 0.002),
        report(0.9, 1.2, 0.003),
    ])

    assert selection["selected_chance_alpha"] == 0.5
    assert selection["validation_only"] is True


def test_chance_alpha_selection_rejects_test_report():
    with pytest.raises(ValueError, match="validation only"):
        select_validation_chance_alpha([{
            "schema": "precision_closed_loop_controller_benchmark_v1",
            "partitions": ["test"],
        }])
