from dataclasses import replace

import pytest

from precision_layer.closed_loop_controller_benchmark import _rollout
from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.procedural_mujoco import make_scene
from precision_layer.short_horizon_controller_benchmark import (
    select_validation_horizon_alpha,
)


pytest.importorskip("mujoco")


def test_short_physics_horizon_is_recorded_in_closed_loop():
    case = generate_cases(GeneratorConfig(
        seed=41, train_count=3, validation_count=1, test_count=1))[0]
    full = make_scene(case, seed=5, contact_profile="beta")
    short = replace(full, trajectory_positions=full.trajectory_positions[:4])

    episode = _rollout(
        short,
        mode="posterior_chance_horizon",
        particle_count=32,
        seed=11,
        chance_alpha=0.5,
        residual_multipliers=(-1.0, 1.0),
        physics_steps_per_action=1,
        view_count=2,
        translation_noise_std_m=0.0015,
        view_dropout_probability=0.0,
        process_noise_std_m=0.0005,
        normalized_std_floor=0.05,
        decision_horizon_steps=2,
    )

    assert episode["step_count"] == 3
    assert [item["decision_horizon_steps"] for item in episode["records"]] == [
        2, 2, 1]
    assert all(
        item["selected_candidate"]["horizon_steps"] >= 1
        for item in episode["records"])


def test_short_horizon_alpha_selection_is_validation_only():
    def report(alpha, completion, magnitude):
        return {
            "schema": "precision_short_horizon_benchmark_v1",
            "partitions": ["validation"],
            "configuration": {
                "chance_alpha": alpha,
                "decision_horizon_steps": 3,
            },
            "metrics": {"posterior_chance_horizon": {
                "episode_success_rate": 0.2,
                "episode_any_active_hard_violation_rate": 0.8,
                "terminal_completion_rate": completion,
                "active_hard_normalized_violation_mean": magnitude,
                "final_goal_error_m_mean": 0.001,
            }},
        }

    selection = select_validation_horizon_alpha([
        report(0.1, 0.5, 1.0),
        report(0.5, 0.7, 1.2),
        report(0.9, 0.7, 1.1),
    ])

    assert selection["selected_chance_alpha"] == 0.9
    assert selection["validation_only"] is True
    with pytest.raises(ValueError, match="validation only"):
        invalid = report(0.1, 0.5, 1.0)
        invalid["partitions"] = ["test"]
        select_validation_horizon_alpha([invalid])
