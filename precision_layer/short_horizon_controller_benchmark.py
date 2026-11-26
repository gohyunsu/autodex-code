"""R3-gamma closed-loop short-horizon contact-dynamics diagnostic."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

from .closed_loop_controller_benchmark import _aggregate, _rollout
from .estimator_corpus import audit_estimator_corpus
from .point_state_baseline import _json, _scene


HORIZON_CONTROLLER_MODES = (
    "base_only",
    "posterior_chance_one_step",
    "map_horizon",
    "posterior_mean_horizon",
    "posterior_chance_horizon",
)


def select_validation_horizon_alpha(
    validation_reports: Sequence[Mapping],
) -> dict:
    """Select chance level from validation posterior-horizon outcomes only."""

    if not validation_reports:
        raise ValueError("validation_reports cannot be empty")
    candidates = []
    shared_signature = None
    for report in validation_reports:
        if report.get("schema") != "precision_short_horizon_benchmark_v1":
            raise ValueError("unsupported short-horizon report schema")
        if report.get("partitions") != ["validation"]:
            raise ValueError("chance alpha must be selected from validation only")
        configuration = report["configuration"]
        alpha = float(configuration["chance_alpha"])
        signature = {
            key: value for key, value in configuration.items()
            if key != "chance_alpha"}
        if shared_signature is None:
            shared_signature = signature
        elif signature != shared_signature:
            raise ValueError("validation reports differ beyond chance_alpha")
        metric = report["metrics"]["posterior_chance_horizon"]
        candidates.append({
            "chance_alpha": alpha,
            "episode_success_rate": float(metric["episode_success_rate"]),
            "episode_any_active_hard_violation_rate": float(
                metric["episode_any_active_hard_violation_rate"]),
            "terminal_completion_rate": float(
                metric["terminal_completion_rate"]),
            "active_hard_normalized_violation_mean": float(
                metric["active_hard_normalized_violation_mean"]),
            "final_goal_error_m_mean": float(
                metric["final_goal_error_m_mean"]),
        })
    candidates.sort(key=lambda item: item["chance_alpha"])
    selected = min(candidates, key=lambda item: (
        -item["episode_success_rate"],
        item["episode_any_active_hard_violation_rate"],
        -item["terminal_completion_rate"],
        item["active_hard_normalized_violation_mean"],
        item["final_goal_error_m_mean"],
        item["chance_alpha"],
    ))
    return {
        "schema": "precision_short_horizon_alpha_selection_v1",
        "selected_chance_alpha": selected["chance_alpha"],
        "selection_order": [
            "maximize_episode_success_rate",
            "minimize_episode_any_active_hard_violation_rate",
            "maximize_terminal_completion_rate",
            "minimize_active_hard_normalized_violation_mean",
            "minimize_final_goal_error_m_mean",
            "minimize_chance_alpha",
        ],
        "validation_only": True,
        "shared_configuration_excluding_chance_alpha": shared_signature,
        "candidates": candidates,
        "claim_scope": (
            "validation_hyperparameter_selection_only_not_test_or_R3_"
            "evidence"),
    }


def run_short_horizon_benchmark(
    corpus_root: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    particle_count: int = 32,
    seed: int = 0,
    chance_alpha: float = 0.1,
    residual_multipliers: Sequence[float] = (-2.0, -1.0, 1.0, 2.0),
    physics_steps_per_action: int = 5,
    decision_horizon_steps: int = 3,
    decision_particle_count: int = 8,
    view_count: int = 4,
    translation_noise_std_m: float = 0.0015,
    view_dropout_probability: float = 0.1,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
    maximum_cases: int | None = None,
) -> tuple[list[dict], dict]:
    """Compare point and posterior short-horizon branches in closed loop."""

    root = Path(corpus_root).expanduser().resolve()
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    if type(particle_count) is not int or particle_count < 32:
        raise ValueError("particle_count must be an integer of at least 32")
    if type(physics_steps_per_action) is not int or physics_steps_per_action < 1:
        raise ValueError("physics_steps_per_action must be positive")
    if type(decision_horizon_steps) is not int or decision_horizon_steps < 2:
        raise ValueError("decision_horizon_steps must be an integer of at least 2")
    if (type(decision_particle_count) is not int or
            not 1 <= decision_particle_count <= particle_count):
        raise ValueError(
            "decision_particle_count must be between 1 and particle_count")
    if type(view_count) is not int or view_count < 1:
        raise ValueError("view_count must be positive")
    if not 0 <= view_dropout_probability <= 1:
        raise ValueError("view_dropout_probability must be in [0, 1]")
    if not math.isfinite(chance_alpha) or not 0 <= chance_alpha <= 1:
        raise ValueError("chance_alpha must be in [0, 1]")
    for name, value in {
            "translation_noise_std_m": translation_noise_std_m,
            "process_noise_std_m": process_noise_std_m,
            "normalized_std_floor": normalized_std_floor}.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if normalized_std_floor <= 0 or translation_noise_std_m <= 0:
        raise ValueError("noise and normalized std floor must be positive")
    requested = set(partitions)
    if not requested or not requested <= {"validation", "test"}:
        raise ValueError("partitions must be validation and/or test")
    manifest = _json(root / "estimator_manifest.json")
    cases = [
        item for item in manifest["cases"]
        if item["partition"] in requested]
    if maximum_cases is not None:
        if type(maximum_cases) is not int or maximum_cases < 1:
            raise ValueError("maximum_cases must be a positive integer")
        cases = cases[:maximum_cases]
    if not cases:
        raise ValueError("no requested evaluation cases")

    episodes = []
    for item in cases:
        program = _json(root / item["program_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        for mode in HORIZON_CONTROLLER_MODES:
            episodes.append(_rollout(
                scene,
                mode=mode,
                particle_count=particle_count,
                seed=seed,
                chance_alpha=chance_alpha,
                residual_multipliers=residual_multipliers,
                physics_steps_per_action=physics_steps_per_action,
                view_count=view_count,
                translation_noise_std_m=translation_noise_std_m,
                view_dropout_probability=view_dropout_probability,
                process_noise_std_m=process_noise_std_m,
                normalized_std_floor=normalized_std_floor,
                decision_horizon_steps=decision_horizon_steps,
                decision_particle_count=decision_particle_count,
            ))
    return episodes, {
        "schema": "precision_short_horizon_benchmark_v1",
        "corpus_root": str(root),
        "partitions": sorted(requested),
        "case_count": len(cases),
        "controller_modes": list(HORIZON_CONTROLLER_MODES),
        "paired_observation_noise_across_modes": True,
        "matched_horizon_modes_share_action_candidates_and_horizon": True,
        "point_horizon_modes_use_one_exact_state_branch": True,
        "posterior_modes_share_fixed_budget_particle_subset": True,
        "one_step_mode_is_an_ablation_not_compute_matched": True,
        "configuration": {
            "particle_count": particle_count,
            "seed": seed,
            "chance_alpha": chance_alpha,
            "residual_multipliers": list(map(float, residual_multipliers)),
            "adaptive_residual_candidate_count": (
                (len(residual_multipliers) + 1) ** 2 + 1),
            "decision_horizon_steps": decision_horizon_steps,
            "decision_particle_count": decision_particle_count,
            "physics_steps_per_action": physics_steps_per_action,
            "view_count": view_count,
            "translation_noise_std_m": translation_noise_std_m,
            "view_dropout_probability": view_dropout_probability,
            "process_noise_std_m": process_noise_std_m,
            "normalized_std_floor": normalized_std_floor,
        },
        "metrics": _aggregate(episodes, HORIZON_CONTROLLER_MODES),
        "limitations": [
            "primitive_translation_only_world_not_full_SE3",
            "oracle_mujoco_dynamics_not_learned_deployment_model",
            "current_active_probability_is_held_constant_across_each_branch",
            "synthetic_pose_observation_not_rendered_multiview_tracking",
            "gaussian_fusion_is_calibrated_only_to_the_synthetic_generator",
            "wrench_is_logged_but_not_used_by_the_belief",
            "no_matched_recurrent_residual_baseline",
            "not_real_robot_evidence",
        ],
        "claim_scope": (
            "closed_loop_R3_gamma_simulation_diagnostic_only_not_R3_or_"
            "real_robot_evidence"),
    }
