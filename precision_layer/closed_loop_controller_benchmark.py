"""Closed-loop synthetic benchmark for task-name-free precision residuals.

Every controller receives paired observation noise, the same nominal policy
increments, the same local residual candidates, and the same MuJoCo scene.
Selected residuals alter the following payload state, contact, movable-neighbour
state, observation and constraint activation.  The benchmark is an R3-beta
simulation diagnostic; synthetic pose noise and an analytical pose ensemble
are not substitutes for a calibrated real active-constraint belief.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np

from .controller_diagnostic import (
    CONTROLLER_MODES,
    _hard_predicates,
    transverse_residual_grid,
)
from .estimator_corpus import audit_estimator_corpus
from .point_state_baseline import _StageTracker, _json, _scene
from .posterior_controller import select_residual_action
from .procedural_mujoco import (
    PoseStateEvaluator,
    _aggregate_contact_measurements,
    build_model,
    payload_contact_measurement,
    set_payload_pose,
)
from .short_horizon_controller import select_short_horizon_residual_action
from .structured_graph_belief import ProbabilisticActivationGraph


SHORT_HORIZON_MODES = (
    "map_horizon",
    "posterior_mean_horizon",
    "posterior_chance_horizon",
)


def _case_seed(seed: int, case_id: str, mode: str) -> int:
    # Observation and process draws are paired across controller modes.  The
    # mode argument is accepted only to make accidental mode-dependent seeds
    # visible at call sites; it is intentionally excluded from the digest.
    del mode
    digest = hashlib.sha256(f"{seed}:{case_id}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _predicate_beliefs(
    evaluator,
    particles: np.ndarray,
    *,
    normalized_std_floor: float,
) -> list[dict]:
    values = defaultdict(list)
    for particle in particles:
        for predicate_id, result in evaluator(particle).items():
            values[predicate_id].append(float(result.normalized_margin))
    return [{
        "predicate_id": predicate_id,
        "normalized_margin_mean": float(np.mean(margins)),
        "normalized_margin_std": max(
            float(np.std(margins, ddof=1)), normalized_std_floor),
    } for predicate_id, margins in sorted(values.items())]


def _observe_and_update(
    true_position: np.ndarray,
    previous_action: np.ndarray,
    component_means: np.ndarray,
    component_weights: np.ndarray,
    particles: np.ndarray,
    *,
    rng: np.random.Generator,
    view_count: int,
    translation_noise_std_m: float,
    view_dropout_probability: float,
    process_noise_std_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    propagated_means = component_means + previous_action
    propagated_particles = particles + previous_action
    if process_noise_std_m > 0:
        propagated_particles = propagated_particles + rng.normal(
            scale=process_noise_std_m,
            size=propagated_particles.shape)
    visible = [
        index for index in range(view_count)
        if rng.random() >= view_dropout_probability]
    if not visible:
        return (
            propagated_means,
            component_weights,
            propagated_particles,
            0,
        )
    means = np.asarray([
        true_position + rng.normal(
            scale=translation_noise_std_m, size=3)
        for _ in visible
    ], dtype=float)
    # Synthetic views are conditionally independent measurements with known,
    # equal covariance. Their calibrated posterior is a single Gaussian whose
    # mean is the average and whose variance is sigma^2 / view_count. Treating
    # views as alternative mixture modes and adding sigma again would double
    # count observation uncertainty.
    fused_mean = np.mean(means, axis=0)
    fused_std = translation_noise_std_m / math.sqrt(len(visible))
    sampled = fused_mean + rng.normal(
        scale=fused_std, size=particles.shape)
    return fused_mean[None, :], np.ones(1), sampled, len(visible)


def _append_tracking_candidate(
    candidates: list[list[float]],
    *,
    belief_mean: np.ndarray,
    nominal_action: np.ndarray,
    target_position: np.ndarray,
    maximum_norm_m: float,
) -> list[list[float]]:
    correction = target_position - (belief_mean + nominal_action)
    norm = float(np.linalg.norm(correction))
    if norm > maximum_norm_m:
        correction = correction * (maximum_norm_m / norm)
    result = [list(map(float, candidate)) for candidate in candidates]
    if not any(np.allclose(correction, candidate, atol=1e-12, rtol=0)
               for candidate in result):
        result.append(correction.tolist())
    return result


def _budgeted_particles(
    particles: np.ndarray,
    decision_particle_count: int | None,
) -> np.ndarray:
    count = (
        len(particles)
        if decision_particle_count is None else decision_particle_count)
    if type(count) is not int or not 1 <= count <= len(particles):
        raise ValueError(
            "decision_particle_count must be between 1 and particle_count")
    # The iid particle array has a deterministic order under the paired case
    # seed. Mid-bin indices provide a reproducible budgeted subset without
    # drawing mode-specific noise.
    indices = np.floor(
        (np.arange(count) + 0.5) * len(particles) / count
    ).astype(int)
    return particles[indices]


def _physics_branch_rollout(
    model,
    data,
    geometry,
    *,
    payload_site_id: int,
    neighbour_site_id: int | None,
    physics_steps_per_action: int,
):
    """Freeze current MuJoCo state and return a reusable branch rollout.

    Every candidate/hypothesis starts from the identical physical state.  The
    payload pose is replaced by the hypothesis, while the current movable-body
    state is preserved.  This is a diagnostic known-physics predictor, not a
    learned deployment dynamics model.
    """

    import mujoco

    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, state_spec), dtype=float)
    mujoco.mj_getState(model, data, state, state_spec)
    scratch = mujoco.MjData(model)

    def rollout(initial_position: np.ndarray, actions: np.ndarray) -> dict:
        mujoco.mj_setState(model, scratch, state, state_spec)
        set_payload_pose(model, scratch, initial_position)
        mujoco.mj_forward(model, scratch)
        evaluations = []
        positions = []
        for action in actions:
            current = np.asarray(
                scratch.site_xpos[payload_site_id], dtype=float).copy()
            set_payload_pose(model, scratch, current + action)
            mujoco.mj_forward(model, scratch)
            for _ in range(physics_steps_per_action):
                mujoco.mj_step(model, scratch)
            current = np.asarray(
                scratch.site_xpos[payload_site_id], dtype=float).copy()
            neighbour = (
                None if neighbour_site_id is None
                else np.asarray(
                    scratch.site_xpos[neighbour_site_id],
                    dtype=float).copy())
            evaluations.append(geometry.evaluate(
                current, movable_neighbour_position=neighbour))
            positions.append(current.tolist())
        return {
            "final_position": positions[-1],
            "positions": positions,
            "evaluations": evaluations,
        }

    return rollout


def _rollout(
    scene,
    *,
    mode: str,
    particle_count: int,
    seed: int,
    chance_alpha: float,
    residual_multipliers: Sequence[float],
    physics_steps_per_action: int,
    view_count: int,
    translation_noise_std_m: float,
    view_dropout_probability: float,
    process_noise_std_m: float,
    normalized_std_floor: float,
    decision_horizon_steps: int = 1,
    decision_particle_count: int | None = None,
) -> dict:
    import mujoco

    model, _ = build_model(scene)
    data = mujoco.MjData(model)
    set_payload_pose(model, data, scene.start_position)
    mujoco.mj_forward(model, data)
    payload_site_id = model.site("payload_frame").id
    neighbour_site_id = (
        None if scene.movable_neighbour_position is None
        else model.site("movable_neighbour_frame").id)
    geometry = PoseStateEvaluator(scene)
    hard_ids, residual_scale = _hard_predicates(scene.program)
    belief_graph = ProbabilisticActivationGraph(scene.program)
    oracle_graph = _StageTracker(scene.program)
    rng = np.random.default_rng(_case_seed(seed, scene.case_id, mode))
    true_position = np.asarray(
        data.site_xpos[payload_site_id], dtype=float).copy()
    component_means = true_position[None, :].copy()
    component_weights = np.ones(1, dtype=float)
    particles = np.tile(true_position, (particle_count, 1))
    previous_action = np.zeros(3)
    records = []
    any_hard_violation = False
    maximum_neighbour_displacement = 0.0
    initial_neighbour = (
        None if neighbour_site_id is None
        else np.asarray(data.site_xpos[neighbour_site_id], dtype=float).copy())

    nominal_positions = np.asarray(scene.trajectory_positions, dtype=float)
    for step in range(len(nominal_positions) - 1):
        component_means, component_weights, particles, visible_views = (
            _observe_and_update(
                true_position,
                previous_action,
                component_means,
                component_weights,
                particles,
                rng=rng,
                view_count=view_count,
                translation_noise_std_m=translation_noise_std_m,
                view_dropout_probability=view_dropout_probability,
                process_noise_std_m=process_noise_std_m,
            ))
        neighbour_position = (
            None if neighbour_site_id is None
            else np.asarray(
                data.site_xpos[neighbour_site_id], dtype=float).copy())

        def evaluate(position):
            return geometry.evaluate(
                position,
                movable_neighbour_position=neighbour_position)

        predicate_beliefs = _predicate_beliefs(
            evaluate, particles,
            normalized_std_floor=normalized_std_floor)
        active_probabilities, stage_probabilities = belief_graph.step(
            predicate_beliefs)
        active = {
            predicate_id: active_probabilities[predicate_id]
            for predicate_id in hard_ids}
        nominal_action = nominal_positions[step + 1] - nominal_positions[step]
        candidates = transverse_residual_grid(
            nominal_action, residual_scale,
            levels=(*residual_multipliers, 0.0))
        belief_mean = np.sum(
            component_means * component_weights[:, None], axis=0)
        candidates = _append_tracking_candidate(
            candidates,
            belief_mean=belief_mean,
            nominal_action=nominal_action,
            target_position=nominal_positions[step + 1],
            maximum_norm_m=(
                max(abs(float(value)) for value in residual_multipliers) *
                residual_scale),
        )
        decision_started = time.perf_counter()
        if mode in SHORT_HORIZON_MODES:
            horizon = min(
                decision_horizon_steps,
                len(nominal_positions) - step - 1)
            horizon_actions = np.diff(
                nominal_positions[step:step + horizon + 1], axis=0)
            if mode == "map_horizon":
                point = component_means[int(np.argmax(component_weights))]
                states = point[None, :]
            elif mode == "posterior_mean_horizon":
                point = np.sum(
                    component_means * component_weights[:, None], axis=0)
                states = point[None, :]
            else:
                states = _budgeted_particles(
                    particles, decision_particle_count)
            weights = np.full(len(states), 1.0 / len(states))
            decision = select_short_horizon_residual_action(
                nominal_actions=horizon_actions,
                residual_candidates=candidates,
                state_hypotheses=states,
                hypothesis_weights=weights,
                target_position=nominal_positions[step + horizon],
                rollout=_physics_branch_rollout(
                    model,
                    data,
                    geometry,
                    payload_site_id=payload_site_id,
                    neighbour_site_id=neighbour_site_id,
                    physics_steps_per_action=physics_steps_per_action,
                ),
                hard_predicate_ids=hard_ids,
                predicate_active_probabilities=active,
                chance_alpha=chance_alpha,
                mode="posterior_chance",
                goal_scale_m=residual_scale,
                intervention_scale_m=residual_scale,
            )
        elif mode == "base_only":
            decision_mode = "posterior_chance"
            states = particles
            weights = np.full(particle_count, 1.0 / particle_count)
            candidates = [[0.0, 0.0, 0.0]]
        elif mode in {"map_point", "posterior_mean"}:
            decision_mode = mode
            states = component_means
            weights = component_weights
        elif mode in {"posterior_chance", "posterior_chance_one_step"}:
            decision_mode = mode
            if mode == "posterior_chance_one_step":
                decision_mode = "posterior_chance"
                states = _budgeted_particles(
                    particles, decision_particle_count)
            else:
                states = particles
            weights = np.full(len(states), 1.0 / len(states))
        else:
            raise ValueError(f"unsupported controller mode: {mode}")
        if mode not in SHORT_HORIZON_MODES:
            decision = select_residual_action(
                nominal_action=nominal_action,
                residual_candidates=candidates,
                state_hypotheses=states,
                hypothesis_weights=weights,
                target_position=nominal_positions[step + 1],
                evaluator=evaluate,
                hard_predicate_ids=hard_ids,
                predicate_active_probabilities=active,
                chance_alpha=chance_alpha,
                mode=decision_mode,
                goal_scale_m=residual_scale,
                intervention_scale_m=residual_scale,
            )
        decision_elapsed_s = time.perf_counter() - decision_started
        residual = np.asarray(
            decision["selected_residual_action"], dtype=float)
        executed_action = nominal_action + residual
        commanded_position = true_position + executed_action
        set_payload_pose(model, data, commanded_position)
        mujoco.mj_forward(model, data)
        measurements = [payload_contact_measurement(model, data)]
        for _ in range(physics_steps_per_action):
            mujoco.mj_step(model, data)
            measurements.append(payload_contact_measurement(model, data))
        true_position = np.asarray(
            data.site_xpos[payload_site_id], dtype=float).copy()
        neighbour_position = (
            None if neighbour_site_id is None
            else np.asarray(
                data.site_xpos[neighbour_site_id], dtype=float).copy())
        if neighbour_position is not None:
            maximum_neighbour_displacement = max(
                maximum_neighbour_displacement,
                float(np.linalg.norm(neighbour_position - initial_neighbour)))
        realized = geometry.evaluate(
            true_position,
            movable_neighbour_position=neighbour_position)
        normalized = {
            predicate_id: float(result.normalized_margin)
            for predicate_id, result in realized.items()}
        oracle_active, oracle_stages = oracle_graph.step(normalized)
        violated = sorted(
            predicate_id for predicate_id in hard_ids
            if oracle_active[predicate_id] and normalized[predicate_id] < 0)
        any_hard_violation = any_hard_violation or bool(violated)
        contact = _aggregate_contact_measurements(measurements)
        records.append({
            "step": step,
            "visible_view_count": visible_views,
            "belief_active_stage_probabilities": stage_probabilities,
            "oracle_active_stage_ids": oracle_stages,
            "nominal_action": nominal_action.tolist(),
            "selected_residual_action": residual.tolist(),
            "commanded_position": commanded_position.tolist(),
            "realized_position": true_position.tolist(),
            "active_hard_violation_ids": violated,
            "active_hard_normalized_violation": float(sum(
                max(0.0, -normalized[predicate_id])
                for predicate_id in hard_ids
                if oracle_active[predicate_id])),
            "contact_identity": contact["identity"],
            "chance_feasible_candidate_exists": decision[
                "chance_feasible_candidate_exists"],
            "selected_candidate": decision["selected_candidate"],
            "decision_horizon_steps": int(
                decision["selected_candidate"].get("horizon_steps", 1)),
            "decision_elapsed_s": decision_elapsed_s,
        })
        previous_action = executed_action

    stage_ids = {stage["stage_id"] for stage in scene.program["stages"]}
    terminal_complete = stage_ids <= oracle_graph.completed
    final_goal_error = float(np.linalg.norm(
        true_position - np.asarray(scene.goal_position, dtype=float)))
    return {
        "case_id": scene.case_id,
        "partition": scene.partition,
        "geometry_family": scene.geometry_family,
        "layout_family": scene.layout_family,
        "base_policy_class": scene.base_policy_class,
        "mode": mode,
        "step_count": len(records),
        "terminal_complete": terminal_complete,
        "any_active_hard_violation": any_hard_violation,
        "episode_success": terminal_complete and not any_hard_violation,
        "active_hard_violation_step_rate": float(np.mean([
            bool(record["active_hard_violation_ids"])
            for record in records])),
        "active_hard_normalized_violation_mean": float(np.mean([
            record["active_hard_normalized_violation"]
            for record in records])),
        "final_goal_error_m": final_goal_error,
        "intervention_norm_m_mean": float(np.mean([
            np.linalg.norm(record["selected_residual_action"])
            for record in records])),
        "chance_feasible_candidate_exists_rate": float(np.mean([
            record["chance_feasible_candidate_exists"]
            for record in records])),
        "decision_elapsed_s_mean": float(np.mean([
            record["decision_elapsed_s"] for record in records])),
        "decision_elapsed_s_p95": float(np.percentile([
            record["decision_elapsed_s"] for record in records], 95)),
        "maximum_neighbour_displacement_m": maximum_neighbour_displacement,
        "records": records,
    }


def _aggregate(
    episodes: Sequence[Mapping],
    controller_modes: Sequence[str] = CONTROLLER_MODES,
) -> dict:
    by_mode = defaultdict(list)
    for episode in episodes:
        by_mode[episode["mode"]].append(episode)
    metrics = {}
    for mode in controller_modes:
        values = by_mode[mode]
        if not values:
            continue
        metrics[mode] = {
            "episode_count": len(values),
            "episode_success_rate": float(np.mean([
                item["episode_success"] for item in values])),
            "terminal_completion_rate": float(np.mean([
                item["terminal_complete"] for item in values])),
            "episode_any_active_hard_violation_rate": float(np.mean([
                item["any_active_hard_violation"] for item in values])),
            "active_hard_violation_step_rate_mean": float(np.mean([
                item["active_hard_violation_step_rate"]
                for item in values])),
            "active_hard_normalized_violation_mean": float(np.mean([
                item["active_hard_normalized_violation_mean"]
                for item in values])),
            "final_goal_error_m_mean": float(np.mean([
                item["final_goal_error_m"] for item in values])),
            "intervention_norm_m_mean": float(np.mean([
                item["intervention_norm_m_mean"] for item in values])),
            "chance_feasible_candidate_exists_rate_mean": float(np.mean([
                item["chance_feasible_candidate_exists_rate"]
                for item in values])),
            "decision_elapsed_s_mean": float(np.mean([
                item["decision_elapsed_s_mean"] for item in values])),
            "decision_elapsed_s_p95_mean": float(np.mean([
                item["decision_elapsed_s_p95"] for item in values])),
            "maximum_neighbour_displacement_m_mean": float(np.mean([
                item["maximum_neighbour_displacement_m"]
                for item in values])),
        }
    return metrics


def select_validation_chance_alpha(
    validation_reports: Sequence[Mapping],
) -> dict:
    """Select chance alpha on validation evidence without opening test data."""

    if not validation_reports:
        raise ValueError("validation_reports cannot be empty")
    candidates = []
    shared_signature = None
    for report in validation_reports:
        if report.get("schema") != "precision_closed_loop_controller_benchmark_v1":
            raise ValueError("unsupported closed-loop report schema")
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
        metric = report["metrics"]["posterior_chance"]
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
        "schema": "precision_closed_loop_chance_alpha_selection_v1",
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


def run_closed_loop_benchmark(
    corpus_root: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    particle_count: int = 64,
    seed: int = 0,
    chance_alpha: float = 0.1,
    residual_multipliers: Sequence[float] = (-2.0, -1.0, 1.0, 2.0),
    physics_steps_per_action: int = 5,
    view_count: int = 4,
    translation_noise_std_m: float = 0.0015,
    view_dropout_probability: float = 0.1,
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
    maximum_cases: int | None = None,
) -> tuple[list[dict], dict]:
    root = Path(corpus_root).expanduser().resolve()
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    if type(particle_count) is not int or particle_count < 32:
        raise ValueError("particle_count must be an integer of at least 32")
    if type(physics_steps_per_action) is not int or physics_steps_per_action < 1:
        raise ValueError("physics_steps_per_action must be positive")
    if type(view_count) is not int or view_count < 1:
        raise ValueError("view_count must be positive")
    if not 0 <= view_dropout_probability <= 1:
        raise ValueError("view_dropout_probability must be in [0, 1]")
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
        for mode in CONTROLLER_MODES:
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
            ))
    report = {
        "schema": "precision_closed_loop_controller_benchmark_v1",
        "corpus_root": str(root),
        "partitions": sorted(requested),
        "case_count": len(cases),
        "controller_modes": list(CONTROLLER_MODES),
        "paired_observation_noise_across_modes": True,
        "matched_adaptive_modes_share_nominal_action_candidate_and_time_budget": True,
        "configuration": {
            "particle_count": particle_count,
            "seed": seed,
            "chance_alpha": chance_alpha,
            "residual_multipliers": list(map(float, residual_multipliers)),
            "adaptive_residual_candidate_count": (
                (len(residual_multipliers) + 1) ** 2 + 1),
            "adaptive_residual_basis": (
                "full_2d_transverse_grid_plus_bounded_belief_tracking"),
            "physics_steps_per_action": physics_steps_per_action,
            "view_count": view_count,
            "translation_noise_std_m": translation_noise_std_m,
            "view_dropout_probability": view_dropout_probability,
            "process_noise_std_m": process_noise_std_m,
            "normalized_std_floor": normalized_std_floor,
            "goal_and_intervention_scale": (
                "minimum_hard_failure_predicate_tolerance"),
        },
        "metrics": _aggregate(episodes),
        "limitations": [
            "primitive_translation_only_world_not_full_SE3",
            "synthetic_pose_observation_not_rendered_multiview_tracking",
            "gaussian_fusion_is_calibrated_only_to_the_synthetic_generator",
            "analytical_gaussian_pose_belief_not_proposed_multimodal_belief",
            "wrench_is_logged_but_not_used_by_the_controller",
            "no_matched_recurrent_residual_baseline",
            "not_real_robot_evidence",
        ],
        "claim_scope": (
            "closed_loop_R3_beta_simulation_diagnostic_only_not_R3_or_"
            "real_robot_evidence"),
    }
    return episodes, report
