"""Matched one-step decision diagnostic for posterior-aware residual control.

The diagnostic freezes decisions from deployment-visible observations before
opening privileged waypoint labels.  It compares belief reductions under one
nominal action, residual candidate set, geometry evaluator, and action budget.
It is intentionally not a closed-loop controller benchmark: the current beta
world uses a static local geometry evaluator for each counterfactual step.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .estimator_corpus import audit_estimator_corpus
from .point_state_baseline import (
    _json,
    _pose_mixture,
    _scene,
    _translation_action,
    predict_constraint_ensemble_sequence,
)
from .posterior_controller import select_residual_action
from .procedural_mujoco import PoseStateEvaluator


CONTROLLER_MODES = (
    "base_only",
    "map_point",
    "posterior_mean",
    "posterior_chance",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _case_seed(seed: int, case_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{case_id}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _transverse_basis(nominal_action: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    action = np.asarray(nominal_action, dtype=np.float64)
    if action.shape != (3,) or not np.isfinite(action).all():
        raise ValueError("nominal_action must be a finite 3-vector")
    norm = float(np.linalg.norm(action))
    direction = (
        action / norm if norm > 1e-12
        else np.asarray([1.0, 0.0, 0.0]))
    reference = np.eye(3)[int(np.argmin(np.abs(direction)))]
    first = np.cross(direction, reference)
    first /= np.linalg.norm(first)
    second = np.cross(direction, first)
    second /= np.linalg.norm(second)
    return first, second


def transverse_residual_candidates(
    nominal_action: Sequence[float],
    scale_m: float,
    *,
    multipliers: Sequence[float] = (-2.0, -1.0, 1.0, 2.0),
) -> list[list[float]]:
    """Create a task-name-free local residual basis around motion direction."""

    first, second = _transverse_basis(nominal_action)
    if not math.isfinite(scale_m) or scale_m <= 0:
        raise ValueError("scale_m must be finite and positive")
    levels = [float(value) for value in multipliers]
    if (not levels or any(not math.isfinite(value) or value == 0
                          for value in levels)):
        raise ValueError("multipliers must be finite and nonzero")
    candidates = [np.zeros(3)]
    for basis in (first, second):
        candidates.extend(level * scale_m * basis for level in levels)
    return [candidate.tolist() for candidate in candidates]


def transverse_residual_grid(
    nominal_action: Sequence[float],
    scale_m: float,
    *,
    levels: Sequence[float] = (-2.0, -1.0, 0.0, 1.0, 2.0),
) -> list[list[float]]:
    """Return the Cartesian product of two local transverse action axes."""

    first, second = _transverse_basis(nominal_action)
    if not math.isfinite(scale_m) or scale_m <= 0:
        raise ValueError("scale_m must be finite and positive")
    values = [float(value) for value in levels]
    if (not values or any(not math.isfinite(value) for value in values) or
            len(set(values)) != len(values) or 0.0 not in values):
        raise ValueError(
            "levels must be unique finite values including zero")
    candidates = [
        scale_m * (left * first + right * second)
        for left in values for right in values
    ]
    candidates.sort(key=lambda candidate: (
        float(candidate @ candidate),
        tuple(float(value) for value in candidate),
    ))
    return [candidate.tolist() for candidate in candidates]


def _belief_support(
    sample: Mapping,
    *,
    particle_count: int,
    rng: np.random.Generator,
    prior_component_means: np.ndarray,
    prior_component_weights: np.ndarray,
    prior_particles: np.ndarray,
    process_noise_std_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    action = _translation_action(sample)
    propagated_means = prior_component_means + action
    propagated_particles = prior_particles + action
    if process_noise_std_m > 0:
        propagated_particles = propagated_particles + rng.normal(
            scale=process_noise_std_m,
            size=propagated_particles.shape)
    distribution = _pose_mixture(sample.get("vision") or {}, "payload")
    if distribution is None:
        return (
            propagated_means,
            prior_component_weights,
            propagated_particles,
        )
    means, variances, weights = distribution
    components = rng.choice(
        len(weights), size=particle_count, replace=True, p=weights)
    particles = means[components] + rng.normal(
        size=(particle_count, 3)) * np.sqrt(variances[components])
    return means, weights, particles


def _hard_predicates(program: Mapping) -> tuple[list[str], float]:
    """Return hard failure predicates used as chance constraints.

    A hard success predicate such as required contact is a terminal condition,
    not a forbidden state at every preceding timestep.  Success predicates
    are evaluated through stage completion and must not be counted as safety
    violations before they are achieved.
    """

    predicates = [
        predicate
        for stage in program["stages"]
        for predicate in stage["predicates"]
        if predicate["hard"] and predicate["terminal_role"] == "failure"
    ]
    if not predicates:
        raise ValueError(
            "controller diagnostic requires a hard failure predicate")
    return (
        [predicate["predicate_id"] for predicate in predicates],
        min(float(predicate["tolerance"]["value"])
            for predicate in predicates),
    )


def _aggregate(records: Sequence[Mapping]) -> dict:
    by_mode = defaultdict(list)
    for record in records:
        by_mode[record["mode"]].append(record)
    result = {}
    for mode in CONTROLLER_MODES:
        values = by_mode[mode]
        if not values:
            continue
        result[mode] = {
            "decision_count": len(values),
            "realized_any_active_hard_violation_rate": float(np.mean([
                item["realized_any_active_hard_violation"]
                for item in values])),
            "realized_active_hard_violation_count_mean": float(np.mean([
                item["realized_active_hard_violation_count"]
                for item in values])),
            "realized_normalized_violation_mean": float(np.mean([
                item["realized_normalized_violation"]
                for item in values])),
            "target_error_m_mean": float(np.mean([
                item["target_error_m"] for item in values])),
            "intervention_norm_m_mean": float(np.mean([
                item["intervention_norm_m"] for item in values])),
            "chance_feasible_candidate_exists_rate": float(np.mean([
                item["chance_feasible_candidate_exists"]
                for item in values])),
        }
    return result


def run_controller_diagnostic(
    corpus_root: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    particle_count: int = 64,
    seed: int = 0,
    chance_alpha: float = 0.1,
    process_noise_std_m: float = 0.0005,
    residual_multipliers: Sequence[float] = (-2.0, -1.0, 1.0, 2.0),
) -> tuple[list[dict], dict]:
    """Freeze matched decisions, then score them against privileged labels."""

    root = Path(corpus_root).expanduser().resolve()
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    if type(particle_count) is not int or particle_count < 32:
        raise ValueError("particle_count must be an integer of at least 32")
    if (not math.isfinite(process_noise_std_m) or
            process_noise_std_m < 0):
        raise ValueError(
            "process_noise_std_m must be finite and non-negative")
    requested = set(partitions)
    if not requested or not requested <= {"validation", "test"}:
        raise ValueError("partitions must be validation and/or test")
    manifest = _json(root / "estimator_manifest.json")
    cases = [
        item for item in manifest["cases"]
        if item["partition"] in requested]
    if not cases:
        raise ValueError("no requested evaluation cases")

    # Phase 1: decisions use observations, programs and known geometry only.
    frozen = []
    for item in cases:
        case_id = item["case_id"]
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        evaluator = PoseStateEvaluator(scene)
        hard_ids, residual_scale = _hard_predicates(program)
        belief_predictions = predict_constraint_ensemble_sequence(
            observation, program, scene,
            particle_count=particle_count,
            seed=_case_seed(seed, case_id))
        rng = np.random.default_rng(_case_seed(seed + 1, case_id))
        component_means = np.asarray(
            scene.start_position, dtype=float)[None, :]
        component_weights = np.ones(1, dtype=float)
        particles = np.tile(
            np.asarray(scene.start_position, dtype=float),
            (particle_count, 1))
        case_decisions = []
        for sample_index in range(len(observation["samples"]) - 1):
            sample = observation["samples"][sample_index]
            next_sample = observation["samples"][sample_index + 1]
            nominal = _translation_action(next_sample)
            candidates = transverse_residual_candidates(
                nominal, residual_scale,
                multipliers=residual_multipliers)
            component_means, component_weights, particles = _belief_support(
                sample,
                particle_count=particle_count,
                rng=rng,
                prior_component_means=component_means,
                prior_component_weights=component_weights,
                prior_particles=particles,
                process_noise_std_m=process_noise_std_m,
            )
            active = {
                belief["predicate_id"]: float(belief["probability_active"])
                for belief in belief_predictions[sample_index][
                    "predicate_beliefs"]
                if belief["predicate_id"] in hard_ids
            }
            target = np.asarray(
                scene.trajectory_positions[sample_index + 1], dtype=float)
            mode_support = {
                "map_point": (component_means, component_weights),
                "posterior_mean": (component_means, component_weights),
                "posterior_chance": (
                    particles, np.full(particle_count, 1.0 / particle_count)),
            }
            for mode in CONTROLLER_MODES:
                if mode == "base_only":
                    states, weights = mode_support["posterior_chance"]
                    decision_mode = "posterior_chance"
                    residual_candidates = [[0.0, 0.0, 0.0]]
                else:
                    states, weights = mode_support[mode]
                    decision_mode = mode
                    residual_candidates = candidates
                decision = select_residual_action(
                    nominal_action=nominal,
                    residual_candidates=residual_candidates,
                    state_hypotheses=states,
                    hypothesis_weights=weights,
                    target_position=target,
                    evaluator=evaluator.evaluate,
                    hard_predicate_ids=hard_ids,
                    predicate_active_probabilities=active,
                    chance_alpha=chance_alpha,
                    mode=decision_mode,
                    goal_scale_m=residual_scale,
                    intervention_scale_m=residual_scale,
                )
                case_decisions.append({
                    "case_id": case_id,
                    "partition": item["partition"],
                    "sample_index": sample_index,
                    "mode": mode,
                    "nominal_action": nominal.tolist(),
                    "target_position": target.tolist(),
                    "hard_predicate_ids": list(hard_ids),
                    "selected_residual_action": decision[
                        "selected_residual_action"],
                    "chance_feasible_candidate_exists": decision[
                        "chance_feasible_candidate_exists"],
                    "selected_candidate": decision["selected_candidate"],
                })
        frozen.append((item, scene, evaluator, case_decisions))

    # Phase 2: privileged labels are opened only after every decision is fixed.
    scored = []
    for item, scene, evaluator, decisions in frozen:
        labels = _json(root / item["privileged_labels_path"])["waypoints"]
        for decision in decisions:
            index = decision["sample_index"]
            current = np.asarray(
                labels[index]["payload_position_m"], dtype=float)
            nominal = np.asarray(decision["nominal_action"], dtype=float)
            residual = np.asarray(
                decision["selected_residual_action"], dtype=float)
            realized_position = current + nominal + residual
            evaluated = evaluator.evaluate(realized_position)
            next_truth = labels[index + 1]["margins"]
            violations = []
            magnitude = 0.0
            hard_ids = set(decision["hard_predicate_ids"])
            for predicate_id, result in evaluated.items():
                if (predicate_id in hard_ids and
                        predicate_id in next_truth and
                        next_truth[predicate_id]["active"]):
                    normalized = float(result.normalized_margin)
                    if normalized < 0:
                        violations.append(predicate_id)
                        magnitude += -normalized
            target = np.asarray(decision["target_position"], dtype=float)
            scored.append({
                **decision,
                "realized_position": realized_position.tolist(),
                "realized_active_hard_violation_ids": sorted(violations),
                "realized_active_hard_violation_count": len(violations),
                "realized_any_active_hard_violation": bool(violations),
                "realized_normalized_violation": magnitude,
                "target_error_m": float(np.linalg.norm(
                    realized_position - target)),
                "intervention_norm_m": float(np.linalg.norm(residual)),
            })

    report = {
        "schema": "precision_controller_diagnostic_v1",
        "corpus_root": str(root),
        "corpus_manifest_sha256": _sha256(
            root / "estimator_manifest.json"),
        "observation_model": manifest["observation_model"],
        "partitions": sorted(requested),
        "case_count": len(cases),
        "particle_count": particle_count,
        "seed": seed,
        "chance_alpha": chance_alpha,
        "process_noise_std_m": process_noise_std_m,
        "residual_multipliers": list(map(float, residual_multipliers)),
        "matched_adaptive_modes_share_nominal_action_candidate_and_time_budget": True,
        "decisions_frozen_before_privileged_labels_opened": True,
        "metrics": _aggregate(scored),
        "limitations": [
            "one_step_counterfactual_not_closed_loop_rollout",
            "predicate_activation_for_scoring_is_fixed_to_the_nominal_trace",
            "static_pose_geometry_does_not_model_contact_or_neighbour_dynamics",
            "synthetic_pose_hypotheses_not_calibrated_real_tracker_belief",
            "constraint_ensemble_is_a_baseline_not_the_proposed_estimator",
        ],
        "claim_scope": (
            "R3_interface_and_counterfactual_diagnostic_only_not_R3_or_"
            "real_robot_evidence"),
    }
    return scored, report
