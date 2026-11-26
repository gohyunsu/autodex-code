"""Continuous task-ID-free belief over constraint-relevant entity motion.

This diagnostic tracks a relative six-dimensional pose state for every entity
bound by a disturbance-budget predicate.  Multi-view pose hypotheses update
the state when visible.  During occlusion, posterior contact with that entity
drives a learned shared translation transition while uncertainty grows.

The current procedural corpus excites translation only; rotational state is
kept in the interface and covariance but is not yet physically identified.
This module is therefore an R2 diagnostic, not real SE(3) evidence.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .point_state_baseline import _optional_translation_action
from .program import validate_program


# Deterministic Gaussian quadrature is used instead of treating
# ``sqrt(E[||x||^2])`` as a measured displacement.  The latter confounds
# posterior uncertainty with physical motion and becomes systematically
# false-alarming during visual occlusion.  Ten nodes per dimension are enough
# for smooth radial moments.  The discontinuous threshold event uses 24 nodes
# in two dimensions and evaluates the remaining one-dimensional Gaussian tail
# analytically.
_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(10)
_GH_WEIGHTS = _GH_WEIGHTS / math.sqrt(math.pi)
_GH_X, _GH_Y, _GH_Z = np.meshgrid(
    _GH_NODES, _GH_NODES, _GH_NODES, indexing="ij")
_GH_3D_STANDARD = math.sqrt(2.0) * np.stack(
    (_GH_X.ravel(), _GH_Y.ravel(), _GH_Z.ravel()), axis=1)
_GH_WX, _GH_WY, _GH_WZ = np.meshgrid(
    _GH_WEIGHTS, _GH_WEIGHTS, _GH_WEIGHTS, indexing="ij")
_GH_3D_WEIGHTS = (_GH_WX * _GH_WY * _GH_WZ).ravel()
_GH_TAIL_NODES, _GH_TAIL_WEIGHTS = np.polynomial.hermite.hermgauss(24)
_GH_TAIL_WEIGHTS = _GH_TAIL_WEIGHTS / math.sqrt(math.pi)
_GH_2D_X, _GH_2D_Y = np.meshgrid(
    _GH_TAIL_NODES, _GH_TAIL_NODES, indexing="ij")
_GH_2D_STANDARD = math.sqrt(2.0) * np.stack(
    (_GH_2D_X.ravel(), _GH_2D_Y.ravel()), axis=1)
_GH_2D_WX, _GH_2D_WY = np.meshgrid(
    _GH_TAIL_WEIGHTS, _GH_TAIL_WEIGHTS, indexing="ij")
_GH_2D_WEIGHTS = (_GH_2D_WX * _GH_2D_WY).ravel()


def _rotation_vector(quaternion_wxyz: Sequence[float]) -> np.ndarray:
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("quaternion must be a finite wxyz vector")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 0:
        raise ValueError("quaternion cannot be zero")
    quaternion /= norm
    if quaternion[0] < 0:
        quaternion = -quaternion
    vector_norm = float(np.linalg.norm(quaternion[1:]))
    if vector_norm <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vector_norm, float(quaternion[0]))
    return quaternion[1:] / vector_norm * angle


def fuse_entity_se3(
    vision: Mapping,
    entity_id: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Moment-match multi-source SE(3) hypotheses in a local tangent chart."""

    records = [
        item for item in vision.get("entity_hypotheses", [])
        if item.get("entity_id") == entity_id]
    if not records:
        return None
    hypotheses = records[0]["hypotheses"]
    if any(item.get("covariance_diagonal") is None for item in hypotheses):
        raise ValueError(
            "continuous entity belief requires calibrated pose covariance")
    weights = np.asarray(
        [float(item["weight"]) for item in hypotheses], dtype=np.float64)
    weights /= weights.sum()
    values = np.asarray([
        [*map(float, item["translation_m"]),
         *_rotation_vector(item["quaternion_wxyz"])]
        for item in hypotheses], dtype=np.float64)
    within = np.asarray([
        item["covariance_diagonal"] for item in hypotheses], dtype=np.float64)
    mean = np.sum(weights[:, None] * values, axis=0)
    covariance_diagonal = np.sum(
        weights[:, None] * (within + (values - mean) ** 2), axis=0)
    return mean, covariance_diagonal


def disturbance_entity_bindings(
    program: Mapping,
    contact_identities: Sequence[str],
) -> dict[str, str]:
    """Bind each disturbance predicate to one non-manipulated contact entity."""

    validate_program(program)
    manipulated = {
        entity["entity_id"] for entity in program["entities"]
        if entity["role"] == "manipulated"}
    support = set(contact_identities) - {"none"}
    result = {}
    for stage in program["stages"]:
        for predicate in stage["predicates"]:
            if predicate["type"] != "disturbance_budget":
                continue
            candidates = [
                entity for entity in predicate["entities"]
                if entity not in manipulated and entity in support]
            if len(candidates) != 1:
                raise ValueError(
                    f"disturbance predicate {predicate['predicate_id']} "
                    "must bind one contact candidate")
            result[predicate["predicate_id"]] = candidates[0]
    return result


def _contact_motion_feature(
    action: np.ndarray,
    payload_position: np.ndarray | None,
    entity_position: np.ndarray | None,
    transition_model: str,
) -> np.ndarray | None:
    """Return the task-free action component that can move a contact entity."""

    if transition_model == "action_vector":
        return action
    if transition_model != "contact_normal":
        raise ValueError(
            "entity transition model must be action_vector or contact_normal")
    if payload_position is None or entity_position is None:
        return None
    direction = entity_position - payload_position
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        return None
    normal = direction / norm
    closing = max(float(action @ normal), 0.0)
    return closing * normal


def response_motion_feature_names() -> tuple[str, ...]:
    return (
        "action_x", "action_y", "action_z",
        "tracking_error_x", "tracking_error_y", "tracking_error_z",
        "wrench_force_x", "wrench_force_y", "wrench_force_z",
    )


def interaction_response_feature_names() -> tuple[str, ...]:
    """Rotation-invariant action/response features for a local contact pair."""

    return (
        "action_normal", "action_tangent_norm",
        "tracking_error_normal", "tracking_error_tangent_norm",
        "wrench_force_normal", "wrench_force_tangent_norm",
    )


def _interaction_frame(
    action: np.ndarray,
    payload_position: np.ndarray,
    entity_position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return local normal and a two-gain translation design matrix."""

    direction = np.asarray(entity_position) - np.asarray(payload_position)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        raise ValueError("interaction frame requires separated entities")
    normal = direction / norm
    normal_action = max(float(action @ normal), 0.0)
    tangent_action = action - float(action @ normal) * normal
    return normal, np.stack((normal_action * normal, tangent_action), axis=1)


def _interaction_response_feature(
    sample: Mapping,
    payload_position: np.ndarray,
    entity_position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return local response evidence and the matching motion design matrix."""

    action = _optional_translation_action(sample)
    action = np.zeros(3, dtype=np.float64) if action is None else action
    normal, design = _interaction_frame(
        action, payload_position, entity_position)
    raw = _response_motion_feature(sample)
    tracking = raw[3:6]
    force = raw[6:9]

    def components(vector: np.ndarray) -> tuple[float, float]:
        value_normal = float(vector @ normal)
        tangent = vector - value_normal * normal
        return value_normal, float(np.linalg.norm(tangent))

    action_normal = float(action @ normal)
    action_tangent = action - action_normal * normal
    tracking_normal, tracking_tangent = components(tracking)
    force_normal, force_tangent = components(force)
    return np.asarray([
        action_normal, float(np.linalg.norm(action_tangent)),
        tracking_normal, tracking_tangent,
        force_normal, force_tangent,
    ], dtype=np.float64), design


def _log_diagonal_gaussian(
    values: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
) -> np.ndarray:
    """Evaluate rows of ``values`` under one or more diagonal Gaussians."""

    return -0.5 * np.sum(
        np.log(2.0 * math.pi * variance)
        + (values - mean) ** 2 / variance,
        axis=-1)


def _fit_interaction_mixture(
    training_sequences: Sequence[
        tuple[Mapping, Mapping, Sequence[Mapping]]],
    *,
    contact_identities: Sequence[str],
    variance_floor_m2: float,
) -> dict:
    """Fit contact-with/without-transfer modes from privileged train motion.

    The component split is latent: no displacement threshold or task label is
    supplied.  Exact entity positions are read only from the privileged train
    label stream, while runtime mode inference uses action and robot-response
    evidence plus consecutive visible motion when available.
    """

    records = []
    free_residuals = []
    for sequence_index, (program, observation, labels) in enumerate(
            training_sequences):
        bindings = disturbance_entity_bindings(program, contact_identities)
        if len(observation["samples"]) != len(labels):
            raise ValueError("training observation/label length mismatch")
        for entity_id in sorted(set(bindings.values())):
            previous_entity = None
            previous_payload = None
            previous_contact = False
            for sample_index, (sample, label) in enumerate(zip(
                    observation["samples"], labels)):
                privileged = label.get("environment_entity_positions_m") or {}
                if entity_id not in privileged:
                    raise ValueError(
                        "interaction_mixture requires privileged train-only "
                        f"position for {entity_id}")
                entity = np.asarray(privileged[entity_id], dtype=np.float64)
                payload = np.asarray(
                    label["payload_position_m"], dtype=np.float64)
                action = _optional_translation_action(sample)
                in_contact = (
                    label["native_contact"]["identity"] == entity_id)
                if (previous_entity is not None and previous_payload is not None
                        and action is not None):
                    delta = entity - previous_entity
                    if in_contact:
                        response, design = _interaction_response_feature(
                            sample, previous_payload, previous_entity)
                        records.append({
                            "sequence_index": sequence_index,
                            "entity_id": entity_id,
                            "sample_index": sample_index,
                            "previous_contact": previous_contact,
                            "response": response,
                            "design": design,
                            "delta": delta,
                        })
                    else:
                        free_residuals.append(delta)
                previous_entity = entity
                previous_payload = payload
                previous_contact = in_contact

    if len(records) < 4:
        raise ValueError(
            "interaction_mixture needs at least four contact transitions")
    responses = np.asarray([row["response"] for row in records])
    deltas = np.asarray([row["delta"] for row in records])
    designs = np.asarray([row["design"] for row in records])
    motion_norm = np.linalg.norm(deltas, axis=1)

    # Deterministic rank initialization avoids assigning a physical motion
    # threshold.  EM is free to move the boundary, and components are ordered
    # only after fitting by expected transfer magnitude.
    order = np.argsort(motion_norm, kind="stable")
    responsibilities = np.full((len(records), 2), 0.1, dtype=np.float64)
    responsibilities[order[:len(order) // 2], 0] = 0.9
    responsibilities[order[:len(order) // 2], 1] = 0.1
    responsibilities[order[len(order) // 2:], 0] = 0.1
    responsibilities[order[len(order) // 2:], 1] = 0.9

    ridge = np.eye(2, dtype=np.float64) * 1e-8
    for _ in range(100):
        priors = np.maximum(responsibilities.mean(axis=0), 1e-6)
        priors /= priors.sum()
        gains = np.zeros((2, 2), dtype=np.float64)
        motion_variance = np.zeros(2, dtype=np.float64)
        response_mean = np.zeros((2, responses.shape[1]), dtype=np.float64)
        response_variance = np.zeros_like(response_mean)
        for mode in range(2):
            weights = responsibilities[:, mode]
            weight_sum = max(float(weights.sum()), 1e-9)
            normal = ridge.copy()
            target = np.zeros(2, dtype=np.float64)
            for weight, design, delta in zip(weights, designs, deltas):
                normal += weight * design.T @ design
                target += weight * design.T @ delta
            gains[mode] = np.linalg.solve(normal, target)
            predicted = np.einsum("nij,j->ni", designs, gains[mode])
            residual = deltas - predicted
            motion_variance[mode] = max(
                float(np.sum(weights[:, None] * residual ** 2)
                      / (3.0 * weight_sum)), variance_floor_m2)
            response_mean[mode] = np.sum(
                weights[:, None] * responses, axis=0) / weight_sum
            response_variance[mode] = np.maximum(
                np.sum(weights[:, None] * (
                    responses - response_mean[mode]) ** 2, axis=0)
                / weight_sum, 1e-8)

        log_responsibilities = np.empty_like(responsibilities)
        for mode in range(2):
            predicted = np.einsum("nij,j->ni", designs, gains[mode])
            motion_log = _log_diagonal_gaussian(
                deltas, predicted,
                np.full_like(deltas, motion_variance[mode]))
            response_log = _log_diagonal_gaussian(
                responses, response_mean[mode], response_variance[mode])
            log_responsibilities[:, mode] = (
                math.log(float(priors[mode])) + motion_log + response_log)
        log_responsibilities -= np.max(
            log_responsibilities, axis=1, keepdims=True)
        updated = np.exp(log_responsibilities)
        updated /= updated.sum(axis=1, keepdims=True)
        if float(np.max(np.abs(updated - responsibilities))) < 1e-7:
            responsibilities = updated
            break
        responsibilities = updated

    expected_transfer = np.asarray([
        np.mean(np.linalg.norm(
            np.einsum("nij,j->ni", designs, gains[mode]), axis=1))
        for mode in range(2)])
    component_order = np.argsort(expected_transfer)
    responsibilities = responsibilities[:, component_order]
    priors = priors[component_order]
    priors /= priors.sum()
    gains = gains[component_order]
    motion_variance = motion_variance[component_order]
    response_mean = response_mean[component_order]
    response_variance = response_variance[component_order]

    transition_counts = np.ones((2, 2), dtype=np.float64)
    by_key = {
        (row["sequence_index"], row["entity_id"], row["sample_index"]): index
        for index, row in enumerate(records)}
    for index, row in enumerate(records):
        if not row["previous_contact"]:
            continue
        previous_index = by_key.get((
            row["sequence_index"], row["entity_id"],
            row["sample_index"] - 1))
        if previous_index is not None:
            transition_counts += np.outer(
                responsibilities[previous_index], responsibilities[index])
    transition = transition_counts / transition_counts.sum(
        axis=1, keepdims=True)
    free_variance = max(
        float(np.mean(np.asarray(free_residuals) ** 2))
        if free_residuals else variance_floor_m2,
        variance_floor_m2)
    hard_assignments = np.argmax(responsibilities, axis=1)
    return {
        "schema": "precision_interaction_mode_entity_motion_v1",
        "contact_action_translation_gain": 0.0,
        "transition_model": "interaction_mixture",
        "interaction_mode_names": [
            "contact_without_transfer", "contact_with_transfer"],
        "interaction_mode_prior": priors.tolist(),
        "interaction_mode_transition": transition.tolist(),
        "interaction_response_feature_names": list(
            interaction_response_feature_names()),
        "interaction_response_mean": response_mean.tolist(),
        "interaction_response_variance": response_variance.tolist(),
        "interaction_motion_gains": gains.tolist(),
        "interaction_motion_variance_m2": motion_variance.tolist(),
        "contact_process_variance_m2": float(
            np.sum(priors * motion_variance)),
        "free_process_variance_m2": free_variance,
        "rotation_process_variance_rad2": 1e-6,
        "use_contact_transition": True,
        "use_pose_measurements": True,
        "training_contact_transitions": len(records),
        "training_free_transitions": len(free_residuals),
        "training_mode_hard_counts": [
            int(np.count_nonzero(hard_assignments == mode))
            for mode in range(2)],
        "task_case_stage_or_predicate_ids_as_features": False,
        "privileged_positions_used_for_train_targets_only": True,
    }


def _response_motion_feature(sample: Mapping) -> np.ndarray:
    """Return deployment-visible action and robot-response evidence.

    The procedural sensor trace declares tracking error and wrench in the same
    world frame as the Cartesian action.  A real adapter must make that frame
    contract explicit before reusing this diagnostic.
    """

    action = _optional_translation_action(sample)
    action = np.zeros(3) if action is None else action
    proprioception = sample.get("proprioception") or {}
    tracking_raw = proprioception.get("tracking_error")
    tracking = np.zeros(3, dtype=np.float64)
    if tracking_raw is not None:
        values = np.asarray(tracking_raw, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("tracking error must be a finite vector")
        tracking[:min(3, len(values))] = values[:3]
    wrench_raw = proprioception.get("wrench")
    force = np.zeros(3, dtype=np.float64)
    if wrench_raw is not None:
        values = np.asarray(wrench_raw, dtype=np.float64)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("wrench must be a finite six-vector")
        force = values[:3]
    return np.concatenate((action, tracking, force))


def fit_contact_entity_motion(
    training_sequences: Sequence[
        tuple[Mapping, Mapping, Sequence[Mapping]]],
    *,
    contact_identities: Sequence[str],
    variance_floor_m2: float = 1e-8,
    transition_model: str = "action_vector",
) -> dict:
    """Fit one shared contact-action translation factor from train only."""

    if not training_sequences:
        raise ValueError("training sequences cannot be empty")
    if not math.isfinite(variance_floor_m2) or variance_floor_m2 <= 0:
        raise ValueError("variance_floor_m2 must be finite and positive")
    if transition_model not in {
            "action_vector", "contact_normal", "response_linear",
            "interaction_mixture"}:
        raise ValueError(
            "transition_model must be action_vector, contact_normal or "
            "response_linear or interaction_mixture")
    if transition_model == "interaction_mixture":
        return _fit_interaction_mixture(
            training_sequences,
            contact_identities=contact_identities,
            variance_floor_m2=variance_floor_m2)
    numerator = 0.0
    denominator = 0.0
    contact_features = []
    contact_targets = []
    free_residuals = []
    contact_transitions = 0
    free_transitions = 0
    for program, observation, labels in training_sequences:
        bindings = disturbance_entity_bindings(program, contact_identities)
        if len(observation["samples"]) != len(labels):
            raise ValueError("training observation/label length mismatch")
        for entity_id in sorted(set(bindings.values())):
            previous = None
            previous_payload = None
            for sample, label in zip(observation["samples"], labels):
                measurement = fuse_entity_se3(
                    sample.get("vision") or {}, entity_id)
                payload_measurement = fuse_entity_se3(
                    sample.get("vision") or {}, "payload")
                action = _optional_translation_action(sample)
                if measurement is None:
                    previous = None
                    previous_payload = (
                        None if payload_measurement is None
                        else payload_measurement[0][:3])
                    continue
                current = measurement[0][:3]
                if previous is not None and action is not None:
                    delta = current - previous
                    in_contact = (
                        label["native_contact"]["identity"] == entity_id)
                    if in_contact:
                        feature = (
                            _response_motion_feature(sample)
                            if transition_model == "response_linear" else
                            _contact_motion_feature(
                                action, previous_payload, previous,
                                transition_model))
                        if (feature is not None and
                                (transition_model == "response_linear" or
                                 float(feature @ feature) > 1e-12)):
                            contact_features.append(feature)
                            contact_targets.append(delta)
                            if transition_model != "response_linear":
                                numerator += float(delta @ feature)
                                denominator += float(feature @ feature)
                            contact_transitions += 1
                    elif not in_contact:
                        free_residuals.append(delta)
                        free_transitions += 1
                previous = current
                previous_payload = (
                    None if payload_measurement is None
                    else payload_measurement[0][:3])
    if contact_transitions == 0 or (
            transition_model != "response_linear" and denominator <= 0):
        raise ValueError(
            "training observations lack visible bound-entity contact motion")
    if transition_model == "response_linear":
        feature_values = np.asarray(contact_features, dtype=np.float64)
        target_values = np.asarray(contact_targets, dtype=np.float64)
        feature_mean = feature_values.mean(axis=0)
        feature_std = feature_values.std(axis=0)
        feature_std[feature_std < 1e-8] = 1.0
        normalized = (feature_values - feature_mean) / feature_std
        design = np.concatenate(
            (normalized, np.ones((len(normalized), 1))), axis=1)
        regularizer = np.eye(design.shape[1], dtype=np.float64) * 1e-3
        regularizer[-1, -1] = 0.0
        weights = np.linalg.solve(
            design.T @ design + regularizer,
            design.T @ target_values)
        predictions = design @ weights
        contact_residuals = target_values - predictions
        gain = 0.0
    else:
        gain = numerator / denominator
        feature_mean = None
        feature_std = None
        weights = None
        contact_residuals = np.asarray([
            target - gain * feature
            for feature, target in zip(contact_features, contact_targets)],
            dtype=np.float64)
    contact_variance = max(
        float(np.mean(np.asarray(contact_residuals) ** 2)),
        variance_floor_m2)
    free_variance = max(
        float(np.mean(np.asarray(free_residuals) ** 2)),
        variance_floor_m2)
    return {
        "schema": "precision_shared_contact_entity_motion_v1",
        "contact_action_translation_gain": float(gain),
        "transition_model": transition_model,
        "response_feature_names": (
            list(response_motion_feature_names())
            if transition_model == "response_linear" else None),
        "response_feature_mean": (
            feature_mean.tolist() if feature_mean is not None else None),
        "response_feature_std": (
            feature_std.tolist() if feature_std is not None else None),
        "response_motion_weights": (
            weights.tolist() if weights is not None else None),
        "contact_process_variance_m2": contact_variance,
        "free_process_variance_m2": free_variance,
        "rotation_process_variance_rad2": 1e-6,
        "use_contact_transition": True,
        "use_pose_measurements": True,
        "training_contact_transitions": contact_transitions,
        "training_free_transitions": free_transitions,
        "task_case_stage_or_predicate_ids_as_features": False,
    }


def _initial_entity_position(scene, entity_id: str) -> np.ndarray:
    if entity_id == "movable_neighbour" and (
            scene.movable_neighbour_position is not None):
        return np.asarray(scene.movable_neighbour_position, dtype=np.float64)
    raise ValueError(
        f"procedural scene has no initial pose backend for {entity_id}")


def _probability_norm_exceeds(
    mean: np.ndarray,
    covariance_diagonal: np.ndarray,
    threshold: float,
) -> tuple[float, float, float]:
    mean = np.asarray(mean, dtype=np.float64)
    covariance_diagonal = np.asarray(
        covariance_diagonal, dtype=np.float64)
    if (mean.shape != (3,) or covariance_diagonal.shape != (3,) or
            not np.isfinite(mean).all() or
            not np.isfinite(covariance_diagonal).all() or
            np.any(covariance_diagonal < 0) or
            not math.isfinite(threshold) or threshold <= 0):
        raise ValueError("radial Gaussian inputs must be finite and valid")
    standard_deviation = np.sqrt(np.maximum(covariance_diagonal, 0.0))

    radial_samples = np.linalg.norm(
        mean[None, :] + _GH_3D_STANDARD * standard_deviation[None, :],
        axis=1)
    radial_mean = float(_GH_3D_WEIGHTS @ radial_samples)
    radial_second_moment = float(
        mean @ mean + np.sum(covariance_diagonal))
    radial_std = math.sqrt(max(
        radial_second_moment - radial_mean ** 2, 1e-12))

    # Condition on the two lowest-variance coordinates and evaluate the tail
    # of the highest-variance coordinate analytically.  This avoids sampling
    # noise and remains accurate when the posterior is strongly anisotropic.
    order = np.argsort(covariance_diagonal)
    integrated_axes = order[:2]
    conditional_axis = int(order[2])
    integrated = (
        mean[integrated_axes][None, :]
        + _GH_2D_STANDARD * standard_deviation[integrated_axes][None, :])
    remaining_squared = threshold ** 2 - np.sum(integrated ** 2, axis=1)
    conditional_mean = float(mean[conditional_axis])
    conditional_std = float(standard_deviation[conditional_axis])
    conditional_tail = np.empty(len(remaining_squared), dtype=np.float64)
    for index, value in enumerate(remaining_squared):
        if value <= 0:
            conditional_tail[index] = 1.0
            continue
        radius = math.sqrt(float(value))
        if conditional_std <= 1e-15:
            conditional_tail[index] = float(abs(conditional_mean) > radius)
            continue
        denominator = math.sqrt(2.0) * conditional_std
        conditional_tail[index] = 0.5 * (
            math.erfc((radius - conditional_mean) / denominator)
            + math.erfc((radius + conditional_mean) / denominator))
    probability = float(np.clip(
        _GH_2D_WEIGHTS @ conditional_tail, 0.0, 1.0))
    return probability, threshold - radial_mean, radial_std


def predict_entity_motion_sequence(
    observation: Mapping,
    program: Mapping,
    scene,
    contact_beliefs: Sequence[Mapping[str, float]],
    parameters: Mapping,
    *,
    interaction_mode_beliefs: Sequence[Mapping[str, Sequence[float]]] | None = None,
) -> list[dict]:
    """Filter continuous relative entity motion under uncertain contact."""

    samples = observation["samples"]
    if len(samples) != len(contact_beliefs):
        raise ValueError("observation/contact sequence length mismatch")
    if (interaction_mode_beliefs is not None and
            len(samples) != len(interaction_mode_beliefs)):
        raise ValueError("observation/interaction-mode sequence length mismatch")
    identities = tuple(contact_beliefs[0]) if contact_beliefs else ()
    bindings = disturbance_entity_bindings(program, identities)
    predicates = {
        predicate["predicate_id"]: predicate
        for stage in program["stages"]
        for predicate in stage["predicates"]}
    gain = float(parameters["contact_action_translation_gain"])
    contact_variance = float(parameters["contact_process_variance_m2"])
    free_variance = float(parameters["free_process_variance_m2"])
    rotation_variance = float(parameters["rotation_process_variance_rad2"])
    use_contact_transition = bool(
        parameters.get("use_contact_transition", True))
    use_pose_measurements = bool(
        parameters.get("use_pose_measurements", True))
    transition_model = str(
        parameters.get("transition_model", "action_vector"))
    entity_states = {
        entity_id: {
            "reference": _initial_entity_position(scene, entity_id),
            "mean": np.zeros(6, dtype=np.float64),
            "covariance": np.full(6, 1e-8, dtype=np.float64),
            **({
                "interaction_mode_probability": np.asarray(
                    parameters["interaction_mode_prior"], dtype=np.float64),
                "previous_visible_position": None,
                "previous_measurement_used": False,
            } if transition_model == "interaction_mixture" else {}),
        }
        for entity_id in sorted(set(bindings.values()))}
    output = []
    previous_payload_position = None
    mode_stream = (
        interaction_mode_beliefs
        if interaction_mode_beliefs is not None else
        [{} for _ in samples])
    for sample, contact, supplied_modes in zip(
            samples, contact_beliefs, mode_stream):
        action = _optional_translation_action(sample)
        action = np.zeros(3) if action is None else action
        payload_measurement = fuse_entity_se3(
            sample.get("vision") or {}, "payload")
        beliefs = {}
        for predicate_id, entity_id in bindings.items():
            state = entity_states[entity_id]
            probability_contact = float(contact[entity_id])
            measurement = fuse_entity_se3(
                sample.get("vision") or {}, entity_id)
            if not use_pose_measurements:
                measurement = None
            interaction_mode_probability = None
            interaction_mode_names = None
            interaction_mode_motion = None
            contact_variance_vector = np.full(3, contact_variance)
            if transition_model == "interaction_mixture":
                mode_prior_global = np.asarray(
                    parameters["interaction_mode_prior"], dtype=np.float64)
                mode_transition = np.asarray(
                    parameters["interaction_mode_transition"],
                    dtype=np.float64)
                response_mean = np.asarray(
                    parameters["interaction_response_mean"],
                    dtype=np.float64)
                response_variance = np.asarray(
                    parameters["interaction_response_variance"],
                    dtype=np.float64)
                motion_gains = np.asarray(
                    parameters["interaction_motion_gains"],
                    dtype=np.float64)
                motion_variance = np.asarray(
                    parameters["interaction_motion_variance_m2"],
                    dtype=np.float64)
                if (mode_prior_global.shape != (2,) or
                        mode_transition.shape != (2, 2) or
                        response_mean.shape[0] != 2 or
                        response_variance.shape != response_mean.shape or
                        motion_gains.shape != (2, 2) or
                        motion_variance.shape != (2,) or
                        np.any(response_variance <= 0) or
                        np.any(motion_variance <= 0)):
                    raise ValueError("invalid interaction mixture parameters")
                supplied_mode = supplied_modes.get(entity_id)
                if supplied_mode is not None:
                    supplied_mode = np.asarray(
                        supplied_mode, dtype=np.float64)
                    if (supplied_mode.shape != (2,) or
                            not np.isfinite(supplied_mode).all() or
                            np.any(supplied_mode < 0) or
                            supplied_mode.sum() <= 0):
                        raise ValueError(
                            "supplied interaction mode must be a probability pair")
                    mode_prior = supplied_mode / supplied_mode.sum()
                else:
                    propagated_mode = (
                        state["interaction_mode_probability"] @ mode_transition)
                    mode_prior = (
                        probability_contact * propagated_mode
                        + (1.0 - probability_contact) * mode_prior_global)
                    mode_prior /= mode_prior.sum()
                interaction_mode_motion = np.zeros((2, 3), dtype=np.float64)
                if previous_payload_position is not None:
                    response, design = _interaction_response_feature(
                        sample,
                        previous_payload_position,
                        state["reference"] + state["mean"][:3])
                    if response_mean.shape[1] != len(response):
                        raise ValueError(
                            "interaction response feature shape mismatch")
                    interaction_mode_motion = np.asarray([
                        design @ motion_gains[mode] for mode in range(2)])
                    if supplied_mode is None:
                        log_probability = np.log(np.maximum(mode_prior, 1e-12))
                        for mode in range(2):
                            log_probability[mode] += float(
                                _log_diagonal_gaussian(
                                    response[None, :],
                                    response_mean[mode][None, :],
                                    response_variance[mode][None, :])[0])
                        if (measurement is not None and
                                state["previous_measurement_used"] and
                                state["previous_visible_position"] is not None):
                            measured_delta = (
                                measurement[0][:3]
                                - state["previous_visible_position"])
                            for mode in range(2):
                                log_probability[mode] += float(
                                    _log_diagonal_gaussian(
                                        measured_delta[None, :],
                                        interaction_mode_motion[mode][None, :],
                                        np.full((1, 3),
                                                motion_variance[mode]))[0])
                        log_probability -= float(np.max(log_probability))
                        interaction_mode_probability = np.exp(log_probability)
                        interaction_mode_probability /= (
                            interaction_mode_probability.sum())
                    else:
                        interaction_mode_probability = mode_prior
                else:
                    interaction_mode_probability = mode_prior
                state["interaction_mode_probability"] = (
                    interaction_mode_probability)
                contact_motion = np.sum(
                    interaction_mode_probability[:, None]
                    * interaction_mode_motion, axis=0)
                contact_variance_vector = np.sum(
                    interaction_mode_probability[:, None] * (
                        motion_variance[:, None]
                        + (interaction_mode_motion - contact_motion) ** 2),
                    axis=0)
                interaction_mode_names = list(
                    parameters["interaction_mode_names"])
            elif transition_model == "response_linear":
                response = _response_motion_feature(sample)
                response_mean = np.asarray(
                    parameters["response_feature_mean"], dtype=np.float64)
                response_std = np.asarray(
                    parameters["response_feature_std"], dtype=np.float64)
                response_weights = np.asarray(
                    parameters["response_motion_weights"], dtype=np.float64)
                if (response_mean.shape != response.shape or
                        response_std.shape != response.shape or
                        response_weights.shape != (len(response) + 1, 3) or
                        np.any(response_std <= 0)):
                    raise ValueError("invalid response transition parameters")
                normalized = (response - response_mean) / response_std
                contact_motion = np.concatenate((normalized, [1.0])) @ (
                    response_weights)
            else:
                feature = _contact_motion_feature(
                    action,
                    previous_payload_position,
                    state["reference"] + state["mean"][:3],
                    transition_model)
                feature = np.zeros(3) if feature is None else feature
                contact_motion = gain * feature
            predicted_motion = (
                probability_contact * contact_motion
                if use_contact_transition else np.zeros(3))
            state["mean"][:3] += predicted_motion
            state["covariance"][:3] += free_variance
            if use_contact_transition:
                state["covariance"][:3] += (
                    probability_contact * contact_variance_vector +
                    probability_contact * (1.0 - probability_contact) *
                    contact_motion ** 2)
            state["covariance"][3:] += rotation_variance

            measurement_used = measurement is not None
            if measurement is not None:
                measured, measurement_covariance = measurement
                relative = measured.copy()
                relative[:3] -= state["reference"]
                denominator = state["covariance"] + measurement_covariance
                kalman_gain = np.divide(
                    state["covariance"], denominator,
                    out=np.zeros_like(denominator), where=denominator > 0)
                state["mean"] += kalman_gain * (relative - state["mean"])
                state["covariance"] *= 1.0 - kalman_gain
            if transition_model == "interaction_mixture":
                state["previous_measurement_used"] = measurement_used
                state["previous_visible_position"] = (
                    measurement[0][:3].copy()
                    if measurement is not None else None)

            tolerance = float(predicates[predicate_id]["tolerance"]["value"])
            probability, signed_margin, margin_std = _probability_norm_exceeds(
                state["mean"][:3], state["covariance"][:3], tolerance)
            beliefs[predicate_id] = {
                "entity_id": entity_id,
                "relative_twist_mean": state["mean"].tolist(),
                "relative_twist_covariance_diagonal":
                    state["covariance"].tolist(),
                "probability_violation": probability,
                "normalized_margin_mean": signed_margin / tolerance,
                "normalized_margin_std": max(margin_std / tolerance, 1e-6),
                "measurement_used": measurement_used,
                "bound_entity_contact_probability": probability_contact,
                **({
                    "interaction_mode_probabilities": {
                        name: float(value)
                        for name, value in zip(
                            interaction_mode_names,
                            interaction_mode_probability)
                    },
                    "conditional_contact_motion_mean_m":
                        contact_motion.tolist(),
                    "interaction_mode_posterior_source": (
                        "causal_temporal_model"
                        if supplied_mode is not None else
                        "analytical_response_mixture"),
                } if transition_model == "interaction_mixture" else {}),
            }
        output.append(beliefs)
        if payload_measurement is not None:
            previous_payload_position = payload_measurement[0][:3]
        elif previous_payload_position is not None:
            previous_payload_position = previous_payload_position + action
    return output
