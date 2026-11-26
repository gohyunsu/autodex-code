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
    if transition_model not in {"action_vector", "contact_normal"}:
        raise ValueError(
            "transition_model must be action_vector or contact_normal")
    numerator = 0.0
    denominator = 0.0
    contact_residuals = []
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
                    feature = _contact_motion_feature(
                        action, previous_payload, previous, transition_model)
                    in_contact = (
                        label["native_contact"]["identity"] == entity_id)
                    if (in_contact and feature is not None and
                            float(feature @ feature) > 1e-12):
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
    if contact_transitions == 0 or denominator <= 0:
        raise ValueError(
            "training observations lack visible bound-entity contact motion")
    gain = numerator / denominator

    # Revisit sequences with the frozen gain to estimate process residuals.
    for program, observation, labels in training_sequences:
        bindings = disturbance_entity_bindings(program, contact_identities)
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
                if previous is not None and action is not None and (
                        label["native_contact"]["identity"] == entity_id):
                    feature = _contact_motion_feature(
                        action, previous_payload, previous, transition_model)
                    if feature is not None:
                        contact_residuals.append(
                            current - previous - gain * feature)
                previous = current
                previous_payload = (
                    None if payload_measurement is None
                    else payload_measurement[0][:3])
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
    radial_mean = math.sqrt(max(
        float(mean @ mean + np.sum(covariance_diagonal)), 0.0))
    norm = float(np.linalg.norm(mean))
    if norm > 1e-9:
        direction = mean / norm
        radial_variance = float(direction @ (covariance_diagonal * direction))
    else:
        radial_variance = float(np.max(covariance_diagonal))
    radial_std = math.sqrt(max(radial_variance, 1e-12))
    z = (threshold - radial_mean) / radial_std
    probability = 0.5 * math.erfc(z / math.sqrt(2.0))
    return probability, threshold - radial_mean, radial_std


def predict_entity_motion_sequence(
    observation: Mapping,
    program: Mapping,
    scene,
    contact_beliefs: Sequence[Mapping[str, float]],
    parameters: Mapping,
) -> list[dict]:
    """Filter continuous relative entity motion under uncertain contact."""

    samples = observation["samples"]
    if len(samples) != len(contact_beliefs):
        raise ValueError("observation/contact sequence length mismatch")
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
        }
        for entity_id in sorted(set(bindings.values()))}
    output = []
    previous_payload_position = None
    for sample, contact in zip(samples, contact_beliefs):
        action = _optional_translation_action(sample)
        action = np.zeros(3) if action is None else action
        payload_measurement = fuse_entity_se3(
            sample.get("vision") or {}, "payload")
        beliefs = {}
        for predicate_id, entity_id in bindings.items():
            state = entity_states[entity_id]
            probability_contact = float(contact[entity_id])
            feature = _contact_motion_feature(
                action,
                previous_payload_position,
                state["reference"] + state["mean"][:3],
                transition_model)
            feature = np.zeros(3) if feature is None else feature
            predicted_motion = (
                probability_contact * gain * feature
                if use_contact_transition else np.zeros(3))
            state["mean"][:3] += predicted_motion
            state["covariance"][:3] += free_variance
            if use_contact_transition:
                state["covariance"][:3] += (
                    probability_contact * contact_variance +
                    probability_contact * (1.0 - probability_contact) *
                    (gain * feature) ** 2)
            state["covariance"][3:] += rotation_variance

            measurement = fuse_entity_se3(
                sample.get("vision") or {}, entity_id)
            if not use_pose_measurements:
                measurement = None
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
            }
        output.append(beliefs)
        if payload_measurement is not None:
            previous_payload_position = payload_measurement[0][:3]
        elif previous_payload_position is not None:
            previous_payload_position = previous_payload_position + action
    return output
