"""Causal task-ID-free temporal posterior over contact transfer modes.

The model is deliberately narrower than the raw-history baseline.  It receives
only local interaction geometry, action/robot response, visibility and the
already-frozen contact posterior.  It outputs the explicit conditional modes
``contact_without_transfer`` and ``contact_with_transfer``; it never predicts
an action or consumes a task/case/stage/predicate identifier.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .entity_motion_belief import (
    _initial_entity_position,
    _interaction_response_feature,
    _log_diagonal_gaussian,
    disturbance_entity_bindings,
    fuse_entity_se3,
)
from .point_state_baseline import _optional_translation_action


def temporal_mode_feature_names() -> tuple[str, ...]:
    return (
        "bound_contact_probability",
        "action_normal", "action_tangent_norm",
        "tracking_error_normal", "tracking_error_tangent_norm",
        "wrench_force_normal", "wrench_force_tangent_norm",
        "entity_visible",
        "visible_delta_normal", "visible_delta_tangent_norm",
        "entity_translation_std_norm", "payload_entity_distance",
    )


@dataclass(frozen=True)
class TemporalModeSequence:
    entity_id: str
    features: np.ndarray
    targets: np.ndarray | None = None
    target_mask: np.ndarray | None = None


def _bound_entities(
    program: Mapping,
    contact_beliefs: Sequence[Mapping[str, float]],
) -> tuple[str, ...]:
    identities = tuple(contact_beliefs[0]) if contact_beliefs else ()
    return tuple(sorted(set(
        disturbance_entity_bindings(program, identities).values())))


def build_temporal_mode_sequences(
    observation: Mapping,
    program: Mapping,
    scene,
    contact_beliefs: Sequence[Mapping[str, float]],
) -> list[TemporalModeSequence]:
    """Build deployment-visible causal features for every constrained entity."""

    samples = observation["samples"]
    if len(samples) != len(contact_beliefs):
        raise ValueError("observation/contact sequence length mismatch")
    output = []
    for entity_id in _bound_entities(program, contact_beliefs):
        estimated_entity = _initial_entity_position(scene, entity_id).copy()
        previous_payload = None
        previous_visible_entity = None
        previous_visible = False
        rows = []
        for sample, contact in zip(samples, contact_beliefs):
            action = _optional_translation_action(sample)
            action = np.zeros(3, dtype=np.float64) if action is None else action
            payload_measurement = fuse_entity_se3(
                sample.get("vision") or {}, "payload")
            entity_measurement = fuse_entity_se3(
                sample.get("vision") or {}, entity_id)
            payload_for_frame = previous_payload
            if payload_for_frame is None and payload_measurement is not None:
                payload_for_frame = payload_measurement[0][:3] - action
            if payload_for_frame is None:
                response = np.zeros(6, dtype=np.float64)
                normal = np.asarray([1.0, 0.0, 0.0])
            else:
                response, design = _interaction_response_feature(
                    sample, payload_for_frame, estimated_entity)
                normal_column = design[:, 0]
                normal_norm = float(np.linalg.norm(normal_column))
                if normal_norm > 1e-12:
                    normal = normal_column / normal_norm
                else:
                    direction = estimated_entity - payload_for_frame
                    direction_norm = float(np.linalg.norm(direction))
                    normal = (
                        direction / direction_norm if direction_norm > 1e-9
                        else np.asarray([1.0, 0.0, 0.0]))
            visible_delta_normal = 0.0
            visible_delta_tangent = 0.0
            measurement_std_norm = 0.0
            visible = entity_measurement is not None
            if entity_measurement is not None:
                measured = entity_measurement[0][:3]
                measurement_std_norm = float(np.linalg.norm(
                    np.sqrt(entity_measurement[1][:3])))
                if previous_visible and previous_visible_entity is not None:
                    delta = measured - previous_visible_entity
                    visible_delta_normal = float(delta @ normal)
                    visible_delta_tangent = float(np.linalg.norm(
                        delta - visible_delta_normal * normal))
                estimated_entity = measured.copy()
                previous_visible_entity = measured.copy()
            else:
                previous_visible_entity = None
            distance = (
                float(np.linalg.norm(estimated_entity - payload_for_frame))
                if payload_for_frame is not None else 0.0)
            rows.append(np.asarray([
                float(contact[entity_id]),
                *response.tolist(),
                float(visible),
                visible_delta_normal, visible_delta_tangent,
                measurement_std_norm, distance,
            ], dtype=np.float64))
            previous_visible = visible
            if payload_measurement is not None:
                previous_payload = payload_measurement[0][:3]
            elif previous_payload is not None:
                previous_payload = previous_payload + action
        features = np.stack(rows)
        if features.shape[1] != len(temporal_mode_feature_names()):
            raise AssertionError("temporal mode feature contract violated")
        output.append(TemporalModeSequence(
            entity_id=entity_id, features=features))
    return output


def attach_privileged_mode_targets(
    sequences: Sequence[TemporalModeSequence],
    observation: Mapping,
    labels: Sequence[Mapping],
    parameters: Mapping,
) -> list[TemporalModeSequence]:
    """Attach train-only soft mode targets inferred with exact entity motion."""

    if len(observation["samples"]) != len(labels):
        raise ValueError("observation/label length mismatch")
    prior_global = np.asarray(
        parameters["interaction_mode_prior"], dtype=np.float64)
    transition = np.asarray(
        parameters["interaction_mode_transition"], dtype=np.float64)
    response_mean = np.asarray(
        parameters["interaction_response_mean"], dtype=np.float64)
    response_variance = np.asarray(
        parameters["interaction_response_variance"], dtype=np.float64)
    gains = np.asarray(
        parameters["interaction_motion_gains"], dtype=np.float64)
    motion_variance = np.asarray(
        parameters["interaction_motion_variance_m2"], dtype=np.float64)
    result = []
    for sequence in sequences:
        previous_entity = None
        previous_payload = None
        previous_contact = False
        posterior = prior_global.copy()
        targets = np.tile(prior_global, (len(labels), 1))
        mask = np.zeros(len(labels), dtype=np.float64)
        for index, (sample, label) in enumerate(zip(
                observation["samples"], labels)):
            privileged = label.get("environment_entity_positions_m") or {}
            if sequence.entity_id not in privileged:
                raise ValueError(
                    "temporal mode teacher requires privileged train position")
            entity = np.asarray(privileged[sequence.entity_id], dtype=np.float64)
            payload = np.asarray(label["payload_position_m"], dtype=np.float64)
            in_contact = (
                label["native_contact"]["identity"] == sequence.entity_id)
            action = _optional_translation_action(sample)
            if (in_contact and previous_entity is not None and
                    previous_payload is not None and action is not None):
                response, design = _interaction_response_feature(
                    sample, previous_payload, previous_entity)
                delta = entity - previous_entity
                mode_prior = (
                    posterior @ transition if previous_contact else prior_global)
                log_probability = np.log(np.maximum(mode_prior, 1e-12))
                for mode in range(2):
                    predicted = design @ gains[mode]
                    log_probability[mode] += float(
                        _log_diagonal_gaussian(
                            response[None, :], response_mean[mode][None, :],
                            response_variance[mode][None, :])[0])
                    log_probability[mode] += float(
                        _log_diagonal_gaussian(
                            delta[None, :], predicted[None, :],
                            np.full((1, 3), motion_variance[mode]))[0])
                log_probability -= float(np.max(log_probability))
                posterior = np.exp(log_probability)
                posterior /= posterior.sum()
                targets[index] = posterior
                mask[index] = 1.0
            elif not in_contact:
                posterior = prior_global.copy()
            previous_entity = entity
            previous_payload = payload
            previous_contact = in_contact
        result.append(TemporalModeSequence(
            entity_id=sequence.entity_id,
            features=sequence.features,
            targets=targets,
            target_mask=mask))
    return result


def temporal_mode_model(torch, input_size: int, hidden_size: int):
    class TemporalInteractionMode(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(
                input_size=input_size, hidden_size=hidden_size,
                batch_first=True)
            self.head = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, hidden_size),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden_size, 2),
            )

        def forward(self, value):
            encoded, _ = self.gru(value)
            return self.head(encoded)

    return TemporalInteractionMode()


def train_temporal_mode_model(
    torch,
    sequences: Sequence[TemporalModeSequence],
    *,
    seed: int,
    hidden_size: int,
    epochs: int,
    learning_rate: float,
):
    if not sequences or any(
            sequence.targets is None or sequence.target_mask is None
            for sequence in sequences):
        raise ValueError("temporal mode training requires privileged targets")
    features = np.concatenate([sequence.features for sequence in sequences])
    feature_mean = features.mean(axis=0)
    feature_std = features.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    target_mass = np.sum(np.concatenate([
        sequence.targets[sequence.target_mask > 0]
        for sequence in sequences]), axis=0)
    if np.any(target_mass <= 0):
        raise ValueError("temporal mode teacher lacks one or more modes")
    class_weight = np.sqrt(target_mass.sum() / target_mass)
    class_weight /= class_weight.mean()

    torch.manual_seed(seed)
    model = temporal_mode_model(
        torch, len(temporal_mode_feature_names()), hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        total = torch.zeros((), dtype=torch.float32)
        count = 0
        for sequence in sequences:
            values = torch.as_tensor(
                (sequence.features - feature_mean) / feature_std,
                dtype=torch.float32).unsqueeze(0)
            logits = model(values)[0]
            target = torch.as_tensor(sequence.targets, dtype=torch.float32)
            mask = torch.as_tensor(
                sequence.target_mask, dtype=torch.float32)
            log_probability = torch.log_softmax(logits, dim=1)
            weight = torch.as_tensor(class_weight, dtype=torch.float32)
            row_loss = -torch.sum(target * log_probability * weight, dim=1)
            total = total + torch.sum(mask * row_loss) / mask.sum().clamp_min(1.0)
            count += 1
        loss = total / max(count, 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return model, feature_mean, feature_std, class_weight, losses


def predict_temporal_modes(
    torch,
    model,
    sequences: Sequence[TemporalModeSequence],
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
    sample_count: int,
) -> list[dict[str, list[float]]]:
    result: list[dict[str, list[float]]] = [dict() for _ in range(sample_count)]
    with torch.no_grad():
        for sequence in sequences:
            values = torch.as_tensor(
                (sequence.features - feature_mean) / feature_std,
                dtype=torch.float32).unsqueeze(0)
            probability = torch.softmax(model(values)[0], dim=1).cpu().numpy()
            for index, row in enumerate(probability):
                result[index][sequence.entity_id] = row.tolist()
    return result
