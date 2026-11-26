"""Task-ID-free geometry-conditioned contact association baseline.

The baseline uses calibrated pose uncertainty, known geometry and the measured
payload wrench. It never receives native contact identity. It is deliberately
non-learned and provides the minimum comparison for any proposed multimodal
active-constraint belief.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .belief_metrics import validate_sample
from .estimator_corpus import audit_estimator_corpus, validate_observation_sequence
from .point_state_baseline import (
    _fuse_entity,
    _json,
    _optional_translation_action,
    _scene,
    predict_pose_gaussian_sequence,
)
from .procedural_mujoco import ContactDistanceEvaluator, ProceduralScene
from .program import validate_program


CONTACT_IDENTITIES = ("none", "goal", "boundary", "movable_neighbour")


def _softmax(scores: Mapping[str, float]) -> dict[str, float]:
    maximum = max(scores.values())
    weights = {
        key: math.exp(value - maximum) for key, value in scores.items()}
    total = sum(weights.values())
    return {key: weights[key] / total for key in sorted(weights)}


def predict_geometry_contact_sequence(
    observation: Mapping,
    program: Mapping,
    scene: ProceduralScene,
    *,
    process_noise_std_m: float = 0.0005,
) -> list[dict[str, float]]:
    """Associate observed contact with known geometry before label access."""

    if not math.isfinite(process_noise_std_m) or process_noise_std_m <= 0:
        raise ValueError("process_noise_std_m must be finite and positive")
    validate_program(program)
    validate_observation_sequence(observation, program)
    evaluator = ContactDistanceEvaluator(scene)
    payload_mean = np.asarray(scene.start_position, dtype=float)
    tolerances = [
        float(predicate["tolerance"]["value"])
        for stage in program["stages"]
        for predicate in stage["predicates"]
    ]
    payload_covariance = np.full(
        3, (2.0 * min(tolerances)) ** 2, dtype=float)
    process_variance = process_noise_std_m ** 2
    predictions = []
    for sample in observation["samples"]:
        measurement = _fuse_entity(sample.get("vision") or {}, "payload")
        action = _optional_translation_action(sample)
        if action is None:
            if measurement is None:
                raise ValueError(
                    "contact association is unidentifiable: the sample has "
                    "neither a Cartesian delta nor a payload pose")
            payload_mean, payload_covariance = measurement
        else:
            payload_mean = payload_mean + action
            payload_covariance = payload_covariance + process_variance
        if action is not None and measurement is not None:
            measured_mean, measured_covariance = measurement
            denominator = payload_covariance + measured_covariance
            gain = np.divide(
                payload_covariance, denominator,
                out=np.zeros_like(payload_covariance),
                where=denominator > 0)
            payload_mean = payload_mean + gain * (measured_mean - payload_mean)
            payload_covariance = (1.0 - gain) * payload_covariance
        proprioception = sample.get("proprioception")
        if proprioception is None or proprioception.get("wrench") is None:
            raise ValueError(
                "contact association baseline requires a measured wrench")
        wrench = np.asarray(proprioception["wrench"], dtype=float)
        if wrench.shape != (6,) or not np.isfinite(wrench).all():
            raise ValueError("contact association wrench must be a finite 6-vector")
        distances = evaluator.evaluate(payload_mean)
        sigma = max(
            math.sqrt(float(np.max(payload_covariance))),
            np.finfo(float).eps)
        # For a Gaussian pose belief, the squared positive separation in
        # standard-deviation units is the Laplace contact-likelihood score.
        # Penetrating candidates share the maximum score; no task name or
        # learned contact label is used.
        scores = {
            identity: -0.5 * (max(distance, 0.0) / sigma) ** 2
            for identity, distance in distances.items()}
        if float(np.linalg.norm(wrench[:3])) > 0.0:
            contact = _softmax(scores)
            predictions.append({
                identity: (0.0 if identity == "none" else contact[identity])
                for identity in CONTACT_IDENTITIES})
        else:
            # With no measured force, geometry still retains probability mass
            # near a candidate surface. This avoids treating absence of wrench
            # as proof of no contact under occlusion or sensor deadband.
            contact_mass = {
                identity: 0.5 * math.erfc(
                    distance / (sigma * math.sqrt(2.0)))
                for identity, distance in distances.items()}
            none_mass = math.prod(
                1.0 - probability
                for probability in contact_mass.values())
            total = none_mass + sum(contact_mass.values())
            predictions.append({
                identity: (
                    none_mass / total if identity == "none"
                    else contact_mass[identity] / total)
                for identity in CONTACT_IDENTITIES})
    return predictions


def export_geometry_contact_beliefs(
    corpus_root: Path,
    *,
    partitions: Sequence[str] = ("validation", "test"),
    process_noise_std_m: float = 0.0005,
    normalized_std_floor: float = 0.05,
) -> list[dict]:
    """Export Gaussian margin beliefs plus geometry contact association."""

    root = Path(corpus_root).expanduser().resolve()
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    requested = set(partitions)
    if not requested or not requested <= {"train", "validation", "test"}:
        raise ValueError("partitions must be drawn from train/validation/test")
    manifest = _json(root / "estimator_manifest.json")
    exported = []
    for item in manifest["cases"]:
        if item["partition"] not in requested:
            continue
        program = _json(root / item["program_path"])
        observation = _json(root / item["observation_path"])
        scene = _scene(_json(root / item["scene_path"]), program)
        predicate_predictions = predict_pose_gaussian_sequence(
            observation, program, scene,
            process_noise_std_m=process_noise_std_m,
            normalized_std_floor=normalized_std_floor)
        contact_predictions = predict_geometry_contact_sequence(
            observation, program, scene,
            process_noise_std_m=process_noise_std_m)
        if len(predicate_predictions) != len(contact_predictions):
            raise AssertionError("prediction streams differ in length")
        # Evaluation-only truth is opened after both prediction streams exist.
        labels = _json(root / item["privileged_labels_path"])
        waypoints = labels.get("waypoints")
        if not isinstance(waypoints, list) or len(waypoints) != len(predicate_predictions):
            raise ValueError(f"case {item['case_id']} prediction/label length mismatch")
        for predicate_prediction, contact_prediction, waypoint in zip(
                predicate_predictions, contact_predictions, waypoints):
            index = int(waypoint["waypoint_index"])
            if predicate_prediction["sample_index"] != index:
                raise ValueError(f"case {item['case_id']} waypoint index mismatch")
            native_contact = waypoint.get("native_contact")
            if not isinstance(native_contact, dict):
                raise ValueError("contact baseline requires native_contact truth")
            identity = native_contact.get("identity")
            if identity not in CONTACT_IDENTITIES:
                raise ValueError(f"unsupported native contact identity: {identity}")
            sample = {
                "schema": "precision_active_constraint_belief_sample_v1",
                "sample_id": f"{item['case_id']}:waypoint_{index:04d}",
                "program_id": program["program_id"],
                "stage_id": predicate_prediction["stage_id"],
                "prediction": {
                    "predicate_beliefs": predicate_prediction[
                        "predicate_beliefs"],
                    "contact_identity_probabilities": contact_prediction,
                },
                "truth": {
                    "predicates": [{
                        "predicate_id": predicate_id,
                        "active": bool(value["active"]),
                        "violated": bool(
                            value["active"] and value["normalized_margin"] < 0),
                        "normalized_margin": float(value["normalized_margin"]),
                    } for predicate_id, value in waypoint["margins"].items()],
                    "contact_identity": identity,
                },
            }
            validate_sample(sample)
            exported.append(sample)
    if not exported:
        raise ValueError("no samples matched requested partitions")
    return exported
