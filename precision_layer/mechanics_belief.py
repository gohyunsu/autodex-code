"""Deployment-side contract for an object-centric mechanics belief.

The contract keeps measured or geometry-derived observations separate from
inferred interaction hypotheses.  It deliberately has no field for exact
pointwise contact pressure: without tactile sensing that quantity is not
identifiable from RGB, proprioception and a net robot wrench.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


_EVIDENCE_SOURCES = {
    "geometry",
    "vision_history",
    "action_history",
    "proprioception_history",
    "wrench_history",
    "tactile_history",
}
_TWIST_SOURCES = {"direct", "finite_difference", "filtered"}
_WRENCH_SOURCES = {"measured", "robot_estimated", "inferred"}
_FORBIDDEN_KEYS = {
    "exact_contact_force",
    "ground_truth_contact",
    "pointwise_pressure",
    "privileged_contact",
    "simulator_contact",
}


def _finite_vector(
    value: object,
    length: int,
    name: str,
    *,
    nonnegative: bool = False,
) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite {length}-vector")
    if nonnegative and np.any(array < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return array


def _reject_unobservable_fields(value: object, path: str = "belief") -> None:
    if isinstance(value, Mapping):
        overlap = set(value) & _FORBIDDEN_KEYS
        if overlap:
            raise ValueError(
                f"{path} contains unobservable or privileged fields: "
                f"{sorted(overlap)}")
        for key, item in value.items():
            _reject_unobservable_fields(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_unobservable_fields(item, f"{path}[{index}]")


def _validate_pose_hypotheses(entity: Mapping) -> None:
    hypotheses = entity.get("pose_hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses:
        raise ValueError("entity belief requires pose_hypotheses")
    weight_sum = 0.0
    for hypothesis in hypotheses:
        _finite_vector(hypothesis.get("translation_m"), 3, "translation_m")
        quaternion = _finite_vector(
            hypothesis.get("quaternion_wxyz"), 4, "quaternion_wxyz")
        if not math.isclose(
                float(np.linalg.norm(quaternion)), 1.0,
                rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError("pose quaternion must be normalized")
        covariance = hypothesis.get("covariance_diagonal")
        if covariance is not None:
            _finite_vector(
                covariance, 6, "covariance_diagonal", nonnegative=True)
        weight = float(hypothesis.get("weight"))
        if not math.isfinite(weight) or not 0.0 < weight <= 1.0:
            raise ValueError("pose hypothesis weight must be in (0, 1]")
        weight_sum += weight
    if not math.isclose(weight_sum, 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("pose hypothesis weights must sum to one")


def _validate_twist(entity: Mapping) -> None:
    twist = entity.get("twist")
    if twist is None:
        return
    _finite_vector(twist.get("mean"), 6, "twist.mean")
    _finite_vector(twist.get("std"), 6, "twist.std", nonnegative=True)
    if twist.get("source") not in _TWIST_SOURCES:
        raise ValueError("unsupported twist source")


def _validate_interaction(
    interaction: Mapping,
    entity_ids: set[str],
) -> None:
    pair = interaction.get("entity_pair")
    if (not isinstance(pair, list) or len(pair) != 2 or
            not all(isinstance(value, str) and value for value in pair) or
            pair[0] == pair[1]):
        raise ValueError("entity_pair must contain two distinct entity IDs")
    if not set(pair) <= entity_ids:
        raise ValueError("interaction references an unknown entity")
    probability = float(interaction.get("probability"))
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("interaction probability must be in [0, 1]")
    sources = interaction.get("evidence_sources")
    if (not isinstance(sources, list) or not sources or
            len(set(sources)) != len(sources) or
            not set(sources) <= _EVIDENCE_SOURCES):
        raise ValueError("interaction evidence_sources are invalid")

    patch = interaction.get("patch_moments")
    if not isinstance(patch, Mapping):
        raise ValueError("interaction requires patch_moments")
    _finite_vector(
        patch.get("entity_a_local_centroid_mean_m"), 3,
        "patch centroid")
    _finite_vector(
        patch.get("entity_a_local_centroid_covariance_diagonal_m2"), 3,
        "patch centroid covariance", nonnegative=True)
    normal = _finite_vector(
        patch.get("normal_on_entity_a_world_mean"), 3, "patch normal")
    if not math.isclose(
            float(np.linalg.norm(normal)), 1.0,
            rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError("patch normal must be normalized")
    gap_mean = float(patch.get("signed_gap_mean_m"))
    gap_std = float(patch.get("signed_gap_std_m"))
    if (not math.isfinite(gap_mean) or not math.isfinite(gap_std) or
            gap_std < 0.0):
        raise ValueError("signed gap moments are invalid")

    relative_motion = interaction.get("relative_motion")
    if relative_motion is not None:
        normal_mean = float(relative_motion.get("normal_velocity_mean_mps"))
        normal_std = float(relative_motion.get("normal_velocity_std_mps"))
        if (not math.isfinite(normal_mean) or not math.isfinite(normal_std) or
                normal_std < 0.0):
            raise ValueError("normal relative-velocity moments are invalid")
        _finite_vector(
            relative_motion.get("tangential_velocity_mean_mps"), 3,
            "tangential velocity")
        _finite_vector(
            relative_motion.get("tangential_velocity_std_mps"), 3,
            "tangential velocity std", nonnegative=True)

    reaction = interaction.get("integrated_wrench")
    if reaction is not None:
        _finite_vector(reaction.get("mean"), 6, "integrated wrench")
        _finite_vector(
            reaction.get("std"), 6, "integrated wrench std",
            nonnegative=True)
        if reaction.get("source") not in _WRENCH_SOURCES:
            raise ValueError("unsupported integrated wrench source")


def validate_mechanics_world_belief(
    belief: Mapping,
    *,
    declared_entity_ids: Sequence[str] | None = None,
) -> None:
    """Validate deployable observability and geometry invariants."""

    if belief.get("schema") != "precision_mechanics_world_belief_v1":
        raise ValueError("unsupported mechanics world belief schema")
    _reject_unobservable_fields(belief)
    timestamp = float(belief.get("timestamp_s"))
    if not math.isfinite(timestamp) or timestamp < 0.0:
        raise ValueError("timestamp_s must be finite and non-negative")
    provenance = belief.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("belief requires provenance")
    if provenance.get("deployment_visible_inputs_only") is not True:
        raise ValueError("belief must use deployment-visible inputs only")
    if provenance.get("privileged_fields_used") != []:
        raise ValueError("deployment belief cannot use privileged fields")
    if not isinstance(provenance.get("estimator_revision"), str) or not (
            provenance["estimator_revision"]):
        raise ValueError("belief requires an estimator revision")

    entities = belief.get("entity_beliefs")
    if not isinstance(entities, list) or not entities:
        raise ValueError("belief requires entity_beliefs")
    entity_ids: set[str] = set()
    for entity in entities:
        entity_id = entity.get("entity_id")
        if not isinstance(entity_id, str) or not entity_id:
            raise ValueError("entity belief requires entity_id")
        if entity_id in entity_ids:
            raise ValueError("entity beliefs contain duplicate IDs")
        entity_ids.add(entity_id)
        _validate_pose_hypotheses(entity)
        _validate_twist(entity)
    if declared_entity_ids is not None and entity_ids != set(declared_entity_ids):
        raise ValueError("entity beliefs do not match the declared entity set")

    interactions = belief.get("interaction_hypotheses")
    if not isinstance(interactions, list):
        raise ValueError("interaction_hypotheses must be a list")
    for interaction in interactions:
        _validate_interaction(interaction, entity_ids)
