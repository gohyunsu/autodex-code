"""Offline admission audit for physical estimator observations.

The audit reports what a recorded sequence can support.  It does not reject a
robot run, manufacture covariance, or add a runtime safety condition.  In
particular, joint-space motion is never relabelled as Cartesian payload motion.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Mapping

from .estimator_corpus import validate_observation_sequence


def _tracked_entity(sample: Mapping, entity_id: str) -> list[Mapping]:
    vision = sample.get("vision") or {}
    for record in vision.get("entity_hypotheses", ()):
        if record.get("entity_id") == entity_id:
            return list(record.get("hypotheses", ()))
    return []


def audit_physical_observation(
    observation: Mapping,
    program: Mapping,
    *,
    entity_id: str,
    export_manifest: Mapping | None = None,
) -> dict:
    """Describe estimator compatibility without imposing acceptance gates."""

    validate_observation_sequence(observation, program)
    entity_ids = {item["entity_id"] for item in program["entities"]}
    if entity_id not in entity_ids:
        raise ValueError(f"unknown program entity: {entity_id}")
    samples = observation["samples"]
    action_kinds: Counter[str] = Counter()
    target_pose_samples = 0
    target_hypotheses = 0
    numeric_covariances = 0
    measurement_only_samples = 0
    unidentifiable_process_samples = 0
    proprioception_samples = 0
    wrench_samples = 0
    for sample in samples:
        hypotheses = _tracked_entity(sample, entity_id)
        has_pose = bool(hypotheses)
        target_pose_samples += int(has_pose)
        target_hypotheses += len(hypotheses)
        numeric_covariances += sum(
            item.get("covariance_diagonal") is not None
            for item in hypotheses)
        action = sample.get("base_action")
        kind = "missing" if action is None else str(action.get("kind"))
        action_kinds[kind] += 1
        has_cartesian_process = kind == "cartesian_delta"
        if not has_cartesian_process and has_pose:
            measurement_only_samples += 1
        if not has_cartesian_process and not has_pose:
            unidentifiable_process_samples += 1
        proprioception = sample.get("proprioception")
        if proprioception is not None:
            proprioception_samples += 1
            wrench_samples += int(proprioception.get("wrench") is not None)

    covariance_complete = (
        target_hypotheses > 0 and
        numeric_covariances == target_hypotheses)
    process_observable = unidentifiable_process_samples == 0
    wrench_complete = wrench_samples == len(samples)
    point_ready = covariance_complete and process_observable
    contact_ready = point_ready and wrench_complete
    limitations = []
    if target_pose_samples != len(samples):
        limitations.append("tracked_entity_pose_missing_on_some_samples")
    if not covariance_complete:
        limitations.append("calibrated_pose_covariance_missing")
    if unidentifiable_process_samples:
        limitations.append(
            "no_cartesian_process_delta_or_visual_pose_on_some_samples")
    if proprioception_samples != len(samples):
        limitations.append("proprioception_missing_on_some_samples")
    if not wrench_complete:
        limitations.append("wrench_missing_on_some_samples")
    # Labels and external metrology are deliberately not part of deployment
    # observations, so their absence cannot be inferred as a logging failure.
    limitations.append("evaluation_only_metrology_labels_not_audited_here")

    time_alignment = None
    if export_manifest is not None:
        time_alignment = export_manifest.get("time_alignment")
    duration = float(samples[-1]["timestamp_s"] - samples[0]["timestamp_s"])
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("observation duration must be finite and non-negative")
    return {
        "schema": "precision_physical_observation_admission_audit_v1",
        "case_id": observation["case_id"],
        "program_id": observation["program_id"],
        "entity_id": entity_id,
        "sample_count": len(samples),
        "duration_s": duration,
        "coverage": {
            "tracked_entity_pose_samples": target_pose_samples,
            "tracked_entity_hypotheses": target_hypotheses,
            "numeric_pose_covariance_hypotheses": numeric_covariances,
            "action_kind_counts": dict(sorted(action_kinds.items())),
            "measurement_only_samples": measurement_only_samples,
            "unidentifiable_process_samples": unidentifiable_process_samples,
            "proprioception_samples": proprioception_samples,
            "wrench_samples": wrench_samples,
        },
        "estimator_compatibility": {
            "point_or_gaussian_geometry_baselines": point_ready,
            "geometry_contact_baselines": contact_ready,
            "reasoning": (
                "non-Cartesian or absent actions are supported only when a "
                "current visual pose supplies a measurement-only update; "
                "numeric pose covariance is still required for scoring"),
        },
        "time_alignment": time_alignment,
        "limitations": limitations,
        "claim_scope": (
            "offline_observation_admission_only_not_tracker_accuracy_"
            "or_belief_quality_or_robot_success_evidence"),
    }
