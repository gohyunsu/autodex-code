"""Normalize one blind-assembly simulation episode for common evaluation.

This adapter is intentionally evidence-only.  It does not import the policy,
replay MuJoCo, or change either robot runtime.  In particular, the source
policy starts from a randomized contact-start state, so localization, pickup,
lift, and transfer are recorded as ``not_applicable`` rather than credited to
the proprioceptive policy.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping


_SUPPORTED_SCHEMAS = {
    "blind_assembly_stable_seated_evaluation_v1",
    "blind_assembly_deterministic_evaluation_v3",
}


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _finite(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _phase(name: str, status: str, detail: str) -> dict:
    return {
        "name": name,
        "status": status,
        "started_at": None,
        "ended_at": None,
        "detail": detail,
    }


def _state(episode: Mapping[str, object], *, prefix: str) -> dict:
    depth_key = ("initial_insertion_depth_m" if prefix == "initial"
                 else "final_depth_m")
    depth = _finite(episode.get(depth_key))
    radial = _finite(episode.get(f"{prefix}_radial_offset_m"))
    tilt_deg = _finite(episode.get(f"{prefix}_tilt_deg"))
    return {
        "frame": "socket_task_frame",
        "coordinates": {
            "radial_x_m": None,
            "radial_y_m": None,
            "radial_norm_m": radial,
            "axial_depth_m": depth,
            "tilt_x_rad": None,
            "tilt_y_rad": None,
            "tilt_norm_rad": (
                math.radians(tilt_deg) if tilt_deg is not None else None),
            "axial_yaw_rad": None,
        },
        "covariance": None,
        "source": "simulation_privilege",
        "symmetry_reduced": True,
    }


def _criterion_text(report: Mapping[str, object]) -> str:
    criterion = report.get("criterion")
    if isinstance(criterion, dict):
        depth = _finite(criterion.get("minimum_insertion_depth_m"))
        hold = _finite(criterion.get("passive_hold_seconds"))
        steps = criterion.get("required_consecutive_hold_steps")
        return (
            "source stable-seated simulation criterion: policy first reaches "
            f"{1000.0 * depth:g} mm insertion and every one of {steps} "
            f"passive-hold samples ({hold:g} s) satisfies the recorded radial "
            "and depth predicate"
            if depth is not None and hold is not None and steps is not None
            else "source stable-seated simulation criterion")
    contract = report.get("passive_hold_contract")
    hold = _finite(report.get("passive_hold_seconds"))
    required = contract.get("required_success_hold_steps") if isinstance(
        contract, dict) else None
    return (
        "source deterministic MuJoCo success criterion with "
        f"{hold:g} s passive hold and {required} required hold samples"
        if hold is not None and required is not None
        else "source deterministic MuJoCo evaluator success criterion")


def _outcome(episode: Mapping[str, object], success_definition: str) -> dict:
    success = episode.get("success")
    if type(success) is not bool:
        raise ValueError("source episode lacks a boolean success label")
    policy_success = episode.get("policy_success")
    if success:
        category = "task_success"
        unstable = False
    elif policy_success is True:
        # The policy reached its insertion event, but the recorded passive
        # hold did not satisfy the source evaluator's stability criterion.
        category = "partial_insertion_or_placement"
        unstable = True
    else:
        category = "contact_search_or_jam_failure"
        unstable = False
    return {
        "task_success": success,
        "primary_category": category,
        "success_followed_by_instability": unstable,
        "label_source": "simulation",
        "human_label": None,
        "vlm_label": None,
        "notes": success_definition,
    }


def adapt_proprioception_episode(
    report_path: Path,
    episode_index: int,
    *,
    method_name: str,
    method_version: str,
    split: str,
    task_variant: str,
    object_id: str,
    target_id: str,
    clearance_mm: float | None,
    target_pose_id: str,
    geometry_split: str,
    geometry_generalization_contract: str,
    symmetry_group: str | None,
    attachment: str,
    robot: str = "Franka FR3",
    end_effector: str = "Robotiq 2F-85",
    code_revision: str | None = None,
    training_manifest: str | None = None,
) -> dict:
    """Return one ``precision_research_episode_v1`` simulation record."""

    source = Path(report_path).expanduser().resolve()
    report = _json(source)
    schema = report.get("schema")
    if schema not in _SUPPORTED_SCHEMAS:
        raise ValueError(f"unsupported proprioception report schema: {schema!r}")
    episodes = report.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("source report has no episodes")
    if episode_index < 0 or episode_index >= len(episodes):
        raise IndexError("episode index is outside the source report")
    episode = episodes[episode_index]
    if not isinstance(episode, dict):
        raise ValueError("source episode is not a JSON object")
    seed = episode.get("seed")
    if type(seed) is not int:
        raise ValueError("source episode lacks an integer seed")

    success_definition = _criterion_text(report)
    steps = episode.get("steps")
    steps = int(steps) if type(steps) is int and steps >= 0 else None
    criterion = report.get("criterion")
    criterion = criterion if isinstance(criterion, dict) else {}
    policy_hz = _finite(criterion.get("policy_hz")) or 50.0
    success = episode.get("success") is True
    checkpoint = report.get("checkpoint")
    checkpoint = str(checkpoint) if isinstance(checkpoint, str) else None
    config_sha = report.get("task_config_sha256")
    config_sha = str(config_sha) if isinstance(config_sha, str) else None
    checkpoint_sha = report.get("checkpoint_sha256")
    checkpoint_sha = str(checkpoint_sha) if isinstance(
        checkpoint_sha, str) else None
    action_hash = episode.get("action_sha256")
    evidence_logs = [str(source)]
    if isinstance(report.get("model_build_manifest"), str):
        evidence_logs.append(str(report["model_build_manifest"]))

    phases = [
        _phase("initial_localization", "not_applicable",
               "simulation reset supplies privileged task state"),
        _phase("grasp_or_attachment", "not_applicable",
               "contact-start evaluator begins with a fixed simulated attachment"),
        _phase("lift", "not_applicable",
               "outside this contact-start policy's scope"),
        _phase("transfer", "not_applicable",
               "outside this contact-start policy's scope"),
        _phase("precontact_alignment", "completed",
               "randomized contact-start state supplied by the evaluator reset"),
        _phase("contact_control", "completed" if success else "failed",
               f"deterministic proprioceptive policy rollout; steps={steps}"),
        _phase("verification", "completed",
               "MuJoCo geometric state and passive-hold predicate"),
        _phase("recovery", "not_applicable",
               "the deterministic simulation evaluator does not execute recovery"),
    ]
    return {
        "schema": "precision_research_episode_v1",
        "run_id": f"sim-{source.stem}",
        "episode_id": f"seed-{seed}-index-{episode_index}",
        "method": {
            "family": "proprioception_contact",
            "name": method_name,
            "version": method_version,
            "checkpoint": checkpoint,
            "training_data": {
                "demonstrations": None,
                "environment_steps": None,
                "simulation_transitions": None,
                "manifest": training_manifest,
            },
        },
        "task": {
            "family": "insertion",
            "variant": task_variant,
            "object_id": object_id,
            "target_id": target_id,
            "clearance_mm": clearance_mm,
            "geometry_descriptor_id": None,
            "geometry_generalization_contract": geometry_generalization_contract,
            "symmetry_group": symmetry_group,
            "success_definition": success_definition,
        },
        "condition": {
            "split": split,
            "target_pose_id": target_pose_id,
            "geometry_split": geometry_split,
            "visibility": "contact_occluded",
            "attachment": attachment,
            "grasp_transform_id": None,
            "randomization_seed": seed,
        },
        "provenance": {
            "code_revision": code_revision,
            "config_sha256": config_sha,
            "calibration_id": None,
            "model_sha256": checkpoint_sha,
            "robot": robot,
            "end_effector": end_effector,
        },
        "episode": {
            # The evaluator records step counts but no episode wall clock.
            # Null is preferable to fabricating a physical timestamp.
            "started_at": None,
            "ended_at": None,
            "phases": phases,
        },
        "observations": {
            "initial_task_state": _state(episode, prefix="initial"),
            "precontact_task_state": _state(episode, prefix="initial"),
            "final_task_state": _state(episode, prefix="final"),
            "contact_mode_probabilities": None,
            "persistent_bias_estimate": None,
        },
        "outcome": _outcome(episode, success_definition),
        "metrics": {
            "precontact_reached": True,
            "time_to_success_s": (
                steps / policy_hz if success and steps is not None else None),
            "path_length_m": None,
            "retry_count": 0,
            "contact_search_action_count": steps,
            "peak_interaction_signal": None,
            "terminal_residual_norm": _finite(
                episode.get("final_radial_offset_m")),
            "true_pose_rank": None,
            "pose_negative_log_likelihood": None,
            "posterior_coverage": None,
            "posterior_entropy": None,
            "contact_mode_brier_score": None,
        },
        "evidence": {
            "episode_log": str(source),
            "videos": [],
            "images": [],
            "sensor_logs": evidence_logs,
            "inference_logs": ([f"action_sha256:{action_hash}"]
                               if isinstance(action_hash, str) else []),
        },
    }


def source_report_sha256(report_path: Path) -> str:
    """Return the source hash for manifests without changing adapter output."""

    return _sha256(Path(report_path).expanduser().resolve())
