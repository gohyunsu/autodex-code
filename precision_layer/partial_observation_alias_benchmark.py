"""Privileged partial-observation interaction-history diagnostic.

The current payload pose, current wrench and current no-contact category are
identical in four scenes.  A shared cross-shaped probe history touches one
hidden boundary, so the earlier wrench/contact-event history reveals which
way a later residual must move.  The diagnostic tests whether history is
necessary before training an estimator; it is not R2 or controller evidence.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from .compositional_mujoco import _payload_contact_measurement


GENERATOR_REVISION = "partial_observation_alias_microbenchmark_v1"
RESIDUAL_STEP_M = 0.002
_RESIDUALS = (
    ("zero", (0.0, 0.0, 0.0)),
    ("plus_x", (RESIDUAL_STEP_M, 0.0, 0.0)),
    ("minus_x", (-RESIDUAL_STEP_M, 0.0, 0.0)),
    ("plus_y", (0.0, RESIDUAL_STEP_M, 0.0)),
    ("minus_y", (0.0, -RESIDUAL_STEP_M, 0.0)),
)
_PROBE_DIRECTIONS = (
    (-1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0),
)


def _values(values: Sequence[float]) -> str:
    return " ".join(f"{float(value):.10g}" for value in values)


def _rounded(values: Sequence[float], decimals: int = 9) -> tuple[float, ...]:
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("representation values must be finite")
    return tuple(map(float, np.round(array.reshape(-1), decimals)))


def _probe_positions(amplitude_m: float, center: np.ndarray) -> list[np.ndarray]:
    positions = [center.copy()]
    for direction_values in _PROBE_DIRECTIONS:
        direction = np.asarray(direction_values, dtype=float)
        positions.extend((
            center + 0.5 * amplitude_m * direction,
            center + amplitude_m * direction,
            center + 0.5 * amplitude_m * direction,
            center.copy(),
        ))
    return positions


def _set_payload_pose(model, data, position: np.ndarray) -> None:
    import mujoco

    joint_id = model.joint("payload_joint").id
    qpos_address = int(model.jnt_qposadr[joint_id])
    dof_address = int(model.jnt_dofadr[joint_id])
    data.qpos[qpos_address:qpos_address + 3] = position
    data.qpos[qpos_address + 3:qpos_address + 7] = (1.0, 0.0, 0.0, 0.0)
    data.qvel[dof_address:dof_address + 6] = 0.0
    mujoco.mj_forward(model, data)


def _history_case(
    axis: int,
    sign: int,
    *,
    radius_m: float,
    clearance_m: float,
    penetration_m: float,
) -> dict:
    if axis not in {0, 1} or sign not in {-1, 1}:
        raise ValueError("axis/sign must describe one signed XY direction")
    if (not math.isfinite(radius_m) or radius_m <= 0.0 or
            not math.isfinite(clearance_m) or clearance_m <= 0.0 or
            not math.isfinite(penetration_m) or penetration_m <= 0.0 or
            penetration_m >= clearance_m):
        raise ValueError("geometry parameters must be finite and physical")
    try:
        import mujoco
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("MuJoCo is required") from error

    center = np.asarray((0.0, 0.0, 0.10), dtype=float)
    wall_half = np.asarray((0.050, 0.050, 0.050), dtype=float)
    wall_half[axis] = 0.010
    wall_position = center.copy()
    wall_position[axis] = sign * (
        radius_m + wall_half[axis] + clearance_m)

    root = ET.Element("mujoco", model="partial_observation_alias")
    ET.SubElement(root, "option", timestep="0.001", gravity="0 0 0")
    world = ET.SubElement(root, "worldbody")
    payload = ET.SubElement(
        world, "body", name="payload", pos=_values(center))
    ET.SubElement(payload, "freejoint", name="payload_joint")
    ET.SubElement(
        payload, "geom", name="payload_geom", type="sphere",
        size=_values((radius_m,)), density="500",
        friction="0.8 0.02 0.001")
    ET.SubElement(
        world, "geom", name="hidden_boundary_geom", type="box",
        pos=_values(wall_position), size=_values(wall_half),
        friction="0.8 0.02 0.001")
    model = mujoco.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    boundary_id = model.geom("hidden_boundary_geom").id
    positions = _probe_positions(clearance_m + penetration_m, center)
    samples = []
    previous = positions[0]
    strongest = None
    strongest_force = -1.0
    for index, position in enumerate(positions):
        _set_payload_pose(model, data, position)
        measurement = _payload_contact_measurement(
            model, data, {boundary_id: "hidden_boundary"})
        force_norm = float(np.linalg.norm(measurement["wrench"][:3]))
        if force_norm > strongest_force and measurement["patches"]:
            strongest_force = force_norm
            strongest = measurement["patches"][0]
        samples.append({
            "timestamp_s": 0.02 * index,
            "commanded_delta_m": list(map(float, position - previous)),
            "payload_position_world_m": list(map(float, position)),
            "measured_wrench_world": measurement["wrench"],
            "contact_event": measurement["identity"] != "none",
        })
        previous = position
    if strongest is None or strongest_force <= 0.0:
        raise RuntimeError("shared probe did not contact the hidden boundary")
    final = samples[-1]
    if final["contact_event"] or float(np.linalg.norm(
            final["measured_wrench_world"])) > 1e-12:
        raise RuntimeError("probe must finish at the shared no-contact state")

    normal = np.asarray(strongest["normal_on_payload_world"], dtype=float)
    candidates = {
        candidate_id: np.asarray(action, dtype=float)
        for candidate_id, action in _RESIDUALS}
    oracle_id = max(
        candidates,
        key=lambda candidate_id: (
            float(normal @ candidates[candidate_id]),
            -float(candidates[candidate_id] @ candidates[candidate_id]),
            candidate_id,
        ))
    return {
        "schema": "precision_partial_observation_alias_case_v1",
        "case_id": f"hidden_axis_{axis}_sign_{sign:+d}",
        "generator_revision": GENERATOR_REVISION,
        "current_categorical_interaction": {
            "contact_entity_role": "none",
            "phase": "separated",
            "relative_motion": "static",
        },
        "current_payload_pose_world": {
            "translation_m": final["payload_position_world_m"],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "current_measured_wrench_world": final["measured_wrench_world"],
        "deployment_visible_probe_history": samples,
        "privileged_hidden_boundary_position_world_m": wall_position.tolist(),
        "privileged_contact_patch_memory": strongest,
        "residual_candidates": {
            candidate_id: list(map(float, action))
            for candidate_id, action in candidates.items()
        },
        "oracle_candidate_id": oracle_id,
        "oracle_definition": (
            "candidate maximizing displacement along the strongest historical "
            "contact normal on the payload"),
    }


def generate_partial_observation_alias_cases(
    *,
    radius_m: float = 0.02,
    clearance_m: float = 0.006,
    penetration_m: float = 0.0002,
) -> list[dict]:
    """Return same-current-state cases separated by a shared probe history."""

    return [
        _history_case(
            axis, sign, radius_m=radius_m, clearance_m=clearance_m,
            penetration_m=penetration_m)
        for axis in (0, 1) for sign in (-1, 1)
    ]


def representation_key(case: Mapping, representation: str) -> tuple:
    """Return the information available to one diagnostic representation."""

    category = case["current_categorical_interaction"]
    categorical = tuple(
        (key, str(category[key])) for key in sorted(category))
    pose = case["current_payload_pose_world"]
    pose_key = (
        _rounded(pose["translation_m"]),
        _rounded(pose["quaternion_wxyz"]),
    )
    current = (
        categorical, pose_key,
        _rounded(case["current_measured_wrench_world"]),
    )
    history = case["deployment_visible_probe_history"]
    if representation == "current_state":
        return current
    if representation == "action_history":
        return current, tuple(
            _rounded(sample["commanded_delta_m"]) for sample in history)
    if representation == "contact_event_history":
        return current, tuple(bool(sample["contact_event"]) for sample in history)
    if representation == "wrench_history":
        return current, tuple(
            _rounded(sample["measured_wrench_world"]) for sample in history)
    if representation == "privileged_hidden_geometry":
        return current, _rounded(
            case["privileged_hidden_boundary_position_world_m"])
    if representation == "privileged_patch_memory":
        patch = case["privileged_contact_patch_memory"]
        return (
            current,
            _rounded(patch["payload_local_centroid_m"]),
            _rounded(patch["normal_on_payload_world"]),
        )
    raise ValueError(
        "representation must be current_state, action_history, "
        "contact_event_history, wrench_history, privileged_hidden_geometry "
        "or privileged_patch_memory")


def audit_representation_aliasing(
    cases: Sequence[Mapping],
    representation: str,
) -> dict:
    if not cases:
        raise ValueError("partial-observation audit requires at least one case")
    groups = defaultdict(Counter)
    for case in cases:
        groups[representation_key(case, representation)][str(
            case["oracle_candidate_id"])] += 1
    correct_ceiling = sum(max(counts.values()) for counts in groups.values())
    conflicting = [counts for counts in groups.values() if len(counts) > 1]
    conditional_entropy = 0.0
    for counts in groups.values():
        count = sum(counts.values())
        entropy = -sum(
            (value / count) * math.log2(value / count)
            for value in counts.values())
        conditional_entropy += count / len(cases) * entropy
    return {
        "representation": representation,
        "case_count": len(cases),
        "unique_representation_states": len(groups),
        "conflicting_state_count": len(conflicting),
        "best_deterministic_action_accuracy_ceiling": (
            correct_ceiling / len(cases)),
        "oracle_action_conditional_entropy_bits": conditional_entropy,
    }


def build_partial_observation_alias_report() -> dict:
    cases = generate_partial_observation_alias_cases()
    names = (
        "current_state", "action_history", "contact_event_history",
        "wrench_history", "privileged_hidden_geometry",
        "privileged_patch_memory")
    return {
        "schema": "precision_partial_observation_alias_audit_v1",
        "generator_revision": GENERATOR_REVISION,
        "cases": cases,
        "representations": {
            name: audit_representation_aliasing(cases, name)
            for name in names
        },
        "claim_scope": (
            "privileged_history_information_contract_only_not_learned_"
            "estimator_not_R2_not_R3_not_real_robot_evidence"),
    }


def dumps_report(report: Mapping) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"
