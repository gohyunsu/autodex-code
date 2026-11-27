"""Privileged action-aliasing microbenchmark for interaction beliefs.

The benchmark creates physically contacted MuJoCo scenes whose payload pose,
nominal action and categorical interaction summary are identical, while the
contact side changes the oracle residual direction.  It is a representation
contract and falsification diagnostic, not estimator or R3 evidence:

* privileged MuJoCo contact patches are used directly;
* no deployable observation model is evaluated; and
* the geometry-conditioned and patch-aware signatures are analytical upper
  bounds.

The purpose is to reject representations that have already discarded the
variable needed by control before a larger controller is trained.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from .compositional_mujoco import _payload_contact_measurement


GENERATOR_REVISION = "interaction_alias_microbenchmark_v2"
RESIDUAL_STEP_M = 0.002
_DIRECTIONS = (
    ("zero", (0.0, 0.0, 0.0)),
    ("plus_x", (RESIDUAL_STEP_M, 0.0, 0.0)),
    ("minus_x", (-RESIDUAL_STEP_M, 0.0, 0.0)),
    ("plus_y", (0.0, RESIDUAL_STEP_M, 0.0)),
    ("minus_y", (0.0, -RESIDUAL_STEP_M, 0.0)),
)


def _values(values: Sequence[float]) -> str:
    return " ".join(f"{float(value):.10g}" for value in values)


def _contact_scene(axis: int, sign: int, radius_m: float) -> dict:
    if axis not in {0, 1} or sign not in {-1, 1}:
        raise ValueError("axis/sign must describe one signed XY direction")
    if not math.isfinite(radius_m) or radius_m <= 0.0:
        raise ValueError("radius_m must be finite and positive")
    try:
        import mujoco
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("MuJoCo is required") from error

    payload_position = np.asarray((0.0, 0.0, 0.10), dtype=float)
    wall_half = np.asarray((0.050, 0.050, 0.050), dtype=float)
    wall_half[axis] = 0.010
    penetration_m = 0.0002
    wall_position = payload_position.copy()
    wall_position[axis] = sign * (
        radius_m + wall_half[axis] - penetration_m)

    root = ET.Element("mujoco", model="interaction_alias")
    ET.SubElement(root, "option", timestep="0.001", gravity="0 0 0")
    world = ET.SubElement(root, "worldbody")
    payload = ET.SubElement(
        world, "body", name="payload", pos=_values(payload_position))
    ET.SubElement(payload, "freejoint", name="payload_joint")
    ET.SubElement(
        payload, "geom", name="payload_geom", type="sphere",
        size=_values((radius_m,)), density="500",
        friction="0.8 0.02 0.001")
    ET.SubElement(
        world, "geom", name="boundary_geom", type="box",
        pos=_values(wall_position), size=_values(wall_half),
        friction="0.8 0.02 0.001")
    model = mujoco.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    measurement = _payload_contact_measurement(
        model, data, {model.geom("boundary_geom").id: "boundary"})
    if measurement["identity"] != "boundary" or len(
            measurement["patches"]) != 1:
        raise RuntimeError("alias scene did not produce one boundary patch")
    patch = measurement["patches"][0]
    normal = np.asarray(patch["normal_on_payload_world"], dtype=float)
    candidates = {
        candidate_id: np.asarray(action, dtype=float)
        for candidate_id, action in _DIRECTIONS}
    oracle_id = max(
        candidates,
        key=lambda candidate_id: (
            float(normal @ candidates[candidate_id]),
            -float(candidates[candidate_id] @ candidates[candidate_id]),
            candidate_id,
        ))
    return {
        "schema": "precision_interaction_alias_case_v1",
        "case_id": f"axis_{axis}_sign_{sign:+d}",
        "generator_revision": GENERATOR_REVISION,
        "payload_pose_world": {
            "translation_m": payload_position.tolist(),
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "counterpart_position_world_m": wall_position.tolist(),
        "nominal_action_m": [0.0, 0.0, 0.0],
        "privileged_wrench_world": measurement["wrench"],
        "categorical_interaction": {
            "contact_entity_role": "environment",
            "phase": "sustained",
            "relative_motion": "sticking",
            "counterpart_response": "static",
        },
        "privileged_patch": patch,
        "residual_candidates": {
            candidate_id: list(map(float, action))
            for candidate_id, action in candidates.items()
        },
        "oracle_candidate_id": oracle_id,
        "oracle_definition": (
            "candidate maximizing displacement along the MuJoCo contact "
            "normal on the payload"),
    }


def generate_interaction_alias_cases(
    *, radius_m: float = 0.02,
) -> list[dict]:
    """Return four same-pose contacts with distinct oracle corrections."""

    return [
        _contact_scene(axis, sign, radius_m)
        for axis in (0, 1) for sign in (-1, 1)
    ]


def _rounded(values: Sequence[float], decimals: int = 9) -> tuple[float, ...]:
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("representation values must be finite")
    return tuple(map(float, np.round(array.reshape(-1), decimals)))


def representation_key(case: Mapping, representation: str) -> tuple:
    """Return the information available to one diagnostic representation."""

    category = case["categorical_interaction"]
    categorical = tuple(
        (key, str(category[key])) for key in sorted(category))
    if representation == "categorical":
        return categorical
    pose = case["payload_pose_world"]
    pose_key = (
        _rounded(pose["translation_m"]),
        _rounded(pose["quaternion_wxyz"]),
    )
    if representation == "pose":
        return categorical, pose_key
    if representation == "geometry_point":
        payload = np.asarray(pose["translation_m"], dtype=float)
        counterpart = np.asarray(
            case["counterpart_position_world_m"], dtype=float)
        return categorical, pose_key, _rounded(counterpart - payload)
    if representation == "privileged_wrench":
        return categorical, pose_key, _rounded(
            case["privileged_wrench_world"])
    if representation == "sparse_patch":
        patch = case["privileged_patch"]
        return (
            categorical,
            pose_key,
            _rounded(patch["payload_local_centroid_m"]),
            _rounded(patch["normal_on_payload_world"]),
            round(float(patch["minimum_signed_gap_m"]), 9),
        )
    raise ValueError(
        "representation must be categorical, pose, geometry_point, "
        "privileged_wrench or sparse_patch")


def audit_representation_aliasing(
    cases: Sequence[Mapping],
    representation: str,
) -> dict:
    """Compute the best deterministic action ceiling for a representation."""

    if not cases:
        raise ValueError("action-alias audit requires at least one case")
    groups = defaultdict(Counter)
    for case in cases:
        groups[representation_key(case, representation)][str(
            case["oracle_candidate_id"])] += 1
    correct_ceiling = sum(max(counts.values()) for counts in groups.values())
    conflicting = [counts for counts in groups.values() if len(counts) > 1]
    conditional_entropy = 0.0
    for counts in groups.values():
        group_count = sum(counts.values())
        entropy = -sum(
            (count / group_count) * math.log2(count / group_count)
            for count in counts.values())
        conditional_entropy += (group_count / len(cases)) * entropy
    return {
        "representation": representation,
        "case_count": len(cases),
        "unique_representation_states": len(groups),
        "conflicting_state_count": len(conflicting),
        "best_deterministic_action_accuracy_ceiling": (
            correct_ceiling / len(cases)),
        "oracle_action_conditional_entropy_bits": conditional_entropy,
    }


def build_interaction_alias_report(
    *, radius_m: float = 0.02,
) -> dict:
    cases = generate_interaction_alias_cases(radius_m=radius_m)
    audits = {
        representation: audit_representation_aliasing(cases, representation)
        for representation in (
            "categorical", "pose", "geometry_point", "privileged_wrench",
            "sparse_patch")
    }
    return {
        "schema": "precision_interaction_alias_audit_v1",
        "generator_revision": GENERATOR_REVISION,
        "residual_step_m": RESIDUAL_STEP_M,
        "cases": cases,
        "representations": audits,
        "claim_scope": (
            "privileged_microbenchmark_representation_contract_only_not_"
            "learned_estimator_not_R2_not_R3_not_real_robot_evidence"),
    }


def dumps_report(report: Mapping) -> str:
    """Stable JSON serialization used by the command-line exporter."""

    return json.dumps(report, indent=2, sort_keys=True) + "\n"
