"""General SE(3) pick, extraction, alignment and placement targets.

Nothing in this module assumes that a holder is upright or that its local
axes agree with the robot/table axes. A holder pose is measured as a full
rigid transform and every task pose is composed in that holder frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


def _se3(value, *, name: str) -> np.ndarray:
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
        raise ValueError(f"{name} must be a finite 4x4 transform")
    if not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"{name} has an invalid homogeneous row")
    rotation = pose[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or
            not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)):
        raise ValueError(f"{name} rotation is not in SO(3)")
    return pose.copy()


def _unit(value, *, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite three-vector")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError(f"{name} must be non-zero")
    return vector / norm


def _translated(pose: np.ndarray, displacement_robot: np.ndarray) -> np.ndarray:
    result = _se3(pose, name="pose to translate")
    result[:3, 3] += np.asarray(displacement_robot, dtype=np.float64)
    return _se3(result, name="translated pose")


@dataclass(frozen=True)
class BreadTransferGeometry:
    bread_object: str
    holder_object: str
    T_holder_bread_seated: np.ndarray
    placement_axis_holder: np.ndarray
    preplacement_offset_m: float

    @classmethod
    def load(cls, path: Path) -> "BreadTransferGeometry":
        source = Path(path).expanduser().resolve()
        value = json.loads(source.read_text(encoding="utf-8"))
        offset = float(value["preplacement_offset_m"])
        if not math.isfinite(offset) or offset <= 0.0:
            raise ValueError("preplacement offset must be positive")
        return cls(
            bread_object=str(value["bread_object"]),
            holder_object=str(value["holder_object"]),
            T_holder_bread_seated=_se3(
                value["holder_from_bread_seated"],
                name="T_holder_bread_seated"),
            placement_axis_holder=_unit(
                value["placement_axis_holder"],
                name="holder placement axis"),
            preplacement_offset_m=offset,
        )


@dataclass(frozen=True)
class BreadTopGrasp:
    """One deterministic top grasp expressed in the measured bread frame."""

    T_bread_hand: np.ndarray
    T_robot_hand: np.ndarray
    T_robot_hand_pregrasp: np.ndarray
    closing_axis_robot: np.ndarray
    approach_axis_robot: np.ndarray
    contact_height_m: float
    pregrasp_offset_m: float


def build_top_grasp(
    T_robot_bread: np.ndarray,
    *,
    contact_height_m: float,
    palm_to_contact_m: float,
    pregrasp_offset_m: float,
) -> BreadTopGrasp:
    """Instantiate the same bread-relative top grasp at any measured pose.

    Bread local y is its thickness direction, so Robotiq local x (the closing
    axis) is aligned with bread y. The tool approaches from the crown toward
    the base, along bread local -z.
    """
    bread = _se3(T_robot_bread, name="T_robot_bread")
    values = (contact_height_m, palm_to_contact_m, pregrasp_offset_m)
    if any(not math.isfinite(float(value)) or float(value) <= 0.0
           for value in values):
        raise ValueError("top-grasp dimensions must be finite and positive")

    R_bread_hand = np.column_stack((
        np.asarray([0.0, 1.0, 0.0]),
        np.asarray([1.0, 0.0, 0.0]),
        np.asarray([0.0, 0.0, -1.0]),
    ))
    relation = np.eye(4, dtype=np.float64)
    relation[:3, :3] = R_bread_hand
    contact = np.asarray([0.0, 0.0, float(contact_height_m)])
    relation[:3, 3] = (
        contact - R_bread_hand[:, 2] * float(palm_to_contact_m))
    relation = _se3(relation, name="T_bread_hand top grasp")

    hand = _se3(bread @ relation, name="T_robot_hand top grasp")
    crown_axis_robot = bread[:3, :3] @ np.asarray([0.0, 0.0, 1.0])
    pregrasp = _translated(
        hand, crown_axis_robot * float(pregrasp_offset_m))
    return BreadTopGrasp(
        T_bread_hand=relation,
        T_robot_hand=hand,
        T_robot_hand_pregrasp=pregrasp,
        closing_axis_robot=hand[:3, 0].copy(),
        approach_axis_robot=hand[:3, 2].copy(),
        contact_height_m=float(contact_height_m),
        pregrasp_offset_m=float(pregrasp_offset_m),
    )


@dataclass(frozen=True)
class BreadTransferTargets:
    T_robot_bread_observed: np.ndarray
    T_robot_source_holder: np.ndarray
    T_robot_target_holder: np.ndarray
    T_bread_hand: np.ndarray
    T_robot_hand_pick: np.ndarray
    T_robot_hand_prepick: np.ndarray
    T_robot_hand_extracted: np.ndarray
    T_robot_bread_preplacement: np.ndarray
    T_robot_bread_seated: np.ndarray
    T_robot_hand_preplacement: np.ndarray
    T_robot_hand_seated: np.ndarray
    source_outward_axis_robot: np.ndarray
    target_placement_axis_robot: np.ndarray
    axial_travel_m: float

    def to_record(self) -> dict:
        names = (
            "T_robot_bread_observed", "T_robot_source_holder",
            "T_robot_target_holder", "T_bread_hand", "T_robot_hand_pick",
            "T_robot_hand_prepick", "T_robot_hand_extracted",
            "T_robot_bread_preplacement", "T_robot_bread_seated",
            "T_robot_hand_preplacement", "T_robot_hand_seated")
        record = {
            "schema": "bread_holder_transfer_targets_v1",
            "frame_policy": "full_se3_no_table_normal_constraint",
            "source_outward_axis_robot":
                self.source_outward_axis_robot.tolist(),
            "target_placement_axis_robot":
                self.target_placement_axis_robot.tolist(),
            "axial_travel_m": self.axial_travel_m,
        }
        record.update({name: getattr(self, name).tolist() for name in names})
        return record


def build_transfer_targets(
    *,
    geometry: BreadTransferGeometry,
    T_robot_bread: np.ndarray,
    T_robot_source_holder: np.ndarray,
    T_robot_target_holder: np.ndarray,
    T_bread_hand: np.ndarray,
    pregrasp_offset_m: float,
) -> BreadTransferTargets:
    """Compose task poses from independently measured full SE(3) poses."""
    bread = _se3(T_robot_bread, name="T_robot_bread")
    source = _se3(T_robot_source_holder, name="T_robot_source_holder")
    target = _se3(T_robot_target_holder, name="T_robot_target_holder")
    relation = _se3(T_bread_hand, name="T_bread_hand")
    if not math.isfinite(pregrasp_offset_m) or pregrasp_offset_m <= 0.0:
        raise ValueError("pregrasp offset must be positive")

    placement_axis_target = _unit(
        target[:3, :3] @ geometry.placement_axis_holder,
        name="target placement axis in robot frame")
    outward_source = _unit(
        source[:3, :3] @ -geometry.placement_axis_holder,
        name="source outward axis in robot frame")
    outward_target = -placement_axis_target

    hand_pick = _se3(bread @ relation, name="T_robot_hand_pick")
    bread_crown_axis = bread[:3, :3] @ np.asarray([0.0, 0.0, 1.0])
    hand_prepick = _translated(
        hand_pick, bread_crown_axis * float(pregrasp_offset_m))
    hand_extracted = _translated(
        hand_pick, outward_source * geometry.preplacement_offset_m)

    bread_seated = _se3(
        target @ geometry.T_holder_bread_seated,
        name="T_robot_bread_seated")
    bread_preplacement = _translated(
        bread_seated, outward_target * geometry.preplacement_offset_m)
    hand_preplacement = _se3(
        bread_preplacement @ relation, name="T_robot_hand_preplacement")
    hand_seated = _se3(
        bread_seated @ relation, name="T_robot_hand_seated")
    return BreadTransferTargets(
        T_robot_bread_observed=bread,
        T_robot_source_holder=source,
        T_robot_target_holder=target,
        T_bread_hand=relation,
        T_robot_hand_pick=hand_pick,
        T_robot_hand_prepick=hand_prepick,
        T_robot_hand_extracted=hand_extracted,
        T_robot_bread_preplacement=bread_preplacement,
        T_robot_bread_seated=bread_seated,
        T_robot_hand_preplacement=hand_preplacement,
        T_robot_hand_seated=hand_seated,
        source_outward_axis_robot=outward_source,
        target_placement_axis_robot=placement_axis_target,
        axial_travel_m=geometry.preplacement_offset_m,
    )


@dataclass(frozen=True)
class BreadAlignment:
    T_robot_bread_observed: np.ndarray
    T_robot_bread_target: np.ndarray
    T_bread_hand_observed: np.ndarray
    T_robot_hand_target: np.ndarray
    delta_robot: np.ndarray
    translation_m: np.ndarray
    rotation_angle_deg: float


def align_held_bread(
    *,
    T_robot_bread_observed: np.ndarray,
    T_robot_hand_measured: np.ndarray,
    T_robot_bread_target: np.ndarray,
) -> BreadAlignment:
    """Align tracked bread to the full target pose, preserving its held relation."""
    observed = _se3(
        T_robot_bread_observed, name="tracked T_robot_bread")
    hand = _se3(T_robot_hand_measured, name="measured T_robot_hand")
    target = _se3(T_robot_bread_target, name="target T_robot_bread")
    relation = _se3(
        np.linalg.inv(observed) @ hand, name="observed T_bread_hand")
    hand_target = _se3(target @ relation, name="aligned T_robot_hand")
    delta = _se3(
        target @ np.linalg.inv(observed), name="bread alignment delta")
    cosine = np.clip((np.trace(delta[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return BreadAlignment(
        T_robot_bread_observed=observed,
        T_robot_bread_target=target,
        T_bread_hand_observed=relation,
        T_robot_hand_target=hand_target,
        delta_robot=delta,
        translation_m=target[:3, 3] - observed[:3, 3],
        rotation_angle_deg=float(np.degrees(np.arccos(cosine))),
    )
