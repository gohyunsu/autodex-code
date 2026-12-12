"""Deterministic Franka-gripper grasps for the cylindrical precision key.

The cylindrical key has only two tabletop pose classes: its axis is either
approximately parallel to the support plane (``side_down``) or approximately
normal to it (``end_down``).  A fresh measured key pose and the measured table
normal are sufficient to construct the gripper pose; BODex sampling is not
needed for this end effector.

The returned transform is the mounted Franka hand-base pose used by cuRobo.
It is *not* a robot command.  The normal planner still checks IK, table/world
collision, approach and lift before execution.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import validate_se3


KEY_AXIS_LOCAL = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
KEY_CENTER_LOCAL_M = np.asarray([0.0, 0.0, 0.040], dtype=np.float64)
# Exact D-infinity end exchange about the 80 mm cylinder centre.  ``K @ S``
# is the same physical cylinder with the opposite end chosen as local z=0.
KEY_END_EXCHANGE = np.asarray([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.080],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)
KEY_DIAMETER_M = 0.030
ROBOTIQ_PALM_TO_KEY_CENTER_M = 0.125
ROBOTIQ_UPRIGHT_FACE_PAD_PALM_TO_KEY_CENTER_M = 0.145
ROBOTIQ_UPRIGHT_FACE_PAD_VARIANT = 8
ROBOTIQ_UPRIGHT_FACE_PAD_APPROACH_VARIANT = 1
ROBOTIQ_KEY_GRASP_Q_RAD = 0.53
# A lying 30 mm cylinder cannot be pinched through its geometric centre by
# the long Robotiq fingertips without placing the fingertip collision bodies
# below the support plane.  The upper-side pinch keeps the same top-down
# approach and jaw direction, but moves the pad centre to the upper arc.  The
# value is part of the deterministic Robotiq geometry (not a perception or
# confidence threshold): at 40 mm above the cylinder centre both the open and
# q=0.53 closed hand are clear of the measured table while the fingertips
# still contact the key.
ROBOTIQ_SIDE_DOWN_GRASP_ABOVE_CENTER_M = 0.040
ROBOTIQ_SIDE_DOWN_GRASP_REAR_OFFSET_M = 0.025
UPRIGHT_GRASP_ABOVE_CENTER_M = 0.015
UPRIGHT_APPROACH_VARIANTS = 8
SIDE_DOWN_WRIST_VARIANTS = 2
_FIXED_TOP_DOWN_ASSET_FILES = {
    "upright_tabletop_pickup": "upright_tabletop_top_down_v1.json",
    "seated_socket_extraction": "seated_socket_top_down_v1.json",
}


def _unit(value, *, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite three-vector")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-10:
        raise ValueError(f"{name} must be non-zero")
    return vector / norm


def _canonical_sign(axis: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Choose one representative of the cylinder's end-exchange symmetry."""
    # Prefer the table +X direction, then +Y.  The fallback is deterministic
    # and changes no physical grasp because the two ends are symmetry-related.
    for reference in (np.asarray([1.0, 0.0, 0.0]),
                      np.asarray([0.0, 1.0, 0.0])):
        tangent = reference - normal * float(np.dot(reference, normal))
        if np.linalg.norm(tangent) > 1e-8:
            tangent = tangent / np.linalg.norm(tangent)
            return axis if float(np.dot(axis, tangent)) >= 0.0 else -axis
    return axis


@dataclass(frozen=True)
class AnalyticGripperGrasp:
    tabletop_class: str
    T_robot_hand: np.ndarray
    T_robot_pregrasp: np.ndarray
    T_key_hand: np.ndarray
    T_key_hand_insertion_gauge: np.ndarray
    key_axis_robot: np.ndarray
    table_normal_robot: np.ndarray
    pregrasp_q: np.ndarray
    grasp_q: np.ndarray

    def candidate_override(self, *, identifier: tuple[str, str, str]) -> tuple:
        """Return the explicit-candidate tuple accepted by ``GraspPlanner``."""
        return (
            self.T_robot_hand[None, ...].copy(),
            self.pregrasp_q[None, ...].astype(np.float32),
            self.grasp_q[None, ...].astype(np.float32),
            [tuple(identifier)],
            [self.pregrasp_q.copy()],
        )


def fixed_top_down_grasp_asset_path(role: str) -> Path:
    """Return the repository-owned Robotiq grasp asset for ``role``."""
    try:
        filename = _FIXED_TOP_DOWN_ASSET_FILES[str(role)]
    except KeyError as error:
        raise ValueError(f"unknown fixed top-down grasp role: {role}") from error
    return (
        Path(__file__).resolve().parents[1] /
        "assets" / "grasp_relations" / "robotiq_2f85" /
        "precision_key_cylinder_r15_h80" / filename
    )


def load_fixed_top_down_grasp_asset(role: str) -> tuple[Path, dict]:
    """Load and validate one immutable top-down grasp contract."""
    path = fixed_top_down_grasp_asset_path(role)
    value = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "schema": "precision_insertion_fixed_top_down_grasp_v1",
        "role": role,
        "end_effector": "robotiq_2f85",
        "object_id": "precision_key_cylinder_r15_h80",
        "tabletop_class": "end_down",
        "symmetry_policy": "Dinf_ignore_axial_yaw_and_end_exchange",
    }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise ValueError(
                f"fixed top-down grasp asset has invalid {key}: {path}")
    for key in (
            "yaw_variant_count", "contact_above_key_center_m",
            "palm_to_contact_center_m", "pregrasp_clearance_m"):
        if not np.isfinite(value.get(key, np.nan)) or value[key] <= 0:
            raise ValueError(f"fixed top-down grasp asset has invalid {key}")
    for key in ("pregrasp_q", "grasp_q"):
        q = np.asarray(value.get(key), dtype=np.float64)
        if q.shape != (1,) or not np.isfinite(q).all():
            raise ValueError(f"fixed top-down grasp asset has invalid {key}")
    return path, value


def fixed_robotiq_cylinder_top_down_grasp(
    T_robot_key: np.ndarray,
    *,
    outward_axis_robot: np.ndarray,
    identifier: tuple[str, str, str],
    role: str,
) -> AnalyticGripperGrasp:
    """Instantiate a fixed top-down grasp without an environment contract.

    ``outward_axis_robot`` points away from the support: table normal for an
    upright tabletop key and the socket's outward axis for a seated key.  The
    hand approaches along the opposite direction. Robotiq local x is the jaw
    closing axis, so it is constructed in the tangent plane and is therefore
    always perpendicular to the cylindrical key's long axis. D-infinity
    axial yaw and end exchange never change this physical relationship.
    """
    if (not isinstance(identifier, tuple) or len(identifier) != 3 or
            identifier[0] != "table" or not identifier[1].isdigit() or
            not identifier[2].isdigit()):
        raise ValueError("fixed top-down grasp needs table/scene/grasp ID")
    if int(identifier[1]) != 0:
        raise ValueError("fixed top-down grasp needs an upright key scene")

    asset_path, asset = load_fixed_top_down_grasp_asset(role)
    key = validate_se3(T_robot_key, name="measured T_robot_key")
    outward = _unit(outward_axis_robot, name="support/socket outward axis")
    if classify_cylinder_tabletop(
            key, table_normal_robot=outward) != "end_down":
        raise ValueError(
            f"{asset_path.name} requires a key aligned with its support axis")

    reference = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    reference -= outward * float(np.dot(reference, outward))
    if np.linalg.norm(reference) <= 1e-8:
        reference = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
        reference -= outward * float(np.dot(reference, outward))
    reference = _unit(reference, name="fixed top-down tangent reference")
    variants = int(asset["yaw_variant_count"])
    variant = int(identifier[2]) % variants
    angle = 2.0 * np.pi * variant / variants
    closing = _unit(
        np.cos(angle) * reference +
        np.sin(angle) * np.cross(outward, reference),
        name="fixed top-down Robotiq closing axis")
    tool_z = -outward
    tool_y = _unit(np.cross(tool_z, closing), name="fixed top-down tool y")

    observed_axis = _unit(
        key[:3, :3] @ KEY_AXIS_LOCAL, name="upright key axis")
    key_center = key[:3, :3] @ KEY_CENTER_LOCAL_M + key[:3, 3]
    contact_center = (
        key_center + outward * float(asset["contact_above_key_center_m"]))
    hand = np.eye(4, dtype=np.float64)
    hand[:3, :3] = np.column_stack((closing, tool_y, tool_z))
    hand[:3, 3] = (
        contact_center - tool_z * float(asset["palm_to_contact_center_m"]))
    pregrasp = hand.copy()
    pregrasp[:3, 3] -= tool_z * float(asset["pregrasp_clearance_m"])

    canonical_key = (
        key if float(np.dot(observed_axis, -outward)) >= 0.0
        else key @ KEY_END_EXCHANGE)
    return AnalyticGripperGrasp(
        tabletop_class="end_down",
        T_robot_hand=validate_se3(hand, name="fixed top-down hand pose"),
        T_robot_pregrasp=validate_se3(
            pregrasp, name="fixed top-down pregrasp pose"),
        T_key_hand=np.linalg.inv(key) @ hand,
        T_key_hand_insertion_gauge=np.linalg.inv(canonical_key) @ hand,
        key_axis_robot=observed_axis,
        table_normal_robot=outward,
        pregrasp_q=np.asarray(asset["pregrasp_q"], dtype=np.float64),
        grasp_q=np.asarray(asset["grasp_q"], dtype=np.float64),
    )


def _grasp_from_saved_key_relation(
    T_robot_key: np.ndarray,
    *,
    table_normal_robot: np.ndarray,
    relation_path: Path,
    identifier: tuple[str, str, str],
    end_effector: str,
    side_down_grasp_end_sign: int = 1,
) -> AnalyticGripperGrasp:
    """Apply one physically verified key-to-gripper relation to a new pose."""
    if end_effector != "robotiq_2f85":
        raise ValueError(
            "saved key/gripper relation is currently a Robotiq 2F-85 asset")
    key = validate_se3(T_robot_key, name="measured T_robot_key")
    normal = _unit(table_normal_robot, name="table normal")
    path = Path(relation_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"saved grasp relation does not exist: {path}")
    with np.load(path, allow_pickle=False) as saved:
        key_hand = validate_se3(saved["T_key_hand"], name="saved T_key_hand")
        key_pregrasp = validate_se3(
            saved["T_key_pregrasp"], name="saved T_key_pregrasp")
        insertion_key_hand = validate_se3(
            saved["T_key_hand_insertion_gauge"],
            name="saved insertion-gauge T_key_hand")
        pregrasp_q = np.asarray(saved["pregrasp_q"], dtype=np.float64)
        grasp_q = np.asarray(saved["grasp_q"], dtype=np.float64)

    tabletop_class = classify_cylinder_tabletop(
        key, table_normal_robot=normal)
    if tabletop_class == "side_down":
        # A cylindrical key's roll about its local z axis is not observable.
        # FoundPose is therefore free to return a different axial gauge for
        # the same lying key. Applying the saved full T_key_hand directly
        # would rotate/translate the gripper around the cylinder with that
        # arbitrary gauge (in practice this appeared as a roughly 90-degree
        # recovery-grasp change). Reconstruct the verified top-down physical
        # grasp from the observable cylinder axis and table normal instead.
        # Keep only the measured physical jaw commands and approach clearance
        # from the saved relation.
        variant = int(identifier[2])
        if variant not in range(SIDE_DOWN_WRIST_VARIANTS):
            raise ValueError("side-down gripper variant is outside the catalog")
        clearance = float(np.linalg.norm(
            key_pregrasp[:3, 3] - key_hand[:3, 3]))
        reconstructed = analytic_franka_gripper_grasp(
            key,
            table_normal_robot=normal,
            pregrasp_clearance_m=clearance,
            axis_sign=(1 if variant == 0 else -1),
            side_down_grasp_end_sign=side_down_grasp_end_sign,
            end_effector=end_effector,
        )
        return AnalyticGripperGrasp(
            tabletop_class=reconstructed.tabletop_class,
            T_robot_hand=reconstructed.T_robot_hand,
            T_robot_pregrasp=reconstructed.T_robot_pregrasp,
            T_key_hand=reconstructed.T_key_hand,
            T_key_hand_insertion_gauge=(
                reconstructed.T_key_hand_insertion_gauge),
            key_axis_robot=reconstructed.key_axis_robot,
            table_normal_robot=reconstructed.table_normal_robot,
            pregrasp_q=pregrasp_q,
            grasp_q=grasp_q,
        )
    axial_gauge = np.eye(4, dtype=np.float64)
    if tabletop_class == "end_down":
        offset_deg = float(os.environ.get(
            "PRECISION_ANALYTIC_GRASP_AXIAL_OFFSET_DEG", "0"))
        angle = (
            2.0 * np.pi *
            (int(identifier[2]) % UPRIGHT_APPROACH_VARIANTS) /
            UPRIGHT_APPROACH_VARIANTS + np.deg2rad(offset_deg)
        )
        axial_gauge[:3, :3] = np.asarray([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ])
    if (tabletop_class == "end_down" and
            os.environ.get(
                "PRECISION_SAVED_GRASP_UPRIGHT_ADAPTATION", "") ==
            "top_down_pad"):
        key_center = key[:3, :3] @ KEY_CENTER_LOCAL_M + key[:3, 3]
        source_hand_position = key_hand[:3, 3]
        source_axial_offset = float(
            source_hand_position[2] - KEY_CENTER_LOCAL_M[2])
        source_pad_reach = float(np.linalg.norm(source_hand_position[:2]))
        reference = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        reference -= normal * float(np.dot(reference, normal))
        if np.linalg.norm(reference) <= 1e-8:
            reference = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
            reference -= normal * float(np.dot(reference, normal))
        reference = _unit(reference, name="top-down pad closing axis")
        angle = (
            2.0 * np.pi *
            (int(identifier[2]) % UPRIGHT_APPROACH_VARIANTS) /
            UPRIGHT_APPROACH_VARIANTS
        )
        closing = _unit(
            np.cos(angle) * reference +
            np.sin(angle) * np.cross(normal, reference),
            name="rotated top-down pad closing axis")
        tool_z = -normal
        tool_y = _unit(np.cross(tool_z, closing), name="top-down tool y")
        hand = np.eye(4, dtype=np.float64)
        hand[:3, :3] = np.column_stack((closing, tool_y, tool_z))
        contact_center = (
            key_center + normal * abs(source_axial_offset))
        hand[:3, 3] = contact_center - tool_z * source_pad_reach
        clearance = float(np.linalg.norm(
            key_pregrasp[:3, 3] - key_hand[:3, 3]))
        pregrasp = hand.copy()
        pregrasp[:3, 3] -= tool_z * clearance
        measured_key_hand = np.linalg.inv(key) @ hand
        observed_axis = _unit(
            key[:3, :3] @ KEY_AXIS_LOCAL, name="upright key axis")
        canonical_key = (
            key if float(np.dot(observed_axis, -normal)) >= 0.0
            else key @ KEY_END_EXCHANGE)
        return AnalyticGripperGrasp(
            tabletop_class=tabletop_class,
            T_robot_hand=hand,
            T_robot_pregrasp=pregrasp,
            T_key_hand=measured_key_hand,
            T_key_hand_insertion_gauge=np.linalg.inv(canonical_key) @ hand,
            key_axis_robot=observed_axis,
            table_normal_robot=normal,
            pregrasp_q=pregrasp_q,
            grasp_q=grasp_q,
        )

    representatives = (
        key @ axial_gauge,
        key @ KEY_END_EXCHANGE @ axial_gauge,
    )
    representative, hand = max(
        ((candidate, candidate @ key_hand) for candidate in representatives),
        key=lambda item: float(np.dot(normal, item[1][:3, 3])),
    )
    pregrasp = representative @ key_pregrasp
    measured_key_hand = np.linalg.inv(key) @ hand
    key_axis = _unit(
        representative[:3, :3] @ KEY_AXIS_LOCAL,
        name="saved-relation key axis")
    return AnalyticGripperGrasp(
        tabletop_class=tabletop_class,
        T_robot_hand=hand,
        T_robot_pregrasp=pregrasp,
        T_key_hand=measured_key_hand,
        T_key_hand_insertion_gauge=insertion_key_hand,
        key_axis_robot=key_axis,
        table_normal_robot=normal,
        pregrasp_q=pregrasp_q,
        grasp_q=grasp_q,
    )


def classify_cylinder_tabletop(
    T_robot_key: np.ndarray,
    *,
    table_normal_robot: np.ndarray,
) -> str:
    """Choose the nearer of the only two D-infinity tabletop classes.

    This intentionally has no confidence/failure threshold: every measured
    axis is assigned to the nearer class, as required by the runtime policy.
    """
    key = validate_se3(T_robot_key, name="measured T_robot_key")
    normal = _unit(table_normal_robot, name="table normal")
    axis = _unit(key[:3, :3] @ KEY_AXIS_LOCAL, name="measured key axis")
    alignment = abs(float(np.dot(axis, normal)))
    return "end_down" if alignment >= np.sqrt(0.5) else "side_down"


def match_cylinder_tabletop_stem(
    T_robot_key: np.ndarray,
    *,
    tabletop_dir: Path,
    table_normal_robot: np.ndarray,
) -> dict:
    """Map the analytic lying/standing class to an existing AutoDex stem.

    The class decision deliberately has no rejection threshold.  Existing
    tabletop NPY files are used only as stable scene/catalog identifiers; the
    live measured pose, not the template transform, drives the grasp.
    """
    pose = validate_se3(T_robot_key, name="measured T_robot_key")
    normal = _unit(table_normal_robot, name="table normal")
    observed_axis = _unit(pose[:3, :3] @ KEY_AXIS_LOCAL,
                          name="measured key axis")
    tabletop_class = classify_cylinder_tabletop(
        pose, table_normal_robot=normal)
    rows = []
    for path in sorted(Path(tabletop_dir).glob("*.npy")):
        template = validate_se3(np.load(path, allow_pickle=False),
                                name=f"tabletop template {path.stem}")
        if classify_cylinder_tabletop(
                template, table_normal_robot=normal) != tabletop_class:
            continue
        template_axis = _unit(template[:3, :3] @ KEY_AXIS_LOCAL,
                              name=f"tabletop axis {path.stem}")
        error = float(np.degrees(np.arccos(np.clip(
            abs(float(np.dot(observed_axis, template_axis))), -1.0, 1.0))))
        rows.append((error, path.stem))
    if not rows:
        raise FileNotFoundError(
            f"no tabletop asset represents analytic class {tabletop_class}")
    error, stem = min(rows)
    return {
        "schema": "precision_insertion_tabletop_class_v1",
        "stem": stem,
        "tabletop_class": tabletop_class,
        "rotation_error_deg": error,
        "max_rotation_error_deg": None,
        "method": "franka_gripper_cylinder_nearest_axis_class",
        "source": "fresh_key_pose_used_directly_template_is_identifier_only",
    }


def analytic_franka_gripper_grasp(
    T_robot_key: np.ndarray,
    *,
    table_normal_robot: np.ndarray,
    robot_base_position_robot: np.ndarray = np.zeros(3),
    palm_to_key_center_m: float | None = None,
    pregrasp_clearance_m: float = 0.080,
    upright_grasp_above_center_m: float = UPRIGHT_GRASP_ABOVE_CENTER_M,
    approach_azimuth_rad: float = 0.0,
    axis_sign: int = 1,
    side_down_grasp_end_sign: int = 1,
    end_effector: str = "franka_gripper",
) -> AnalyticGripperGrasp:
    """Construct one grasp for a lying or standing cylindrical key.

    ``hand z`` is the approach direction from the palm toward the key and
    ``hand y`` is the Franka jaw-closing direction.  For a lying key the
    approach is top-down. For a standing key it is horizontal; the zero-
    azimuth side is away from the robot base and an optional azimuth selects
    another symmetry-equivalent radial approach.
    """
    key = validate_se3(T_robot_key, name="measured T_robot_key")
    normal = _unit(table_normal_robot, name="table normal")
    base = np.asarray(robot_base_position_robot, dtype=np.float64).reshape(-1)
    if base.shape != (3,) or not np.all(np.isfinite(base)):
        raise ValueError("robot base position must be a finite three-vector")
    if end_effector not in {"franka_gripper", "robotiq_2f85"}:
        raise ValueError("analytic parallel grasp needs a supported gripper")
    if palm_to_key_center_m is None:
        palm_to_key_center_m = (
            ROBOTIQ_PALM_TO_KEY_CENTER_M
            if end_effector == "robotiq_2f85" else 0.1034)
    for value, name in ((palm_to_key_center_m, "palm-to-key-center"),
                        (pregrasp_clearance_m, "pregrasp clearance"),
                        (upright_grasp_above_center_m,
                         "upright grasp offset")):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite")
    azimuth = float(approach_azimuth_rad)
    if not np.isfinite(azimuth):
        raise ValueError("approach azimuth must be finite")
    if type(axis_sign) is not int or axis_sign not in (-1, 1):
        raise ValueError("axis sign must be +1 or -1")
    if (type(side_down_grasp_end_sign) is not int or
            side_down_grasp_end_sign not in (-1, 1)):
        raise ValueError("side-down grasp end sign must be +1 or -1")

    observed_axis = _unit(key[:3, :3] @ KEY_AXIS_LOCAL,
                          name="measured key axis")
    key_center = key[:3, :3] @ KEY_CENTER_LOCAL_M + key[:3, 3]
    tabletop_class = classify_cylinder_tabletop(
        key, table_normal_robot=normal)

    if tabletop_class == "side_down":
        # Drop the small measured tilt from the grasp gauge: the cylinder is
        # supported by the table and its D-infinity roll is unobservable.
        axis = observed_axis - normal * float(np.dot(observed_axis, normal))
        axis = _canonical_sign(_unit(axis, name="table-parallel key axis"),
                               normal)
        canonical_key_axis = axis.copy()
        insertion_gauge_axis = canonical_key_axis.copy()
        hand_x = float(axis_sign) * axis
        hand_z = -normal
        grasp_center = key_center
        if end_effector == "robotiq_2f85":
            grasp_center = (
                grasp_center -
                float(side_down_grasp_end_sign) * axis *
                ROBOTIQ_SIDE_DOWN_GRASP_REAR_OFFSET_M)
    else:
        hand_x = (observed_axis if float(np.dot(observed_axis, normal)) >= 0.0
                  else -observed_axis)
        hand_x = _unit(hand_x, name="upright key axis")
        canonical_key_axis = hand_x.copy()
        # For an upright key, the end supported by the table is the physical
        # insertion tip.  Cylinder end exchange is a geometric symmetry, but
        # it must not exchange the task roles of the grasped rear end and the
        # insertion end.  Therefore the insertion-gauge +z axis points from
        # the upper grasped end toward the table-supported tip.
        insertion_gauge_axis = -hand_x
        radial = key_center - base
        radial = radial - normal * float(np.dot(radial, normal))
        if np.linalg.norm(radial) <= 1e-8:
            radial = np.asarray([1.0, 0.0, 0.0])
            radial = radial - normal * float(np.dot(radial, normal))
            if np.linalg.norm(radial) <= 1e-8:
                radial = np.asarray([0.0, 1.0, 0.0])
                radial = radial - normal * float(np.dot(radial, normal))
        outward = _unit(radial, name="horizontal gripper side")
        # The upright cylinder is invariant to axial yaw.  Sample an explicit
        # orbit around its measured support normal so cuRobo can choose an IK-
        # reachable side without changing the physical grasp or key pose.
        outward = _unit(
            np.cos(azimuth) * outward +
            np.sin(azimuth) * np.cross(normal, outward),
            name="yaw-shifted horizontal gripper side")
        hand_z = -outward
        # Grasp the upper half of the standing peg. Express this from the
        # D-infinity object center and measured support normal, not from one
        # arbitrarily labelled cylinder end, so end exchange changes nothing.
        grasp_center = key_center + normal * upright_grasp_above_center_m

    hand_y = _unit(np.cross(hand_z, hand_x), name="jaw-closing axis")
    # Re-orthogonalize after using the measured upright axis.
    hand_x = _unit(np.cross(hand_y, hand_z), name="gripper longitudinal axis")
    key_axis = canonical_key_axis
    # Stock Franka Hand closes along local y. Robotiq 2F-85 closes along
    # local x, with its straight tool extension along local z. Reorder the
    # exact same physical key/jaw/approach frame instead of reusing the wrong
    # stock-hand convention.
    rotation = (np.column_stack((hand_y, -hand_x, hand_z))
                if end_effector == "robotiq_2f85" else
                np.column_stack((hand_x, hand_y, hand_z)))
    if np.linalg.det(rotation) < 0.0:
        raise ValueError("analytic gripper frame is left-handed")

    hand = np.eye(4, dtype=np.float64)
    hand[:3, :3] = rotation
    palm_reach = float(palm_to_key_center_m)
    if tabletop_class == "side_down" and end_effector == "robotiq_2f85":
        palm_reach += ROBOTIQ_SIDE_DOWN_GRASP_ABOVE_CENTER_M
    hand[:3, 3] = grasp_center - hand_z * palm_reach
    pregrasp = hand.copy()
    pregrasp[:3, 3] -= hand_z * float(pregrasp_clearance_m)
    key_hand = np.linalg.inv(key) @ hand
    # The cylindrical ends are identical.  Use the representative whose +z
    # points from the grasped rear toward the selected physical insertion tip,
    # so the grasp remains in the rear 25 mm zone and the opposite end is
    # always inserted.  For side-down keys the deterministic in-plane axis
    # selects the tip; for upright keys the table-supported end selects it.
    # The pickup relation stays in the measured FoundPose frame; only the
    # insertion target uses this symmetry-equivalent object gauge.
    canonical_key = (key if float(np.dot(observed_axis,
                                         insertion_gauge_axis)) >= 0.0
                     else key @ KEY_END_EXCHANGE)
    insertion_key_hand = np.linalg.inv(canonical_key) @ hand
    validate_se3(key_hand, name="analytic T_key_hand")
    validate_se3(insertion_key_hand,
                  name="analytic insertion-gauge T_key_hand")
    return AnalyticGripperGrasp(
        tabletop_class=tabletop_class,
        T_robot_hand=hand,
        T_robot_pregrasp=pregrasp,
        T_key_hand=key_hand,
        T_key_hand_insertion_gauge=insertion_key_hand,
        key_axis_robot=key_axis,
        table_normal_robot=normal,
        pregrasp_q=(np.asarray([0.0], dtype=np.float64)
                    if end_effector == "robotiq_2f85" else
                    np.asarray([0.04, 0.04], dtype=np.float64)),
        grasp_q=(np.asarray([ROBOTIQ_KEY_GRASP_Q_RAD], dtype=np.float64)
                 if end_effector == "robotiq_2f85" else
                 np.asarray([KEY_DIAMETER_M / 2.0] * 2, dtype=np.float64)),
    )


def analytic_franka_gripper_grasp_for_candidate(
    T_robot_key: np.ndarray,
    *,
    table_normal_robot: np.ndarray,
    identifier: tuple[str, str, str],
    robot_base_position_robot: np.ndarray = np.zeros(3),
    end_effector: str = "franka_gripper",
    upright_grasp_above_center_m: float = UPRIGHT_GRASP_ABOVE_CENTER_M,
    side_down_grasp_end_sign: int = 1,
) -> AnalyticGripperGrasp:
    """Reconstruct one catalogued symmetry-equivalent analytic grasp.

    For Robotiq, every scene-0 upright candidate is instantiated from the
    repository-owned ``upright_tabletop_top_down`` asset. The numeric variant
    selects only a D-infinity-equivalent tangent yaw; it can never switch the
    approach to a side grasp. This path intentionally does not depend on the
    old ``PRECISION_ANALYTIC_GRASP_RELATION`` environment variable. Scene 1
    keeps the verified top-down lying-key relation. Stock Franka-gripper
    behavior is unchanged.
    """
    if (not isinstance(identifier, tuple) or len(identifier) != 3 or
            identifier[0] != "table" or
            not identifier[1].isdigit() or not identifier[2].isdigit()):
        raise ValueError("analytic gripper candidate needs table/scene/grasp ID")
    scene_id = int(identifier[1])
    variant = int(identifier[2])
    grasp_class = classify_cylinder_tabletop(
        T_robot_key, table_normal_robot=table_normal_robot)
    expected_scene = {"end_down": 0, "side_down": 1}[grasp_class]
    if scene_id != expected_scene:
        raise ValueError("analytic gripper candidate differs from tabletop class")
    if grasp_class == "end_down" and end_effector == "robotiq_2f85":
        return fixed_robotiq_cylinder_top_down_grasp(
            T_robot_key,
            outward_axis_robot=table_normal_robot,
            identifier=identifier,
            role="upright_tabletop_pickup",
        )

    saved_relation = os.environ.get(
        "PRECISION_ANALYTIC_GRASP_RELATION", "").strip()
    if saved_relation:
        return _grasp_from_saved_key_relation(
            T_robot_key,
            table_normal_robot=table_normal_robot,
            relation_path=Path(saved_relation),
            identifier=identifier,
            end_effector=end_effector,
            side_down_grasp_end_sign=side_down_grasp_end_sign,
        )
    if grasp_class == "end_down":
        if not 0 <= variant < UPRIGHT_APPROACH_VARIANTS:
            raise ValueError("upright gripper variant is outside the catalog")
        return analytic_franka_gripper_grasp(
            T_robot_key, table_normal_robot=table_normal_robot,
            robot_base_position_robot=robot_base_position_robot,
            approach_azimuth_rad=(2.0 * np.pi * variant /
                                  UPRIGHT_APPROACH_VARIANTS),
            upright_grasp_above_center_m=upright_grasp_above_center_m,
            end_effector=end_effector)
    if not 0 <= variant < SIDE_DOWN_WRIST_VARIANTS:
        raise ValueError("side-down gripper variant is outside the catalog")
    return analytic_franka_gripper_grasp(
        T_robot_key, table_normal_robot=table_normal_robot,
        robot_base_position_robot=robot_base_position_robot,
        axis_sign=(1 if variant == 0 else -1),
        side_down_grasp_end_sign=side_down_grasp_end_sign,
        end_effector=end_effector)
