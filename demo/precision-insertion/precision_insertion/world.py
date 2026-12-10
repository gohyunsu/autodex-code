"""Build the session's fixed-fixture collision world without legacy hooks."""

from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import numpy as np

from autodex.utils.conversion import se32cart

from .assets import AssetPaths
from .config import TaskMode
from .geometry import validate_se3
from .symmetry import load_axial_symmetry
from .table_surface import session_support_plane_robot

if TYPE_CHECKING:
    from .calibration import SessionCalibration


def _support_height_tabletop_stem(
    pose_robot: np.ndarray,
    *,
    object_root: Path,
    object_name: str,
    support_normal_robot: np.ndarray,
    support_offset_robot_m: float,
) -> str:
    """Choose the v8 tabletop class whose CAD-centre height is nearest.

    FoundPose occasionally returns the correct cylinder centre but the wrong
    D-infinity tabletop representative (an upright key with a horizontal
    axis). Axis-only snapping then turns a visibly upright key into a lying
    planning scene. The v8 tabletop transforms already encode the two
    physical support heights, so use that independent geometric observation
    to select the class. This is a nearest-class decision, not an admission
    threshold or a new failure condition.
    """
    pose = validate_se3(pose_robot, name="observed cylinder pose")
    symmetry = load_axial_symmetry(object_root, object_name)
    normal = np.asarray(support_normal_robot, dtype=np.float64)
    if (normal.shape != (3,) or not np.all(np.isfinite(normal)) or
            float(np.linalg.norm(normal)) <= 1e-12):
        raise ValueError("support normal must be a finite non-zero vector")
    normal /= np.linalg.norm(normal)
    offset = float(support_offset_robot_m)
    if not np.isfinite(offset):
        raise ValueError("support offset must be finite")
    observed_center = pose[:3, :3] @ symmetry.center_local + pose[:3, 3]
    observed_height = float(normal @ observed_center - offset)
    tabletop_dir = (Path(object_root) / object_name / "processed_data" /
                    "info" / "tabletop")
    rows = []
    for path in sorted(tabletop_dir.glob("*.npy")):
        template = validate_se3(
            np.load(path, allow_pickle=False),
            name=f"tabletop height template {path.stem}")
        template_height = float(
            (template[:3, :3] @ symmetry.center_local +
             template[:3, 3])[2])
        rows.append((abs(observed_height - template_height), path.stem))
    if not rows:
        raise FileNotFoundError(f"{object_name}: v8 tabletop poses missing")
    return min(rows)[1]


def _force_tabletop_stem_preserving_center(
    pose_robot: np.ndarray,
    *,
    object_root: Path,
    object_name: str,
    stem: str,
    support_normal_robot: np.ndarray,
) -> np.ndarray:
    """Apply one support class while preserving the observed physical pose.

    D-infinity quotients axial roll and end exchange. It does *not* quotient
    the direction of a lying cylinder's long axis in the support plane. The
    support model therefore changes only the axis component normal to the
    measured plane; it never replaces an observed tangent direction with a
    fixed v8 template yaw.
    """
    pose = validate_se3(pose_robot, name="observed cylinder pose").copy()
    symmetry = load_axial_symmetry(object_root, object_name)
    center_robot = pose[:3, :3] @ symmetry.center_local + pose[:3, 3]
    observed_axis = pose[:3, :3] @ symmetry.axis_local
    observed_axis /= np.linalg.norm(observed_axis)
    normal = np.asarray(support_normal_robot, dtype=np.float64)
    if (normal.shape != (3,) or not np.all(np.isfinite(normal)) or
            float(np.linalg.norm(normal)) <= 1e-12):
        raise ValueError("support normal must be a finite non-zero vector")
    normal /= np.linalg.norm(normal)
    template = validate_se3(np.load(
        Path(object_root) / object_name / "processed_data" / "info" /
        "tabletop" / f"{stem}.npy", allow_pickle=False),
        name=f"support-height tabletop {stem}")
    template_axis = template[:3, :3] @ symmetry.axis_local
    template_is_upright = abs(float(template_axis[2])) >= np.sqrt(0.5)
    if template_is_upright:
        target_axis = normal.copy()
    else:
        target_axis = observed_axis - normal * float(observed_axis @ normal)
        if float(np.linalg.norm(target_axis)) <= 1e-8:
            # Height selected side-down while the measured axis direction is
            # degenerate. Express the asset fallback in the measured support
            # frame, never directly in robot world-Z.
            reference = np.asarray([1.0, 0.0, 0.0])
            support_x = reference - normal * float(reference @ normal)
            if float(np.linalg.norm(support_x)) <= 1e-8:
                reference = np.asarray([0.0, 1.0, 0.0])
                support_x = reference - normal * float(reference @ normal)
            support_x /= np.linalg.norm(support_x)
            support_y = np.cross(normal, support_x)
            target_axis = (support_x * template_axis[0] +
                           support_y * template_axis[1])
        target_axis /= np.linalg.norm(target_axis)
    if symmetry.end_exchange and float(observed_axis @ target_axis) < 0.0:
        target_axis = -target_axis

    # Apply the minimum rotation that changes only the long-axis support
    # component. The observed axial gauge remains untouched and is physically
    # irrelevant for a D-infinity cylinder.
    cross = np.cross(observed_axis, target_axis)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(observed_axis @ target_axis, -1.0, 1.0))
    if sine <= 1e-12:
        delta = np.eye(3)
    else:
        axis = cross / sine
        skew = np.asarray([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        delta = (np.eye(3) + sine * skew +
                 (1.0 - cosine) * (skew @ skew))
    pose[:3, :3] = delta @ pose[:3, :3]
    pose[:3, 3] = center_robot - pose[:3, :3] @ symmetry.center_local
    return validate_se3(pose, name="support-height cylinder pose")


def add_fixed_mesh_fixtures(
    scene_cfg: dict,
    fixed_fixtures: Mapping[str, Mapping] | None,
) -> dict:
    """Return a new cuRobo scene with validated socket fixture meshes.

    The original scene is never mutated. The fixture name cannot shadow the
    target object or another mesh. The caller owns the free-key versus
    attached-key scene transition after grasp.
    """
    result = copy.deepcopy(scene_cfg)
    if not fixed_fixtures:
        return result
    meshes = result.setdefault("mesh", {})
    for name, fixture in sorted(fixed_fixtures.items()):
        if not isinstance(name, str) or not name or name == "target":
            raise ValueError(f"invalid fixed fixture name: {name!r}")
        if name in meshes:
            raise ValueError(f"fixed fixture would replace scene mesh {name!r}")
        if not isinstance(fixture, Mapping):
            raise ValueError(f"fixed fixture {name!r} must be a mapping")
        pose_robot = validate_se3(
            fixture.get("pose_robot"), name=f"fixed fixture {name} pose_robot")
        mesh_value = fixture.get("collision_mesh")
        if not isinstance(mesh_value, (str, Path)) or not str(mesh_value):
            raise FileNotFoundError(f"fixed fixture {name!r} collision mesh missing")
        mesh_path = Path(mesh_value).expanduser().resolve()
        if not mesh_path.is_file():
            raise FileNotFoundError(
                f"fixed fixture {name!r} collision mesh not found: {mesh_path}")
        meshes[name] = {
            "pose": se32cart(pose_robot).tolist(),
            "file_path": str(mesh_path),
        }
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validated_frozen_socket_pose(
    *, mode: TaskMode, shared_root: Path, calibration: SessionCalibration,
    verify_source_hash: bool = False,
) -> np.ndarray:
    """Check frozen socket identity/pose without runtime NAS rehashing.

    ``verify_source_hash`` is an explicit offline audit of CAD bytes. Live
    execution assumes the session's NAS assets do not change.
    """
    root = Path(shared_root).expanduser().resolve()
    paths = AssetPaths(root, mode)
    identity = calibration.record.get("mode")
    if identity != {
        "family": mode.family, "gap_mm": mode.gap_mm,
        "key_object": mode.key_object, "socket_object": mode.socket_object,
    }:
        raise ValueError("session calibration key/socket mode does not match trial")
    T_robot_socket = validate_se3(
        calibration.socket_pose_robot, name="frozen T_robot_socket")
    fixed_world = calibration.collision_scene
    if not isinstance(fixed_world, dict):
        raise TypeError("session collision scene must be a dictionary")
    meshes = fixed_world.get("mesh", {})
    if not isinstance(meshes, dict):
        raise TypeError("session collision meshes must be a dictionary")
    if "target" in meshes:
        raise ValueError("session fixed world contains a stale key target")
    fixture = meshes.get("fixture_socket")
    if not isinstance(fixture, dict):
        raise ValueError("session fixed world has no socket fixture")
    socket_mesh = paths.socket_collision_mesh.resolve()
    if not socket_mesh.is_file():
        raise FileNotFoundError(f"frozen socket collision mesh missing: {socket_mesh}")
    if (Path(fixture.get("file_path", "")).resolve() != socket_mesh or
            calibration.record.get("socket_collision_mesh") != str(socket_mesh) or
            (verify_source_hash and
             calibration.record.get("socket_collision_mesh_sha256") !=
             _sha256(socket_mesh))):
        raise ValueError("socket collision mesh differs from frozen session asset")
    record_socket = validate_se3(
        calibration.record.get("socket_pose_robot"),
        name="session record T_robot_socket")
    if not np.allclose(record_socket, T_robot_socket, atol=1e-8):
        raise ValueError("session record socket pose differs from frozen pose")
    fixture_pose = np.asarray(fixture.get("pose"), dtype=np.float64)
    if (fixture_pose.shape != (7,) or not np.all(np.isfinite(fixture_pose)) or
            not np.allclose(fixture_pose, se32cart(T_robot_socket), atol=1e-8)):
        raise ValueError("session socket collision pose differs from frozen pose")
    return T_robot_socket


def build_trial_scene_from_session(
    *, mode: TaskMode, shared_root: Path, calibration: SessionCalibration,
    key_pose_world: np.ndarray, max_axis_error_deg: float = 20.0,
) -> dict:
    """Create a fresh v8 key scene while retaining the frozen session socket.

    Reuses AutoDex's unchanged pose-to-scene conversion, with only the
    cylindrical local-z symmetry adaptation owned by this demo. The session
    base world contains measured table + socket, never a stale key target.
    This function is geometric preparation, not planning authorization.
    """
    root = Path(shared_root).expanduser().resolve()
    paths = AssetPaths(root, mode)
    validated_frozen_socket_pose(mode=mode, shared_root=root,
                                 calibration=calibration)
    c2r = validate_se3(calibration.record.get("c2r"), name="session C2R")
    fixed_world = calibration.collision_scene

    pose_world = validate_se3(key_pose_world, name="fresh key pose_world")
    if mode.family == "cylinder":
        robot_pose = validate_se3(np.linalg.inv(c2r) @ pose_world,
                                  name="key pose_robot")
        support_normal, support_offset = session_support_plane_robot(calibration)
        override = os.environ.get("PRECISION_KEY_TABLETOP_OVERRIDE")
        if override is not None:
            stems = {"end_down": "000", "side_down": "001"}
            if override not in stems:
                raise ValueError(
                    "PRECISION_KEY_TABLETOP_OVERRIDE must be end_down or side_down")
            support_stem = stems[override]
        else:
            # Resolve only the discrete upright/lying support class. The raw
            # multiview pose still owns every observable in-plane direction.
            support_stem = _support_height_tabletop_stem(
                robot_pose, object_root=paths.object_root,
                object_name=mode.key_object,
                support_normal_robot=support_normal,
                support_offset_robot_m=support_offset)
        robot_pose = _force_tabletop_stem_preserving_center(
            robot_pose, object_root=paths.object_root,
            object_name=mode.key_object, stem=support_stem,
            support_normal_robot=support_normal)
        # Retain the shared API without adding a cylinder pose-rejection gate.
        _ = max_axis_error_deg
        pose_world = validate_se3(c2r @ robot_pose, name="snapped key pose_world")
    elif mode.family != "square":
        raise ValueError(f"unsupported key family: {mode.family}")

    from src.execution.scene_cfg import pose_world_to_scene_cfg
    live_key_scene = pose_world_to_scene_cfg(
        pose_world, c2r, mode.key_object, obj_root=str(paths.object_root),
        tabletop_geometry=calibration.board)
    if live_key_scene.get("cuboid", {}).get("table") != fixed_world.get(
            "cuboid", {}).get("table"):
        raise ValueError("live key scene table differs from measured session table")
    target = live_key_scene.get("mesh", {}).get("target")
    if not isinstance(target, dict):
        raise ValueError("AutoDex did not construct a v8 key target")
    result = copy.deepcopy(fixed_world)
    result.setdefault("mesh", {})["target"] = target
    return result


def build_held_scene_from_trial(*, trial_scene: dict,
                                calibration: SessionCalibration,
                                socket_pose_robot: np.ndarray | None = None) -> dict:
    """Remove only the carried key; retain the session's socket and table.

    AutoDex's historical reset code constructs an empty mesh world after
    pickup. That would silently remove the fixed socket in this demo. Require
    the fresh trial to match the frozen session world exactly before making a
    detached-key scene for unchanged cuRobo planning primitives.
    """
    frozen = calibration.collision_scene
    if (not isinstance(trial_scene, dict) or
            not isinstance(trial_scene.get("mesh"), dict) or
            not isinstance(frozen, dict) or
            not isinstance(frozen.get("mesh"), dict) or
            not isinstance(frozen.get("cuboid"), dict)):
        raise ValueError("trial or frozen collision scene is incomplete")
    if "target" in frozen["mesh"] or "fixture_socket" not in frozen["mesh"]:
        raise ValueError("frozen world must contain socket but not carried key")
    if not isinstance(trial_scene["mesh"].get("target"), dict):
        raise ValueError("fresh trial has no key target")
    if (trial_scene.get("cuboid") != frozen["cuboid"] or
            {name: spec for name, spec in trial_scene["mesh"].items()
             if name != "target"} != frozen["mesh"]):
        raise ValueError("trial fixed obstacles differ from frozen session world")
    result = copy.deepcopy(frozen)
    if socket_pose_robot is not None:
        current = validate_se3(
            socket_pose_robot, name="online collision T_robot_socket")
        result["mesh"]["fixture_socket"]["pose"] = (
            se32cart(current).tolist())
    return result
