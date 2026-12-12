"""Observe, plan and execute held-key XY alignment in the *current* trial.

The key stays grasped. Each image estimates the key-face centre in the frozen
socket frame; a local Jacobian lateral move is followed by another image. The final
axial path is replanned from the measured corrected hold, never replayed from
the original pre-insertion joint state.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
from itertools import combinations
import json
import math
from typing import Mapping
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from .assets import AssetPaths
from .axis_jacobian import (
    plan_jacobian_linear_stroke, plan_jacobian_tip_axis_alignment,
)
from .endpoint import screen_grasp_endpoint
from .end_effector import end_effector_spec, full_dof_end_effector_spec
from .frame_provenance import verify_frame_metadata
from .geometry import normalize_se3, validate_se3
from .grounded_alignment import AlignmentLimits
from .live_robot_state import LiveRobotState
from .observer import LabeledFrame
from .path_audit import PathAuditLimits, _audit_held_geometry_samples
from .preflight import _path, plan_held_transfer_and_axial
from .raw_camera_capture import RawCameraCapture, verify_raw_camera_capture
from .retry_session import (
    _compute_grounded_alignment, _compute_sam_half_ellipse_alignment,
)
from .targets import InsertionTargets, build_rigid_insertion_targets
from .transfer_execution import verify_transfer_controller_result
from .visual_views import assessment_cameras
from .world import build_held_scene_from_trial, validated_frozen_socket_pose


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def current_socket_pose_robot(runner) -> np.ndarray:
    """Return online pose when the separate moving-socket mode supplies it."""
    value = getattr(runner, "_online_socket_pose_robot", None)
    if value is not None:
        return validate_se3(value, name="current online T_robot_socket")
    return validated_frozen_socket_pose(
        mode=runner.mode, shared_root=runner.shared_root,
        calibration=runner.calibration)


def current_tracked_key_pose_robot(
    runner, socket: np.ndarray, fallback: np.ndarray,
) -> np.ndarray:
    """Reconstruct the Dinf key pose from its tracked tip and unoriented axis."""
    alignment = getattr(runner, "_online_alignment", None)
    if not isinstance(alignment, Mapping):
        return validate_se3(fallback, name="fallback held key pose")
    tip_socket = np.asarray(alignment.get("tip_socket_m"), dtype=float)
    axis_socket = np.asarray(alignment.get("insertion_axis_socket"), dtype=float)
    if (tip_socket.shape != (3,) or axis_socket.shape != (3,) or
            not np.all(np.isfinite(tip_socket)) or
            not np.all(np.isfinite(axis_socket)) or
            np.linalg.norm(axis_socket) <= 1e-9):
        raise ValueError("online alignment lacks a finite key tip and axis")
    geometry = json.loads(AssetPaths(
        Path(runner.shared_root), runner.mode).task_geometry.read_text(
            encoding="utf-8"))
    key_frame = geometry["key_frame"]
    local_axis = np.asarray(key_frame["insertion_axis"], dtype=float)
    local_axis /= np.linalg.norm(local_axis)
    nominal = validate_se3(fallback, name="nominal held key pose")
    nominal_axis = nominal[:3, :3] @ local_axis
    observed_axis = socket[:3, :3] @ axis_socket
    observed_axis /= np.linalg.norm(observed_axis)
    cross = np.cross(nominal_axis, observed_axis)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(nominal_axis @ observed_axis, -1., 1.))
    if sine <= 1e-9:
        if cosine >= 0.:
            turn = np.eye(3)
        else:
            orthogonal = nominal[:3, 0]
            if abs(float(orthogonal @ nominal_axis)) > .9:
                orthogonal = nominal[:3, 1]
            orthogonal -= nominal_axis * float(orthogonal @ nominal_axis)
            orthogonal /= np.linalg.norm(orthogonal)
            turn = cv2.Rodrigues(orthogonal * math.pi)[0]
    else:
        turn = cv2.Rodrigues(
            cross / sine * math.atan2(sine, cosine))[0]
    result = np.eye(4)
    result[:3, :3] = turn @ nominal[:3, :3]
    tip_robot = (socket @ np.r_[tip_socket, 1.])[:3]
    tip_local = local_axis * float(key_frame["tip_z_m"])
    result[:3, 3] = tip_robot - result[:3, :3] @ tip_local
    return validate_se3(result, name="tracked T_robot_key")

def _write(path: Path, record: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return path


class CorrectedAxialPlanUnavailable(RuntimeError):
    """Both corrected insertion-depth plans failed before insertion motion."""

    def __init__(self, report_path: Path, status: str):
        self.report_path = Path(report_path)
        self.status = status
        super().__init__(f"corrected insertion plan failed: {status}")


class HeldXYPlanUnavailable(RuntimeError):
    """A held lateral plan failed before any XY motion was commanded."""

    def __init__(self, report_path: Path, status: str):
        self.report_path = Path(report_path)
        self.status = status
        super().__init__(f"held XY plan failed: {status}")


def choose_socket_frame_translation_move(
    alignment: dict, *, tolerance_m: float, max_step_m: float = .010,
    include_axis: bool = True, axis_tolerance_m: float | None = None,
) -> dict:
    """Choose a bounded translation toward the socket-frame preinsert tip.

    The first two components are lateral to the socket axis.  When
    include_axis is true, the third component also restores the nominal
    pre-insertion clearance.  Multiplication by the measured socket rotation
    happens in plan_and_execute_shift, so a tilted socket naturally produces
    a world-frame XYZ motion rather than a world-Z assumption.
    """
    if axis_tolerance_m is None:
        axis_tolerance_m = tolerance_m
    if not (math.isfinite(tolerance_m) and tolerance_m > 0 and
            math.isfinite(axis_tolerance_m) and axis_tolerance_m > 0 and
            math.isfinite(max_step_m) and max_step_m > 0):
        raise ValueError("translation target and step must be positive metres")
    inliers = alignment.get("inlier_cameras")
    status = alignment.get("status")
    n_views = (len(set(inliers)) if isinstance(inliers, list) else 0)
    metric = status == "diagnostic_metric_xy_correction" and n_views >= 2
    planar = status == "diagnostic_planar_xy_hypothesis" and n_views >= 1
    if not (metric or planar):
        return {
            "status": "not_metric_multiview",
            "xy_error_m": None,
            "axis_error_m": None,
            "translation_error_m": None,
            "increment_socket_m": None,
            "axis_increment_socket_m": None,
            "includes_axis": bool(include_axis),
        }
    xy = np.asarray(alignment.get("xy_correction_socket_m"), dtype=float)
    if xy.shape != (2,) or not np.all(np.isfinite(xy)):
        raise ValueError("calibrated alignment lacks finite socket XY")
    if include_axis:
        full = np.asarray(
            alignment.get("translation_correction_socket_m"), dtype=float)
        if not metric or full.shape != (3,) or not np.all(np.isfinite(full)):
            raise ValueError(
                "3D alignment lacks a finite socket-frame tip correction")
        if not np.allclose(full[:2], xy, atol=1e-9, rtol=0.):
            raise ValueError("3D and lateral socket corrections disagree")
    else:
        full = np.r_[xy, 0.]
    xy_error = float(np.linalg.norm(full[:2]))
    axis_error = abs(float(full[2]))
    error = float(np.linalg.norm(full))
    source = alignment.get("xy_source", "current_metric_multiview")
    xy_aligned = xy_error <= tolerance_m
    axis_aligned = not include_axis or axis_error <= axis_tolerance_m
    if xy_aligned and axis_aligned:
        return {
            "status": "aligned",
            "xy_error_m": xy_error,
            "axis_error_m": axis_error,
            "translation_error_m": error,
            "increment_socket_m": [0., 0.],
            "axis_increment_socket_m": 0.,
            "includes_axis": bool(include_axis),
            "source": source,
        }
    controlled = full.copy()
    if xy_aligned:
        controlled[:2] = 0.
    if axis_aligned:
        controlled[2] = 0.
    controlled_error = float(np.linalg.norm(controlled))
    step = controlled * min(1., max_step_m / controlled_error)
    return {
        "status": "shift",
        "xy_error_m": xy_error,
        "axis_error_m": axis_error,
        "translation_error_m": error,
        "increment_socket_m": step[:2].tolist(),
        "axis_increment_socket_m": float(step[2]),
        "includes_axis": bool(include_axis),
        "source": source,
    }


def choose_xy_move(alignment: dict, *, tolerance_m: float,
                   max_step_m: float = .010) -> dict:
    """Backward-compatible socket-plane-only correction selector."""
    return choose_socket_frame_translation_move(
        alignment, tolerance_m=tolerance_m, max_step_m=max_step_m,
        include_axis=False)


def select_same_trial_alignment(
    alignment: dict, *, source: str, max_axis_tilt_deg: float | None = None,
) -> dict:
    """Select endpoint/temporal or partial-cylinder pose for live control.

    The SAM observation already contains both estimates from the same pixels.
    ``partial_shape`` promotes a valid multiview cylinder fit to the ordinary
    XY/axis interface. If the fit is unavailable, the endpoint/temporal
    result is returned unchanged; missing shaft geometry is therefore not a
    new execution stop or task-failure condition.
    """
    if source not in {"endpoint", "partial_shape"}:
        raise ValueError(
            "same-trial alignment source must be endpoint or partial_shape")
    if (source == "partial_shape" and
            (max_axis_tilt_deg is None or
             not math.isfinite(max_axis_tilt_deg) or
             not 0 < max_axis_tilt_deg < 90)):
        raise ValueError("partial-shape model range needs a finite tilt limit")
    selected = dict(alignment)
    if source == "endpoint":
        selected["alignment_selection"] = {
            "requested": source, "selected": "endpoint_or_temporal",
            "reason": "configured_endpoint_source",
        }
        return selected
    shape = alignment.get("partial_shape_alignment")

    def fallback(reason: str, **evidence) -> dict:
        selected["alignment_selection"] = {
            "requested": source,
            "selected": "endpoint_or_temporal",
            "reason": reason,
            **evidence,
        }
        return selected

    if (not isinstance(shape, dict) or
            shape.get("status") != "diagnostic_partial_shape_pose"):
        return fallback("partial_shape_unavailable")
    cameras = shape.get("camera_ids")
    tip = np.asarray(shape.get("tip_socket_m"), dtype=float)
    axis = np.asarray(shape.get("insertion_axis_socket"), dtype=float)
    correction = np.asarray(
        shape.get("xy_correction_socket_m"), dtype=float)
    axis_norm = float(np.linalg.norm(axis))
    jacobian_rank = shape.get("jacobian_rank")
    axis_tilt_deg = shape.get("axis_tilt_deg")
    if (not isinstance(cameras, list) or len(set(cameras)) < 2 or
            tip.shape != (3,) or axis.shape != (3,) or
            correction.shape != (2,) or not np.all(np.isfinite(tip)) or
            not np.all(np.isfinite(axis)) or
            not np.all(np.isfinite(correction)) or axis_norm <= 1e-9 or
            type(jacobian_rank) is not int or
            not isinstance(axis_tilt_deg, (int, float)) or
            not math.isfinite(float(axis_tilt_deg))):
        return fallback("partial_shape_record_incomplete")
    # The four fitted variables are x, y, tilt_x and tilt_y.  A converged
    # optimizer does not imply that those variables were observable; only a
    # full-rank image Jacobian can supply a metric control target.  This is an
    # estimator-identifiability check, not a task-success or safety gate.
    if jacobian_rank < 4:
        return fallback(
            "partial_shape_pose_unobservable",
            jacobian_rank=jacobian_rank, required_jacobian_rank=4)
    # Reuse the already commissioned alignment-model range instead of adding
    # another threshold.  Saved occlusion failures produced formally
    # full-rank 34--55 degree fits; they are retained as diagnostics, while
    # live control continues through the endpoint/temporal path.  The trial
    # is not stopped.
    if float(axis_tilt_deg) > max_axis_tilt_deg:
        return fallback(
            "partial_shape_outside_alignment_model_range",
            axis_tilt_deg=float(axis_tilt_deg),
            max_axis_tilt_deg=float(max_axis_tilt_deg),
            jacobian_rank=jacobian_rank)
    selected.update({
        "status": "diagnostic_metric_xy_correction",
        "reason": "multiview_partial_cylinder_image_fit",
        "xy_source": "partial_cylinder_image_fit",
        "estimator": "sam3_partial_cylinder_image_fit",
        "inlier_cameras": list(cameras),
        "tip_socket_m": tip.tolist(),
        "insertion_axis_socket": (axis / axis_norm).tolist(),
        "xy_correction_socket_m": correction.tolist(),
        "xy_correction_norm_m": float(np.linalg.norm(correction)),
        "alignment_selection": {
            "requested": source, "selected": "partial_shape",
            "reason": "valid_multiview_partial_shape_pose",
            "axis_tilt_deg": float(axis_tilt_deg),
            "max_axis_tilt_deg": float(max_axis_tilt_deg),
            "jacobian_rank": jacobian_rank,
            "preserved_endpoint": {
                key: alignment.get(key) for key in (
                    "status", "reason", "xy_source", "estimator",
                    "inlier_cameras", "tip_socket_m",
                    "insertion_axis_socket", "xy_correction_socket_m")
            },
        },
    })
    return selected


def choose_key_axis_move(alignment: dict, *, tolerance_rad: float,
                         max_step_rad: float) -> dict:
    """Choose the symmetry-reduced cylinder tilt correction.

    Axial yaw is deliberately absent: for the cylindrical key it does not
    change the insertion geometry.  A valid multi-view shaft estimate gives
    the minimal socket-frame rotation that maps the observed key axis onto
    the insertion direction ``-Z``.  The step bound only discretizes the
    closed-loop motion; it is not an admission/failure threshold.
    """
    if (not math.isfinite(tolerance_rad) or tolerance_rad <= 0 or
            not math.isfinite(max_step_rad) or max_step_rad <= 0):
        raise ValueError("axis tolerance and step must be positive radians")
    cameras = alignment.get("inlier_cameras")
    axis = np.asarray(alignment.get("insertion_axis_socket"), dtype=float)
    tip = np.asarray(alignment.get("tip_socket_m"), dtype=float)
    if (not isinstance(cameras, list) or len(set(cameras)) < 2 or
            axis.shape != (3,) or tip.shape != (3,) or
            not np.all(np.isfinite(axis)) or not np.all(np.isfinite(tip)) or
            np.linalg.norm(axis) <= 1e-9):
        return {"status": "axis_unobserved", "axis_error_rad": None,
                "tilt_rotvec_socket_rad": None, "tip_socket_m": None}
    axis /= np.linalg.norm(axis)
    target = np.asarray(
        alignment.get("target_insertion_axis_socket", [0., 0., -1.]),
        dtype=float)
    if (target.shape != (3,) or not np.all(np.isfinite(target)) or
            np.linalg.norm(target) <= 1e-9):
        raise ValueError("alignment target axis must be a finite 3-vector")
    target /= np.linalg.norm(target)
    cross = np.cross(axis, target)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(axis @ target, -1., 1.))
    angle = math.atan2(sine, cosine)
    if angle <= tolerance_rad:
        rotvec = np.zeros(3)
        status = "axis_aligned"
    elif sine > 1e-9:
        rotvec = cross / sine * min(angle, max_step_rad)
        status = "tilt"
    else:
        # A 180-degree flip is not expected after the upright pickup, but the
        # minimum rotation is underdetermined. Do not invent an axis here;
        # the ordinary XY route remains usable.
        return {"status": "axis_unobserved", "axis_error_rad": angle,
                "tilt_rotvec_socket_rad": None,
                "tip_socket_m": tip.tolist()}
    return {
        "status": status,
        "axis_error_rad": angle,
        "axis_error_deg": math.degrees(angle),
        "tilt_rotvec_socket_rad": rotvec.tolist(),
        "tip_socket_m": tip.tolist(),
        "observed_axis_socket": axis.tolist(),
        "source": alignment.get("estimator", "multiview_tip_and_axis"),
    }


def _alignment_frame_inputs(
    bundle: Path, capture: RawCameraCapture | None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Reuse the just-written live pixels; verify saved pixels for replay."""
    if capture is None:
        report = verify_raw_camera_capture(bundle, phase="preinsert")
        images = {}
        for camera in assessment_cameras(report["frame_evidence"]):
            image = cv2.imread(str(bundle / "images" / f"{camera}.png"),
                               cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("preinsert camera image is missing")
            images[camera] = image
        return report["frame_evidence"], images

    # The lossless original/undistorted PNG write may still be running on the
    # NAS. Use the exact in-memory pixels immediately. The producer metadata
    # is checked without hashing the same decoded arrays a second time; the
    # concurrent writer performs the complete pixel/provenance verification,
    # and the caller joins it before accepting this observation or moving.
    rows = verify_frame_metadata(
        capture.acquisition_metadata, request_id=capture.request_id,
        frame_ids=capture.frame_ids)
    if set(rows) != set(capture.images_bgr):
        raise ValueError("live preinsert frames differ from capture metadata")
    return rows, dict(capture.images_bgr)


def measure_preinsert_xy(*, runner, raw_bundle: Path, backend,
                         alignment_limits: AlignmentLimits,
                         index: int, nominal_tip_height_error_m: float,
                         nominal_key_xy_shift_socket_m=(0., 0.),
                         nominal_key_axis_raise_socket_m: float = 0.,
                         xy_estimator: str = "vlm",
                         alignment_source: str = "endpoint",
                         sam_segmentor=None,
                         mvgotrack=None,
                         capture: RawCameraCapture | None = None,
                         pending_capture_write=None) -> dict:
    """Call the existing calibrated multiview tip/axis estimator on raw PNGs."""
    bundle = Path(raw_bundle).expanduser().resolve()
    calibration = runner.calibration.record["camera_calibration"]
    if xy_estimator == "mvgotrack":
        if mvgotrack is None:
            raise ValueError("MV-GoTrack estimator needs its live runtime")
        alignment = mvgotrack.measure(runner=runner)
        geometry_sha = _sha(AssetPaths(
            Path(runner.shared_root), runner.mode).task_geometry)
        observations = []
        mask_records = []
        tracker_pose = alignment.get("tracker_pose", {})
        cameras = sorted(tracker_pose.get("frame_ids", {}))
    else:
        rows, images = _alignment_frame_inputs(bundle, capture)
        cameras = assessment_cameras(rows)
        frames = []
        for camera in cameras:
            image = images[camera]
            frames.append(LabeledFrame(
                camera, "preinsert_hold", rows[camera]["timestamp_s"],
                Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))))
    if xy_estimator == "sam_half_ellipse":
        if sam_segmentor is None:
            raise ValueError("SAM half-ellipse needs its prepared ROI worker")
        geometry_sha, alignment, masks = _compute_sam_half_ellipse_alignment(
            mode=runner.mode, root=Path(runner.shared_root),
            calibration=runner.calibration,
            postlift_file=runner._postlift_report_path, frames=frames,
            frame_rows=rows, backend=backend, sam_segmentor=sam_segmentor,
            intrinsics_full=calibration["intrinsics_full"],
            extrinsics_full=calibration["extrinsics_full"],
            alignment_limits=alignment_limits, search_index=index,
            max_nominal_tip_height_error_m=nominal_tip_height_error_m,
            nominal_key_xy_shift_socket_m=nominal_key_xy_shift_socket_m,
            nominal_key_axis_raise_socket_m=nominal_key_axis_raise_socket_m,
            quorum_alignment_source=alignment_source)
        observations = []
        mask_records = []
        if masks:
            mask_dir = (Path(runner._attempt_dir) / "same_trial_xy" /
                        "observations" / f"{index:03d}_masks")
            mask_dir.mkdir(parents=True, exist_ok=False)
            for camera, png in sorted(masks.items()):
                path = mask_dir / f"{camera}.png"
                path.write_bytes(png)
                mask_records.append({"camera_id": camera, "path": str(path),
                                     "sha256": _sha(path)})
            for row in alignment.get("sam_half_ellipse_views", []):
                match = next((item for item in mask_records
                              if item["camera_id"] == row["camera_id"]), None)
                if match is not None:
                    row["mask_file"] = match["path"]
    elif xy_estimator == "vlm":
        geometry_sha, alignment, observations = _compute_grounded_alignment(
            mode=runner.mode, root=Path(runner.shared_root),
            calibration=runner.calibration,
            postlift_file=runner._postlift_report_path, frames=frames,
            intrinsics_full=calibration["intrinsics_full"],
            extrinsics_full=calibration["extrinsics_full"],
            backend=backend, alignment_limits=alignment_limits,
            axis_reference_key_z_m=None, roi_xyxy_by_camera=None,
            square_translation_only=False, search_index=index,
            max_nominal_tip_height_error_m=nominal_tip_height_error_m,
            nominal_key_xy_shift_socket_m=nominal_key_xy_shift_socket_m,
            nominal_key_axis_raise_socket_m=nominal_key_axis_raise_socket_m)
        mask_records = []
    elif xy_estimator != "mvgotrack":
        raise ValueError(
            "same-trial XY supports vlm, sam_half_ellipse or mvgotrack")
    if pending_capture_write is not None:
        if Path(pending_capture_write.output).resolve() != bundle:
            raise ValueError("pending capture writer belongs to another bundle")
        pending_capture_write.finish()
    return {
        "schema": "precision_insertion_same_trial_xy_observation_v1",
        "attempt_id": runner.active_attempt.attempt_id,
        "candidate_id": runner.active_attempt.candidate_id,
        "raw_bundle": str(bundle),
        "frame_source": ("just_saved_live_capture" if capture is not None
                         else "verified_saved_png"),
        "raw_manifest_sha256": _sha(bundle / "manifest.json"),
        "postlift_report_path": str(runner._postlift_report_path),
        "postlift_report_sha256": _sha(runner._postlift_report_path),
        "task_geometry_sha256": geometry_sha,
        "xy_estimator": xy_estimator,
        "nominal_key_xy_shift_socket_m": list(
            map(float, nominal_key_xy_shift_socket_m)),
        "nominal_key_axis_raise_socket_m": float(
            nominal_key_axis_raise_socket_m),
        "camera_input_policy": {
            "method": ("continuous_tracker_frames" if
                       xy_estimator == "mvgotrack" else
                       "all_available_checkpoint_views"),
            "camera_ids": list(cameras),
            "scope": "no_socket_residual_camera_selection",
        },
        "sam_mask_files": mask_records,
        "alignment": alignment,
        "vlm_observations": [item.to_record() for item in observations],
    }


def _held_wrist_goal(start_wrist: np.ndarray, key_origin_robot: np.ndarray,
                     socket: np.ndarray, increment_socket_m: np.ndarray,
                     axis_increment_socket_m: float,
                     yaw_increment_socket_rad: float,
                     tilt_rotvec_socket_rad=(0., 0., 0.)) -> np.ndarray:
    """Rotate the fixed grasp about the observed key tip, then translate it."""
    tilt = np.asarray(tilt_rotvec_socket_rad, dtype=float)
    if tilt.shape != (3,) or not np.all(np.isfinite(tilt)):
        raise ValueError("held-key tilt needs a finite socket-frame rotvec")
    rotvec_robot = (socket[:3, :3] @ tilt +
                    socket[:3, 2] * yaw_increment_socket_rad)
    turn, _ = cv2.Rodrigues(rotvec_robot)
    goal = start_wrist.copy()
    goal[:3, :3] = turn @ start_wrist[:3, :3]
    goal[:3, 3] = (
        key_origin_robot + turn @ (start_wrist[:3, 3] - key_origin_robot) +
        socket[:3, :2] @ increment_socket_m +
        socket[:3, 2] * axis_increment_socket_m)
    return goal


def rank_lateral_observation_offsets(*, runner, current_xy_socket_m,
                                     axis_raise_m: float,
                                     component_m: float) -> list[dict]:
    """Rank viewpoints by key/socket separation and camera-pair parallax.

    The pair score is minimum landmark separation times sine of the angle
    between viewing rays. It downweights nearly duplicate cameras without
    adding a pass/fail threshold. These are projected nominal tip positions,
    not measured key-tip pixels.
    A candidate still needs the normal held-path plan before any motion.
    """
    if not math.isfinite(component_m) or component_m <= 0:
        raise ValueError("observation lateral component must be positive")
    xy = np.asarray(current_xy_socket_m, float)
    if xy.shape != (2,) or not np.all(np.isfinite(xy)):
        raise ValueError("current nominal socket XY must be finite")
    socket = current_socket_pose_robot(runner)
    geometry = json.loads(AssetPaths(
        Path(runner.shared_root), runner.mode).task_geometry.read_text())
    key = runner._postlift_preflight.targets.T_robot_key_preinsert
    tip = key @ np.array([0., 0.,
                          float(geometry["key_frame"]["tip_z_m"]), 1.])
    tip[:3] += socket[:3, :2] @ xy + socket[:3, 2] * axis_raise_m
    rim = socket @ np.array([0., 0.,
                             float(geometry["socket_rim_z_m"]), 1.])
    camera_calibration = runner.calibration.record["camera_calibration"]
    c2r = np.asarray(runner.calibration.record["c2r"], float)
    projections = []
    for camera, intrinsics in camera_calibration["intrinsics_full"].items():
        extrinsic = camera_calibration["extrinsics_full"].get(camera)
        if extrinsic is None:
            continue
        camera_robot = np.asarray(extrinsic, float) @ c2r
        K = np.asarray(intrinsics["K_undist"], float)

        def project(point, camera_robot=camera_robot, K=K,
                    intrinsics=intrinsics):
            camera_point = camera_robot @ point
            if camera_point[2] <= 0:
                return None
            pixel = K @ camera_point[:3]
            pixel = pixel[:2] / pixel[2]
            if (pixel[0] < 0 or pixel[0] >= intrinsics["width"] or
                    pixel[1] < 0 or pixel[1] >= intrinsics["height"]):
                return None
            return pixel

        rim_pixel = project(rim)
        if rim_pixel is not None:
            camera_center = np.linalg.inv(camera_robot)[:3, 3]
            projections.append((camera, project, rim_pixel, camera_center))
    d = component_m
    offsets = ((d, -d), (-d, d), (d, d), (-d, -d),
               (d, 0.), (-d, 0.), (0., d), (0., -d))
    ranked = []
    for offset in offsets:
        moved = tip.copy()
        moved[:3] += socket[:3, :2] @ np.asarray(offset)
        separation = {}
        directions = {}
        for camera, project, rim_pixel, camera_center in projections:
            pixel = project(moved)
            if pixel is not None:
                separation[camera] = float(np.linalg.norm(pixel - rim_pixel))
                toward_camera = camera_center - moved[:3]
                directions[camera] = toward_camera / np.linalg.norm(
                    toward_camera)
        if len(separation) >= 2:
            pair_scores = [
                (min(separation[first], separation[second]) *
                 float(np.linalg.norm(np.cross(
                     directions[first], directions[second]))),
                 first, second)
                for first, second in combinations(sorted(separation), 2)]
            best_pair = max(pair_scores)
            ranked.append({
                "offset_socket_m": list(offset),
                "best_parallax_pair": [best_pair[1], best_pair[2]],
                "pair_separation_parallax_score_px": best_pair[0],
                "second_smallest_separation_px": sorted(
                    separation.values())[1],
                "projected_separation_px_by_camera": separation,
            })
    return sorted(ranked, key=lambda row: row[
        "pair_separation_parallax_score_px"], reverse=True)


def plan_and_execute_shift(*, runner, planner, adapter, read_state,
                           motion_interlock, limits, path_limits,
                           increment_socket_m, residual_socket_m,
                           residual_source: str,
                           index: int,
                           axis_increment_socket_m: float = 0.,
                           current_axis_raise_socket_m: float = 0.,
                           yaw_increment_socket_rad: float = 0.,
                           tilt_rotvec_socket_rad=(0., 0., 0.),
                           observed_tip_socket_m=None,
                           observed_axis_socket=None,
                           action_tag: str = "") -> Path:
    """Move the rigidly held key while leaving all hand joints fixed."""
    increment = np.asarray(increment_socket_m, dtype=float)
    if increment.shape != (2,) or not np.all(np.isfinite(increment)):
        raise ValueError("held XY increment must contain two finite metres")
    if not (math.isfinite(axis_increment_socket_m) and
            math.isfinite(current_axis_raise_socket_m) and
            math.isfinite(yaw_increment_socket_rad)):
        raise ValueError("held axis translation and yaw must be finite")
    tilt = np.asarray(tilt_rotvec_socket_rad, dtype=float)
    if tilt.shape != (3,) or not np.all(np.isfinite(tilt)):
        raise ValueError("held key tilt must contain three finite radians")
    observed_axis = (None if observed_axis_socket is None else
                     np.asarray(observed_axis_socket, dtype=float))
    if (observed_axis is not None and
            (observed_axis.shape != (3,) or
             not np.all(np.isfinite(observed_axis)) or
             np.linalg.norm(observed_axis) <= 1e-9)):
        raise ValueError("observed key axis needs three finite components")
    start = read_state()
    if not isinstance(start, LiveRobotState):
        raise TypeError("same-trial shift needs measured FR3/end-effector state")
    spec = end_effector_spec(start.end_effector)
    socket = current_socket_pose_robot(runner)
    start_wrist = validate_se3(planner.fk_wrist(start.full_q),
                               name="current measured wrist FK")
    residual = np.asarray(residual_socket_m, dtype=float)
    if residual.shape != (2,) or not np.all(np.isfinite(residual)):
        raise ValueError("held key residual must contain finite socket XY")
    original_targets = runner._postlift_preflight.targets
    if isinstance(getattr(runner, "_online_alignment", None), Mapping):
        dynamic_nominal = build_rigid_insertion_targets(
            mode=runner.mode, shared_root=runner.shared_root,
            calibration=runner.calibration,
            T_key_hand=original_targets.T_key_hand,
            xy_offset_socket_m=tuple(residual),
            cylinder_yaw_gauge_socket_rad=(
                original_targets.cylinder_yaw_gauge_socket_rad),
            target_depth_m=original_targets.target_depth_m,
            preinsert_clearance_m=(
                original_targets.preinsert_clearance_m +
                current_axis_raise_socket_m),
            T_robot_socket_override=socket)
        key_at_hold = current_tracked_key_pose_robot(
            runner, socket, dynamic_nominal.T_robot_key_preinsert)
    else:
        key_at_hold = original_targets.T_robot_key_preinsert.copy()
        key_at_hold[:3, 3] += (
            socket[:3, :2] @ residual +
            socket[:3, 2] * current_axis_raise_socket_m)

    def unavailable(status: str) -> None:
        action = ("_tilt" if np.linalg.norm(tilt) else
                  "_yaw" if yaw_increment_socket_rad else
                  "_axis" if axis_increment_socket_m else "")
        report = _write(
            Path(runner._attempt_dir) / "same_trial_xy" / "plan_failures" /
            f"{index:03d}{action}{'_' + action_tag if action_tag else ''}.json", {
                "schema": "precision_insertion_same_trial_xy_plan_failure_v1",
                "attempt_id": runner.active_attempt.attempt_id,
                "candidate_id": runner.active_attempt.candidate_id,
                "status": status,
                "measured_start": start.to_record(),
                "targets": {"T_robot_key_preinsert": key_at_hold.tolist()},
                "increment_socket_m": increment.tolist(),
                "axis_increment_socket_m": axis_increment_socket_m,
                "yaw_increment_socket_rad": yaw_increment_socket_rad,
                "tilt_rotvec_socket_rad": tilt.tolist(),
                "observed_tip_socket_m": observed_tip_socket_m,
                "observed_axis_socket": observed_axis_socket,
                "current_axis_raise_socket_m": current_axis_raise_socket_m,
                "residual_socket_xy_m": residual.tolist(),
                "residual_source": residual_source,
                "scope": "failed_plan_no_xy_command",
            })
        raise HeldXYPlanUnavailable(report, status)

    if observed_tip_socket_m is None:
        pivot = key_at_hold[:3, 3]
    else:
        tip_socket = np.asarray(observed_tip_socket_m, dtype=float)
        if tip_socket.shape != (3,) or not np.all(np.isfinite(tip_socket)):
            raise ValueError("observed key tip needs three finite socket metres")
        pivot = (socket @ np.r_[tip_socket, 1.])[:3]
    if observed_axis is not None:
        observed_axis /= np.linalg.norm(observed_axis)
        target_axis = np.array([0., 0., -1.])
        cross = np.cross(observed_axis, target_axis)
        sine = float(np.linalg.norm(cross))
        cosine = float(np.clip(observed_axis @ target_axis, -1., 1.))
        if sine > 1e-9:
            full_rotvec_socket = cross / sine * math.atan2(sine, cosine)
            full_turn_robot, _ = cv2.Rodrigues(
                socket[:3, :3] @ full_rotvec_socket)
            # ``full_turn_robot`` maps the observed shaft to the nominal
            # insertion shaft. Invert it about the observed tip to recover
            # the current key pose used by the rigid held-object path audit.
            key_at_hold[:3, :3] = (
                full_turn_robot.T @ key_at_hold[:3, :3])
            key_at_hold[:3, 3] = (
                pivot + full_turn_robot.T @ (key_at_hold[:3, 3] - pivot))
    held_relation = np.linalg.inv(key_at_hold) @ start_wrist
    goal = _held_wrist_goal(
        start_wrist, pivot, socket, increment,
        axis_increment_socket_m, yaw_increment_socket_rad, tilt)
    scene = build_held_scene_from_trial(
        trial_scene=runner._preflight.trial_scene,
        calibration=runner.calibration,
        socket_pose_robot=socket)
    pure_xy = (np.linalg.norm(increment) > 0 and
               axis_increment_socket_m == 0. and
               yaw_increment_socket_rad == 0. and
               np.linalg.norm(tilt) == 0.)
    tip_axis_correction = bool(np.linalg.norm(tilt) > 0.)
    linear_plan_timing = None
    planning_backend = "curobo_endpoint"
    if pure_xy:
        delta = goal[:3, 3] - start_wrist[:3, 3]
        distance = float(np.linalg.norm(delta))
        query = plan_jacobian_linear_stroke(
            planner, start.full_q, start_wrist, goal,
            direction_robot=delta / distance, scene_cfg=scene,
            expected_travel_m=distance, step_m=min(.001, distance))
        if not query.success or query.trajectory is None:
            # A local damped-Jacobian stroke can fail to converge for a
            # perfectly reachable several-millimetre correction near a
            # singular wrist pose.  The normal cuRobo endpoint planner is the
            # existing global alternative and the resulting path still goes
            # through the same rigid-held geometry audit below.
            linear_failure = query.failure_code or "held_xy_linear_unreachable"
            fallback = planner.plan_cartesian_pose(
                start.full_q, goal, scene_cfg=scene,
                include_obj_obstacle=False, return_result=True,
                lock_hand=True,
                timing_phase="precision_insertion_same_trial_xy_fallback")
            if not fallback.success or fallback.trajectory is None:
                unavailable(linear_failure)
            trajectory = _path(
                fallback.trajectory, "same-trial held XY fallback",
                start.full_q, start.full_q[spec.arm_dof:])
            segment_count = 1
            linear_plan_timing = {
                "jacobian": query.timing,
                "jacobian_failure_code": linear_failure,
            }
            planning_backend = "curobo_endpoint_after_damped_jacobian"
        else:
            trajectory = _path(query.trajectory, "same-trial held XY",
                               start.full_q, start.full_q[spec.arm_dof:])
            segment_count = len(query.step_records)
            linear_plan_timing = query.timing
            planning_backend = "damped_jacobian_linear"
    elif tip_axis_correction:
        translation = (socket[:3, :2] @ increment +
                       socket[:3, 2] * axis_increment_socket_m)
        query = plan_jacobian_tip_axis_alignment(
            planner, start.full_q, start_wrist,
            pivot_robot=pivot, translation_robot=translation,
            tilt_rotvec_robot=socket[:3, :3] @ tilt,
            scene_cfg=scene)
        if not query.success or query.trajectory is None:
            unavailable(query.failure_code or "held_tip_axis_unreachable")
        trajectory = _path(query.trajectory, "same-trial held tip/axis",
                           start.full_q, start.full_q[spec.arm_dof:])
        segment_count = len(query.step_records)
        linear_plan_timing = query.timing
        planning_backend = "damped_jacobian_tip_axis"
    else:
        query = planner.plan_cartesian_pose(
            start.full_q, goal, scene_cfg=scene,
            include_obj_obstacle=False, return_result=True, lock_hand=True,
            timing_phase="precision_insertion_same_trial_xy")
        if not query.success or query.trajectory is None:
            unavailable("held_xy_pose_unreachable")
        trajectory = _path(query.trajectory, "same-trial held XY",
                           start.full_q, start.full_q[spec.arm_dof:])
        segment_count = 1
    wrist = {"lateral": [validate_se3(planner.fk_wrist(q),
                    name=f"lateral FK[{i}]") for i, q in enumerate(trajectory)]}
    geometry_failures, distances, _ = _audit_held_geometry_samples(
        shared_root=Path(runner.shared_root), mode=runner.mode,
        calibration=runner.calibration, wrist=wrist,
        T_key_hand=held_relation, held_hand_q=start.full_q[spec.arm_dof:],
        minimum_hand_clearance_m=path_limits.minimum_hand_clearance_m,
        stop_on_first_failure=True, collision_only_if_clear=True,
        socket_pose_robot=socket)
    if geometry_failures:
        unavailable("held_xy_path_intersects_frozen_world")
    folder = (Path(runner._attempt_dir) / "same_trial_xy" / "shifts" /
              f"{index:03d}{'_' + action_tag if action_tag else ''}")
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "trajectory.npy"
    np.save(path, trajectory, allow_pickle=False)
    started = time.time()
    if motion_interlock() is not True:
        raise PermissionError("same-trial shift needs live motion opt-in")
    try:
        result = adapter.follow_transfer(
            trajectory.copy(), max_duration_s=limits.max_execution_duration_s,
            expected_hand_raw=start.hand_raw_commanded.copy(),
            trajectory_sha256=_sha(path))
        begun, completed, sources = verify_transfer_controller_result(
            result, trajectory_sha256=_sha(path), requested_at_s=started,
            max_execution_duration_s=limits.max_execution_duration_s)
        end = read_state()
        if not isinstance(end, LiveRobotState):
            raise RuntimeError("same-trial shift lacks measured endpoint")
    except Exception as exc:
        stop = adapter.stop_and_acknowledge()
        _write(folder / "failure.json", {
            "schema": "precision_insertion_same_trial_xy_shift_failure_v1",
            "attempt_id": runner.active_attempt.attempt_id,
            "error_type": type(exc).__name__, "error": str(exc),
            "stop_acknowledgement": stop,
        })
        raise
    end_wrist = validate_se3(planner.fk_wrist(end.full_q),
                             name="measured lateral end FK")
    pivot_in_hand = np.linalg.inv(start_wrist) @ np.r_[pivot, 1.]
    measured_key_delta = (end_wrist @ pivot_in_hand)[:3] - pivot
    measured_increment = socket[:3, :2].T @ measured_key_delta
    measured_axis_increment = float(socket[:3, 2] @ measured_key_delta)
    measured_turn = socket[:3, :3].T @ (
        end_wrist[:3, :3] @ start_wrist[:3, :3].T) @ socket[:3, :3]
    measured_rotvec_socket = cv2.Rodrigues(measured_turn)[0].reshape(3)
    return _write(folder / "report.json", {
        "schema": "precision_insertion_same_trial_xy_shift_v2",
        "attempt_id": runner.active_attempt.attempt_id,
        "candidate_id": runner.active_attempt.candidate_id,
        "increment_socket_m": increment.tolist(),
        "measured_increment_socket_m": measured_increment.tolist(),
        "axis_increment_socket_m": axis_increment_socket_m,
        "yaw_increment_socket_rad": yaw_increment_socket_rad,
        "tilt_rotvec_socket_rad": tilt.tolist(),
        "measured_rotvec_socket_rad": measured_rotvec_socket.tolist(),
        "observed_tip_socket_m": observed_tip_socket_m,
        "observed_axis_socket": observed_axis_socket,
        "measured_axis_increment_socket_m": measured_axis_increment,
        "current_axis_raise_socket_m": current_axis_raise_socket_m,
        "key_xy_socket_m": residual.tolist(),
        "residual_source": residual_source,
        "cartesian_target_segments": segment_count,
        "planning_backend": planning_backend,
        "linear_plan_timing": linear_plan_timing,
        "sampled_geometry_clear": True,
        "collision_screen_distances_m": distances,
        "trajectory_path": str(path),
        "trajectory_sha256": _sha(path),
        "start_state": start.to_record(), "end_state": end.to_record(),
        "started_at_s": begun, "completed_at_s": completed,
        "source_records": sources,
    })


def _shifted_targets(original: InsertionTargets, socket: np.ndarray,
                     total_xy: np.ndarray,
                     residual_xy: np.ndarray,
                     axis_raise_m: float = 0.) -> InsertionTargets:
    hand_delta = socket[:3, :2] @ total_xy
    key_delta = socket[:3, :2] @ residual_xy
    axis_delta = socket[:3, 2] * float(axis_raise_m)

    def moved(pose, delta):
        result = pose.copy()
        result[:3, 3] += delta
        return result

    shifted_key_preinsert = moved(
        original.T_robot_key_preinsert, key_delta + axis_delta)
    shifted_hand_preinsert = moved(
        original.T_robot_hand_preinsert, hand_delta + axis_delta)
    effective_relation = (np.linalg.inv(shifted_key_preinsert) @
                          shifted_hand_preinsert)
    return replace(
        original,
        T_key_hand=effective_relation,
        T_robot_key_preinsert=shifted_key_preinsert,
        T_robot_key_entry=moved(original.T_robot_key_entry, key_delta),
        T_robot_key_verification=moved(
            original.T_robot_key_verification, key_delta),
        T_robot_hand_preinsert=shifted_hand_preinsert,
        T_robot_hand_entry=moved(original.T_robot_hand_entry, hand_delta),
        T_robot_hand_verification=moved(
            original.T_robot_hand_verification, hand_delta),
        xy_offset_socket_m=tuple(np.asarray(
            original.xy_offset_socket_m) + residual_xy),
        preinsert_clearance_m=(
            original.preinsert_clearance_m + float(axis_raise_m)),
    )


def plan_corrected_axial_handoff(*, runner, planner,
                                path_limits: PathAuditLimits,
                                read_state, total_xy_m,
                                residual_xy_m,
                                residual_source: str,
                                fallback_depth_m: float,
                                observations: list[Path],
                                shifts: list[Path],
                                final_preinsert_bundle: Path,
                                axis_raise_m: float = 0.) -> Path:
    """Replan the socket-axis Jacobian stroke from the corrected live hold."""
    original = runner._postlift_preflight.targets
    if not isinstance(original, InsertionTargets):
        raise ValueError("same-trial mode needs the selected held-key target")
    total = np.asarray(total_xy_m, dtype=float)
    residual = np.asarray(residual_xy_m, dtype=float)
    if (total.shape != (2,) or residual.shape != (2,) or
            not np.all(np.isfinite(total)) or
            not np.all(np.isfinite(residual))):
        raise ValueError("same-trial XY values must contain finite metres")
    alignment_observed = not residual_source.startswith("nominal_")
    alignment_record = {
        "alignment_status": (
            "observed_closed_loop" if alignment_observed else
            "unobserved_default_nominal"),
        # The net measured wrist motion is physical evidence even when the
        # key end was not observed.  Keep it separate from an XY correction.
        "net_held_motion_socket_xy_m": total.tolist(),
        "total_xy_correction_socket_m": (
            total.tolist() if alignment_observed else None),
        "final_residual_socket_xy_m": (
            residual.tolist() if alignment_observed else None),
        "default_nominal_offset_socket_xy_m": (
            None if alignment_observed else residual.tolist()),
        "residual_source": residual_source,
    }
    socket = normalize_se3(
        current_socket_pose_robot(runner), name="current axial T_robot_socket")
    state = read_state()
    spec = (end_effector_spec(state.end_effector)
            if hasattr(state, "end_effector") else
            full_dof_end_effector_spec(len(state.full_q)))
    if not math.isfinite(axis_raise_m):
        raise ValueError("same-trial axial drift must be finite")
    measured_wrist = normalize_se3(
        planner.fk_wrist(state.full_q), name="corrected measured wrist FK")
    if isinstance(getattr(runner, "_online_alignment", None), Mapping):
        dynamic_nominal = build_rigid_insertion_targets(
            mode=runner.mode, shared_root=runner.shared_root,
            calibration=runner.calibration, T_key_hand=original.T_key_hand,
            xy_offset_socket_m=tuple(residual),
            cylinder_yaw_gauge_socket_rad=(
                original.cylinder_yaw_gauge_socket_rad),
            target_depth_m=original.target_depth_m,
            preinsert_clearance_m=(
                original.preinsert_clearance_m + axis_raise_m),
            T_robot_socket_override=socket)
        tracked_key = normalize_se3(
            current_tracked_key_pose_robot(
                runner, socket, dynamic_nominal.T_robot_key_preinsert),
            name="current tracked T_robot_key")
        relation = normalize_se3(
            np.linalg.inv(tracked_key) @ measured_wrist,
            name="current tracked T_key_hand")
        nominal_provisional = build_rigid_insertion_targets(
            mode=runner.mode, shared_root=runner.shared_root,
            calibration=runner.calibration, T_key_hand=relation,
            xy_offset_socket_m=tuple(residual),
            cylinder_yaw_gauge_socket_rad=(
                original.cylinder_yaw_gauge_socket_rad),
            target_depth_m=original.target_depth_m,
            preinsert_clearance_m=(
                original.preinsert_clearance_m + axis_raise_m),
            T_robot_socket_override=socket)
        geometry = json.loads(AssetPaths(
            runner.shared_root, runner.mode).task_geometry.read_text(
                encoding="utf-8"))
        entry = validate_se3(
            geometry["T_socket_key_entry"], name="T_socket_key_entry")
        local_axis = np.asarray(
            geometry["key_frame"]["insertion_axis"], dtype=float)
        local_axis /= np.linalg.norm(local_axis)
        tip_local = local_axis * float(geometry["key_frame"]["tip_z_m"])
        entry_tip_socket = (entry @ np.r_[tip_local, 1.])[:3]
        tracked_tip_socket = (
            np.linalg.inv(socket) @ tracked_key @ np.r_[tip_local, 1.])[:3]
        direction_socket = np.asarray(
            geometry["insertion_direction_socket"], dtype=float)
        effective_clearance = -float(
            np.dot(tracked_tip_socket - entry_tip_socket, direction_socket))
        if effective_clearance <= 0:
            raise ValueError("corrected hold has crossed the socket entry plane")
        insertion_axis = nominal_provisional.insertion_axis_robot
        key_entry = tracked_key.copy()
        key_entry[:3, 3] += effective_clearance * insertion_axis
        key_verification = key_entry.copy()
        key_verification[:3, 3] += (
            original.target_depth_m * insertion_axis)
        # Build the wrist stroke from the measured wrist itself. Tracker and
        # optimizer rotations are valid near-SE(3) estimates, but composing
        # their small numerical residue through T_key_hand can introduce a
        # lateral/rotational discrepancy at the axial planner exact-line
        # boundary. Translation along the measured socket axis is the same
        # rigid motion and preserves the observed grasp relation without
        # weakening that boundary.
        hand_entry = measured_wrist.copy()
        hand_entry[:3, 3] += effective_clearance * insertion_axis
        hand_verification = hand_entry.copy()
        hand_verification[:3, 3] += (
            original.target_depth_m * insertion_axis)
        provisional = replace(
            nominal_provisional,
            T_key_hand=relation,
            T_robot_key_preinsert=tracked_key,
            T_robot_key_entry=key_entry,
            T_robot_key_verification=key_verification,
            T_robot_hand_preinsert=measured_wrist,
            T_robot_hand_entry=hand_entry,
            T_robot_hand_verification=hand_verification,
            xy_offset_socket_m=(float(tracked_tip_socket[0]),
                                float(tracked_tip_socket[1])),
            preinsert_clearance_m=effective_clearance,
        )
        alignment_record["T_robot_socket"] = socket.tolist()
        alignment_record["T_robot_key_tracked"] = tracked_key.tolist()
        alignment_record["tracked_tip_socket_m"] = tracked_tip_socket.tolist()
    else:
        provisional = _shifted_targets(
            original, socket, total, residual, axis_raise_m)
        relation = normalize_se3(
            np.linalg.inv(provisional.T_robot_key_preinsert) @ measured_wrist,
            name="current measured T_key_hand")
        # Static-socket MV-GoTrack uses the same closed-loop corrections but
        # does not install ``_online_alignment`` (that mapping belongs to the
        # separate moving-socket mode). Anchor the axial continuation to the
        # measured stopped wrist here as well. Reconstructing the hand pose
        # from accumulated Cartesian increments leaves small FK/controller
        # residuals and makes ``start_at_preinsert`` reject an otherwise
        # converged correction before any insertion command is sent.
        entry_delta = (provisional.T_robot_key_entry[:3, 3] -
                       provisional.T_robot_key_preinsert[:3, 3])
        verification_delta = (
            provisional.T_robot_key_verification[:3, 3] -
            provisional.T_robot_key_preinsert[:3, 3])
        hand_entry = measured_wrist.copy()
        hand_entry[:3, 3] += entry_delta
        hand_verification = measured_wrist.copy()
        hand_verification[:3, 3] += verification_delta
        provisional = replace(
            provisional,
            T_key_hand=relation,
            T_robot_hand_preinsert=measured_wrist,
            T_robot_hand_entry=hand_entry,
            T_robot_hand_verification=hand_verification,
        )
        alignment_record["axial_start_pose_source"] = (
            "measured_wrist_after_static_socket_tracking")
    if provisional.preinsert_clearance_m <= 0:
        raise ValueError("corrected hold has crossed the socket entry plane")
    alignment_record.update({
        "measured_axis_raise_socket_m": float(axis_raise_m),
        "effective_preinsert_clearance_m": float(
            provisional.preinsert_clearance_m),
    })
    folder = (Path(runner._attempt_dir) / "guarded_axial_handoffs" /
              f"{runner._guarded_axial_index:03d}")
    folder.mkdir(parents=True, exist_ok=False)
    candidate_dir = (AssetPaths(runner.shared_root, runner.mode).candidate_dir /
                     Path(*runner._preflight.selected_candidate_key))
    depth_attempts = []

    def attempt_depth(depth_m: float):
        key_verification = provisional.T_robot_key_entry.copy()
        key_verification[:3, 3] += depth_m * provisional.insertion_axis_robot
        hand_verification = provisional.T_robot_hand_entry.copy()
        hand_verification[:3, 3] += (
            depth_m * provisional.insertion_axis_robot)
        targets = replace(
            provisional,
            T_robot_key_verification=key_verification,
            T_robot_hand_verification=hand_verification,
        )
        endpoint = screen_grasp_endpoint(
            shared_root=runner.shared_root, mode=runner.mode,
            candidate_dir=candidate_dir,
            minimum_hand_clearance_m=path_limits.minimum_hand_clearance_m,
            xy_offset_socket_m=targets.xy_offset_socket_m,
            T_key_hand_override=relation,
            hand_poses_override={"measured_hold": state.full_q[spec.arm_dof:]},
            override_source="same_trial_corrected_XY_measured_wrist",
            cylinder_yaw_gauge_socket_rad=(
                targets.cylinder_yaw_gauge_socket_rad),
            verification_depth_m=depth_m,
            T_socket_key_override=(
                np.linalg.inv(socket) @ targets.T_robot_key_verification))
        if not np.allclose(
                endpoint["T_socket_key_tested"],
                np.linalg.inv(socket) @ targets.T_robot_key_verification,
                atol=1e-8, rtol=0):
            raise ValueError("corrected endpoint and axial goal differ")
        if endpoint["endpoint_pass"] is not True:
            return targets, endpoint, None, "endpoint_rejected"
        planned = plan_held_transfer_and_axial(
            planner=planner, trial_scene=runner._preflight.trial_scene,
            shared_root=runner.shared_root, calibration=runner.calibration,
            socket_pose_robot=socket,
            targets=targets, start_q=state.full_q,
            held_hand_q=state.full_q[spec.arm_dof:], held_hand_source="measured",
            limits=path_limits, axial_waypoint_step_m=.005,
            start_at_preinsert=True, exact_distances=False,
            observed_held_target=True)
        if not planned.sampled_planning_pass or planned.axial_trajectory is None:
            return targets, endpoint, planned, planned.status
        return targets, endpoint, planned, "sampled_planning_pass"

    requested_depth = runner.mode.target_depth_m
    if (not math.isfinite(fallback_depth_m) or fallback_depth_m <= 0 or
            fallback_depth_m >= requested_depth):
        raise ValueError(
            "corrected axial fallback depth must be below target depth")
    targets, endpoint, planned, status = attempt_depth(requested_depth)
    depth_attempts.append({
        "target_depth_m": requested_depth, "status": status,
        "endpoint_pass": endpoint["endpoint_pass"],
        "planning": None if planned is None else planned.to_record(),
    })
    if status != "sampled_planning_pass":
        targets, endpoint, planned, status = attempt_depth(fallback_depth_m)
        depth_attempts.append({
            "target_depth_m": fallback_depth_m, "status": status,
            "endpoint_pass": endpoint["endpoint_pass"],
            "planning": None if planned is None else planned.to_record(),
        })
    if status != "sampled_planning_pass" or planned is None:
        failed_depth = depth_attempts[-1]["target_depth_m"]
        failure = _write(folder / "plan_failure.json", {
            "schema": "precision_insertion_same_trial_axial_plan_failure_v1",
            "attempt_id": runner.active_attempt.attempt_id,
            "candidate_id": runner.active_attempt.candidate_id,
            "status": f"corrected_{int(failed_depth * 1000)}mm_{status}",
            "measured_start": state.to_record(),
            **alignment_record,
            "targets": targets.to_record(),
            "endpoint": endpoint,
            "planning": None if planned is None else planned.to_record(),
            "depth_attempts": depth_attempts,
            "scope": "failed_plan_no_insertion_command",
        })
        raise CorrectedAxialPlanUnavailable(failure, status)
    used_fallback = not math.isclose(
        targets.target_depth_m, requested_depth, rel_tol=0, abs_tol=1e-9)
    archive = folder / "planned_trajectories.npz"
    np.savez_compressed(archive, axial=planned.axial_trajectory)
    report = _write(folder / "report.json", {
        "schema": "precision_insertion_same_trial_axial_handoff_v1",
        "attempt_id": runner.active_attempt.attempt_id,
        "candidate_id": runner.active_attempt.candidate_id,
        "session_calibration_sha256": runner.session_sha256,
        "mode": targets.to_record()["mode"],
        "postlift_report_path": str(runner._postlift_report_path),
        "postlift_report_sha256": _sha(runner._postlift_report_path),
        "preinsert_report_path": str(runner._preinsert_report_path),
        "preinsert_report_sha256": _sha(runner._preinsert_report_path),
        "final_preinsert_bundle_path": str(final_preinsert_bundle),
        "final_preinsert_manifest_sha256": _sha(
            final_preinsert_bundle / "manifest.json"),
        "trajectory_archive_path": str(archive),
        "trajectory_archive_sha256": _sha(archive),
        "axial_start_q": planned.axial_trajectory[0].tolist(),
        "axial_end_q": planned.axial_trajectory[-1].tolist(),
        "axial_sample_count": len(planned.axial_trajectory),
        "target_depth_m": targets.target_depth_m,
        "requested_target_depth_m": requested_depth,
        "depth_fallback": {
            "used": used_fallback,
            "fallback_target_depth_m": fallback_depth_m,
            "trigger": (depth_attempts[0]["status"] if used_fallback else None),
            "attempts": depth_attempts,
        },
        "measured_start": state.to_record(),
        "end_effector": getattr(state, "end_effector", "inspire"),
        "decision_timestamp_s": time.time(),
        **alignment_record,
        "held_relation_scope": (
            "observed_key_XY_and_measured_wrist_with_nominal_key_orientation"
            if alignment_observed else
            "default_nominal_key_pose_and_measured_wrist_no_observed_key_tip"),
        "inserted_key_pose_robot": targets.T_robot_key_verification.tolist(),
        "targets": targets.to_record(),
        "endpoint": endpoint,
        "planning": planned.to_record(),
        "observations": [{"path": str(path), "sha256": _sha(path)}
                         for path in observations],
        "shifts": [{"path": str(path), "sha256": _sha(path)}
                   for path in shifts],
        "scope": "same_trial_replanned_axial_path_not_physical_key_depth",
        "robot_ready": False,
    })
    runner._guarded_axial_index += 1
    return report


def verify_same_trial_axial_handoff(path: Path) -> dict:
    """Verify the corrected path and its original and intermediate evidence."""
    source = Path(path).expanduser().resolve()
    record = json.loads(source.read_text(encoding="utf-8"))
    if (record.get("schema") != "precision_insertion_same_trial_axial_handoff_v1"
            or record.get("robot_ready") is not False or
            record.get("scope") !=
            "same_trial_replanned_axial_path_not_physical_key_depth"):
        raise ValueError("invalid same-trial axial handoff")
    for name in ("postlift", "preinsert"):
        file = Path(record[f"{name}_report_path"])
        if _sha(file) != record[f"{name}_report_sha256"]:
            raise ValueError(f"same-trial {name} source changed")
    if _sha(Path(record["final_preinsert_bundle_path"]) / "manifest.json") != (
            record["final_preinsert_manifest_sha256"]):
        raise ValueError("same-trial final preinsert capture changed")
    for kind in ("observations", "shifts"):
        for entry in record[kind]:
            if _sha(Path(entry["path"])) != entry["sha256"]:
                raise ValueError(f"same-trial {kind} source changed")
    archive = Path(record["trajectory_archive_path"])
    if archive.parent != source.parent or _sha(archive) != record[
            "trajectory_archive_sha256"]:
        raise ValueError("same-trial axial archive changed")
    with np.load(archive, allow_pickle=False) as arrays:
        axial = np.asarray(arrays["axial"], dtype=float)
    # Reports produced before the runtime fallback always represented the
    # canonical 20 mm target and did not repeat its depth at the top level.
    # Keep those immutable episode records replayable.
    if "target_depth_m" in record:
        depth = float(record.get("target_depth_m", float("nan")))
        supported_depth = any(math.isclose(
            depth, expected, rel_tol=0, abs_tol=1e-9)
            for expected in (.010, .020))
        fallback = record.get("depth_fallback")
        expected_fallback = math.isclose(
            depth, .010, rel_tol=0, abs_tol=1e-9)
        target_depth = record.get("targets", {}).get(
            "effective_target_depth_m")
        endpoint_depth = record.get("endpoint", {}).get(
            "verification_depth_m")
        if (not supported_depth or
                type(target_depth) not in (int, float) or
                not math.isclose(target_depth, depth, rel_tol=0,
                                 abs_tol=1e-9) or
                type(endpoint_depth) not in (int, float) or
                not math.isclose(endpoint_depth, depth, rel_tol=0,
                                 abs_tol=1e-9) or
                not isinstance(fallback, dict) or
                fallback.get("used") is not expected_fallback):
            raise ValueError(
                "same-trial axial handoff has inconsistent target depth")
    end_effector = record.get("end_effector")
    spec = (end_effector_spec(end_effector)
            if isinstance(end_effector, str) else
            full_dof_end_effector_spec(axial.shape[1]))
    hand_dof = len(record["measured_start"]["full_q"]) - spec.arm_dof
    expected_hand_dof = spec.hand_dof
    if (hand_dof != expected_hand_dof or
            axial.shape != (record["axial_sample_count"], spec.arm_dof + hand_dof) or
            not np.array_equal(axial[0], record["axial_start_q"]) or
            not np.array_equal(axial[-1], record["axial_end_q"]) or
            not np.allclose(axial[0], record["measured_start"]["full_q"],
                            atol=1e-4, rtol=0) or
            record["planning"]["sampled_planning_pass"] is not True or
            record["planning"]["sampled_held_path_audit"]["sampled_clear"]
            is not True):
        raise ValueError("same-trial axial plan differs from its measured start")
    return record
