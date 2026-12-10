"""Place the cylindrical key at one requested campaign grid pose.

This is a thin campaign adapter around the existing AutoDex-v8 reset
preflight and stock Franka execution primitives.  It adds no candidate
policy: a freshly measured key pose is picked with the same eligible
Robotiq candidate catalogue, carried through the socket-aware reset planner,
released at the requested tabletop transform, and then recaptured before the
ordinary insertion preflight starts.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from autodex.utils.conversion import cart2se3
from autodex.utils.robot_config import FR3_CLEAR_VIEW
from autodex.utils.tabletop_geometry import table_surface_z

from .analytic_gripper import (
    KEY_AXIS_LOCAL, KEY_CENTER_LOCAL_M, KEY_END_EXCHANGE,
    classify_cylinder_tabletop,
)
from .assets import AssetPaths
from .geometry import validate_se3
from .live_key_trial import ObservedLiveKey
from .live_robot_state import LiveRobotState
from .original_pose_restoration import plan_original_pose_restoration
from .repose_artifacts import write_repose_preflight_artifacts
from .table_surface import (
    session_support_plane_robot,
)
from .world import build_trial_scene_from_session


POSES = ("upright", "lying_x", "lying_y")


class RecaptureKeyAfterCampaignPlacement(RuntimeError):
    """Internal control signal: placement completed, capture the key again."""


def _unit(value: np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite three-vector")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-10:
        raise ValueError(f"{name} must be non-zero")
    return vector / norm


def campaign_target_pose(
    *, shared_root: Path, mode, calibration, pose_name: str,
    center_xy_robot_m: tuple[float, float],
) -> tuple[str, np.ndarray]:
    """Return the exact tabletop transform for one 3-pose campaign cell.

    Cylinder end exchange and axial roll are symmetric.  ``lying_x`` and
    ``lying_y`` therefore differ only by the unoriented projection of the
    cylinder axis in the measured table plane.  XY always denotes the CAD
    centre, not the local mesh origin.
    """
    if pose_name not in POSES:
        raise ValueError(f"campaign pose must be one of {POSES}")
    xy = np.asarray(center_xy_robot_m, dtype=np.float64)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("campaign target centre XY must be finite")
    stem = "000" if pose_name == "upright" else "001"
    target = validate_se3(np.load(
        AssetPaths(Path(shared_root), mode).key_tabletop_dir / f"{stem}.npy",
        allow_pickle=False), name=f"campaign tabletop template {stem}")
    normal, _ = session_support_plane_robot(calibration)
    normal = _unit(normal, "table normal")
    if pose_name != "upright":
        # Robot X/Y projected into the measured table plane.  Choose the sign
        # closest to the current symmetric template and rotate about the
        # measured normal, not assumed world Z.
        reference = np.asarray(
            [1., 0., 0.] if pose_name == "lying_x" else [0., 1., 0.])
        desired = _unit(reference - normal * float(reference @ normal),
                        "campaign lying axis")
        current = target[:3, :3] @ KEY_AXIS_LOCAL
        current = _unit(current - normal * float(current @ normal),
                        "template lying axis")
        if float(current @ desired) < 0:
            desired = -desired
        cosine = float(np.clip(current @ desired, -1., 1.))
        sine = float(normal @ np.cross(current, desired))
        angle = math.atan2(sine, cosine)
        K = np.asarray([[0., -normal[2], normal[1]],
                        [normal[2], 0., -normal[0]],
                        [-normal[1], normal[0], 0.]])
        rotation = (np.eye(3) + math.sin(angle) * K +
                    (1. - math.cos(angle)) * (K @ K))
        target[:3, :3] = rotation @ target[:3, :3]
    center_offset = target[:3, :3] @ KEY_CENTER_LOCAL_M
    target[:2, 3] = xy - center_offset[:2]
    # Match the collision world used by AutoDex/cuRobo.  The commissioned
    # normal remains available for tabletop classification, but the stock
    # planning world intentionally represents an accepted tabletop as one
    # level cuboid at ``table_surface_z_m``.  Using the fitted slope here while
    # planning against that level cuboid can put a distant campaign target a
    # few millimetres inside the planner's table.
    mesh_path = AssetPaths(Path(shared_root), mode).raw_mesh(mode.key_object)
    import trimesh
    mesh = trimesh.load_mesh(mesh_path, process=False)
    rotated = np.asarray(mesh.vertices) @ target[:3, :3].T
    target[2, 3] = (
        float(table_surface_z(calibration.board))
        - float(np.min(rotated[:, 2])))
    return stem, validate_se3(target, name="campaign target T_robot_key")


def campaign_pose_error(
    *, measured_pose_robot: np.ndarray, target_pose_robot: np.ndarray,
    pose_name: str,
) -> dict:
    measured = validate_se3(measured_pose_robot, name="measured campaign key")
    target = validate_se3(target_pose_robot, name="target campaign key")
    measured_center = measured[:3, :3] @ KEY_CENTER_LOCAL_M + measured[:3, 3]
    target_center = target[:3, :3] @ KEY_CENTER_LOCAL_M + target[:3, 3]
    ma = _unit(measured[:3, :3] @ KEY_AXIS_LOCAL, "measured key axis")
    ta = _unit(target[:3, :3] @ KEY_AXIS_LOCAL, "target key axis")
    axis_error = math.degrees(math.acos(np.clip(abs(float(ma @ ta)), -1., 1.)))
    return {
        "pose_name": pose_name,
        "center_xy_error_m": float(np.linalg.norm(
            measured_center[:2] - target_center[:2])),
        "axis_error_deg": float(axis_error),
        "measured_center_robot_m": measured_center.tolist(),
        "target_center_robot_m": target_center.tolist(),
        "measured_axis_robot": ma.tolist(),
        "target_axis_robot": ta.tolist(),
    }


def preserve_upright_source_gauge(
    *, measured_pose_robot: np.ndarray, target_pose_robot: np.ndarray,
    table_normal_robot: np.ndarray,
) -> np.ndarray:
    """Keep the source cylinder gauge during upright-to-upright relocation."""
    measured = validate_se3(measured_pose_robot, name="measured upright key")
    target = validate_se3(target_pose_robot, name="upright target key")
    if classify_cylinder_tabletop(
            measured, table_normal_robot=table_normal_robot) != "end_down":
        return target.copy()
    source = measured.copy()
    measured_axis = source[:3, :3] @ KEY_AXIS_LOCAL
    target_axis = target[:3, :3] @ KEY_AXIS_LOCAL
    if float(measured_axis @ target_axis) < 0.0:
        source = source @ KEY_END_EXCHANGE
    target_center = target[:3, :3] @ KEY_CENTER_LOCAL_M + target[:3, 3]
    gauged = target.copy()
    gauged[:3, :3] = source[:3, :3]
    gauged[:3, 3] = target_center - gauged[:3, :3] @ KEY_CENTER_LOCAL_M
    return validate_se3(gauged, name="source-gauged upright target")


def _write(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


@dataclass
class CampaignKeyNormalizer:
    """Observation callback that executes at most one placement per capture."""

    live: object
    planner: object
    executor: object
    clear_view: object
    read_state: object
    limits: object
    motion_interlock: object
    capture_parameters: dict
    return_parameters: dict
    landing_parameters: dict
    pose_name: str
    center_xy_robot_m: tuple[float, float]
    position_tolerance_m: float = .04
    orientation_tolerance_deg: float = 30.
    restoration_height_cm: int = 12
    preferred_transfer_goal_arm_q: np.ndarray | None = None
    check_count: int = 0
    placement_count: int = 0

    @classmethod
    def from_environment(cls, **kwargs):
        pose = os.environ.get("PRECISION_CAMPAIGN_TARGET_POSE", "").strip()
        x = os.environ.get("PRECISION_CAMPAIGN_TARGET_X_M", "").strip()
        y = os.environ.get("PRECISION_CAMPAIGN_TARGET_Y_M", "").strip()
        if not pose and not x and not y:
            return None
        if pose not in POSES or not x or not y:
            raise ValueError("campaign target needs pose and finite X/Y")
        preferred_path = os.environ.get(
            "PRECISION_CAMPAIGN_PREFERRED_TRANSFER_GOAL_ARM_Q", "").strip()
        preferred = None
        if preferred_path:
            path = Path(preferred_path).expanduser().resolve()
            preferred = np.asarray(
                np.load(path, allow_pickle=False), dtype=np.float64)
            if preferred.shape != (7,) or not np.all(np.isfinite(preferred)):
                raise ValueError(
                    "campaign preferred transfer goal must contain 7 finite "
                    "Franka arm joints")
        return cls(
            **kwargs, pose_name=pose,
            center_xy_robot_m=(float(x), float(y)),
            position_tolerance_m=float(os.environ.get(
                "PRECISION_CAMPAIGN_POSITION_TOLERANCE_M", ".04")),
            orientation_tolerance_deg=float(os.environ.get(
                "PRECISION_CAMPAIGN_ORIENTATION_TOLERANCE_DEG", "30")),
            preferred_transfer_goal_arm_q=preferred,
        )

    def _measured_pose(self, runner, observed: ObservedLiveKey) -> np.ndarray:
        scene = build_trial_scene_from_session(
            mode=runner.mode, shared_root=runner.shared_root,
            calibration=runner.calibration,
            key_pose_world=observed.observation.pose_world,
            max_axis_error_deg=self.landing_parameters["max_pose_error_deg"])
        return validate_se3(cart2se3(np.asarray(
            scene["mesh"]["target"]["pose"], dtype=np.float64)),
            name="campaign measured T_robot_key")

    def __call__(self, observed: ObservedLiveKey) -> None:
        runner = self.live.opened.runner
        stem, target = campaign_target_pose(
            shared_root=runner.shared_root, mode=runner.mode,
            calibration=runner.calibration, pose_name=self.pose_name,
            center_xy_robot_m=self.center_xy_robot_m)
        measured = self._measured_pose(runner, observed)
        normal, _ = session_support_plane_robot(runner.calibration)
        source_tabletop_class = classify_cylinder_tabletop(
            measured, table_normal_robot=normal)
        upright_relocation = (
            self.pose_name == "upright" and source_tabletop_class == "end_down")
        placement_target = target
        if upright_relocation:
            target = preserve_upright_source_gauge(
                measured_pose_robot=measured, target_pose_robot=target,
                table_normal_robot=normal)
            placement_target = target
        elif self.pose_name == "upright":
            measured_center = (
                measured[:3, :3] @ KEY_CENTER_LOCAL_M + measured[:3, 3])
            _, placement_target = campaign_target_pose(
                shared_root=runner.shared_root, mode=runner.mode,
                calibration=runner.calibration, pose_name="upright",
                center_xy_robot_m=(
                    float(measured_center[0]), float(measured_center[1])))
        error = campaign_pose_error(
            measured_pose_robot=measured, target_pose_robot=target,
            pose_name=self.pose_name)
        root = Path(runner.output_dir) / "campaign_key_normalization"
        root.mkdir(exist_ok=True)
        check = root / f"check_{self.check_count:03d}.json"
        self.check_count += 1
        accepted = (error["center_xy_error_m"] <= self.position_tolerance_m and
                    error["axis_error_deg"] <= self.orientation_tolerance_deg)
        _write(check, {
            "schema": "precision_insertion_campaign_target_check_v1",
            **error, "target_pose_stem": stem,
            "target_pose_robot": target.tolist(),
            "position_tolerance_m": self.position_tolerance_m,
            "orientation_tolerance_deg": self.orientation_tolerance_deg,
            "accepted": accepted,
        })
        if accepted:
            return
        if self.motion_interlock() is not True:
            raise PermissionError("campaign placement motion interlock is closed")
        index = self.placement_count
        self.placement_count += 1
        folder = root / f"placement_{index:03d}"
        inputs = folder / "inputs"
        inputs.mkdir(parents=True, exist_ok=False)
        np.save(inputs / "key_pose_world.npy", observed.observation.pose_world)
        np.save(inputs / "live_start_q.npy", observed.state.full_q)
        if self.preferred_transfer_goal_arm_q is not None:
            np.save(
                inputs / "preferred_transfer_goal_arm_q.npy",
                np.asarray(self.preferred_transfer_goal_arm_q, dtype=np.float64))
        (inputs / "limits.json").write_text(
            json.dumps(vars(self.limits), indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        supported_release_height = (0.0 if upright_relocation else
                                    float(self.return_parameters["release_height_m"]))
        release_height_candidates = ((0.0,) if upright_relocation else
                                     (.005, .010, .015, .020))
        plan, scene = plan_original_pose_restoration(
            planner=self.planner, shared_root=runner.shared_root,
            mode=runner.mode, calibration=runner.calibration,
            catalog=runner.catalog, key_observation=observed.observation,
            measured_start_q=observed.state.full_q,
            start_q_timestamp_s=observed.state.sample_timestamp_s,
            max_state_skew_s=self.capture_parameters["max_key_state_skew_s"],
            target_pose_stem=stem, target_xy_robot_m=(0., 0.),
            target_pose_robot=placement_target,
            # Match the ordinary tracking/reset path: carry the key to the
            # supported tabletop pose, descend with force feedback, open
            # only at support contact, and then execute the planned vertical
            # exit. Campaign normalization must not turn this into an
            # airborne 5/10/15/20 mm drop because an upright cylinder can
            # tip after release even when the planned SE(3) target is exact.
            release_height_m=supported_release_height,
            # Upright-to-upright relocation opens only while table-supported.
            # Reorienting a lying key retains the commissioned 5/10/15/20 mm
            # fallback because its rigid lying grasp cannot reach table contact
            # without the hand colliding. A recapture verifies the result.
            release_height_candidates_m=release_height_candidates,
            release_height_cm=self.restoration_height_cm,
            max_pose_error_deg=self.landing_parameters["max_pose_error_deg"],
            minimum_rest_socket_clearance_m=self.landing_parameters[
                "minimum_rest_socket_clearance_m"],
            minimum_board_edge_clearance_m=self.landing_parameters[
                "minimum_board_edge_clearance_m"],
            minimum_release_key_clearance_m=self.return_parameters[
                "minimum_release_key_clearance_m"],
            retreat_goal_arm_q=np.asarray(FR3_CLEAR_VIEW, dtype=np.float64),
            limits=self.limits,
            preferred_transfer_goal_arm_q=(
                self.preferred_transfer_goal_arm_q))
        report_dir = write_repose_preflight_artifacts(
            result=plan, trial_scene=scene, output_dir=folder / "preflight",
            source_files={
                "session": runner.output_dir / "frozen_session_calibration.json",
                "catalog": runner.output_dir / "endpoint_catalog.json",
                "key_pose_world": inputs / "key_pose_world.npy",
                "live_start_q": inputs / "live_start_q.npy",
                "limits": inputs / "limits.json",
            })
        if plan.status != "nominal_reset_preflight_pass_drop_unobserved":
            raise RuntimeError(
                f"campaign key placement unavailable: {plan.status}; "
                f"report={report_dir / 'report.json'}")
        started = time.time()
        checkpoints = []
        try:
            self.executor.execute(
                plan.pickup_plan, planner=self.planner, scene_cfg=scene,
                skip_lift=True, start_from_current=True)
            squeezed = self.clear_view._verify_held_endpoint(
                np.asarray(plan.held_plan.lift_trajectory)[0],
                phase="campaign_pickup_squeeze")
            checkpoints.append({
                "name": "pickup_squeeze", "state": squeezed.to_record()})
            for name, path in (
                    ("held_lift", plan.held_plan.lift_trajectory),
                    ("held_transfer", plan.held_plan.transfer_trajectory)):
                self.clear_view._follow_autodex(np.asarray(path).copy())
                state = self.clear_view._verify_held_endpoint(
                    np.asarray(path)[-1], phase=f"campaign_{name}")
                checkpoints.append({"name": name, "state": state.to_record()})
            descent = np.asarray(plan.held_plan.descent_trajectory).copy()
            if plan.held_plan.release_height_m == 0:
                state = self.clear_view.follow_supported_descent(
                    descent, planner=self.planner)
            else:
                self.clear_view._follow_autodex(descent)
                state = self.clear_view._verify_held_endpoint(
                    descent[-1], phase="campaign_held_descent")
            checkpoints.append({"name": "held_descent", "state": state.to_record()})
            final = self.clear_view.finish_planned_release_exit_with_autodex(
                release_plan=plan.release_plan, evidence_sink=checkpoints)
            stopped = self.executor.stop_and_acknowledge()
            _write(folder / "execution.json", {
                "schema": "precision_insertion_campaign_key_placement_v1",
                "pose_name": self.pose_name,
                "target_center_xy_robot_m": list(self.center_xy_robot_m),
                "target_pose_robot": placement_target.tolist(),
                "campaign_final_target_pose_robot": target.tolist(),
                "preflight_report": str(report_dir / "report.json"),
                "started_at_s": started, "completed_at_s": time.time(),
                "checkpoints": checkpoints,
                "final_state": final.to_record(),
                "stop_acknowledgement": stopped,
            })
        except Exception as exc:
            try:
                stopped = self.executor.stop_and_acknowledge()
            except Exception as stop_exc:
                stopped = {"acknowledged": False, "error": str(stop_exc)}
            _write(folder / "execution_failure.json", {
                "error_type": type(exc).__name__, "error": str(exc),
                "stop_acknowledgement": stopped,
            })
            raise
        raise RecaptureKeyAfterCampaignPlacement(
            "campaign key placement completed; recapture requested")
