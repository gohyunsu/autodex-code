"""AutoDex-backed planning for bread transfer between arbitrary SE(3) holders.

The module keeps stock candidate collision/IK/approach planning and the
commissioned FR3/Robotiq executor contract.  It replaces only the stock
world-Z post-grasp lift with a measured source-holder-axis extraction, then
uses a target-holder-axis insertion and retreat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from precision_insertion.assets import selected_robot_urdf
from precision_insertion.axis_jacobian import plan_jacobian_axis_stroke
from precision_insertion.end_effector import end_effector_spec
from precision_insertion.planner_factory import selected_fr3_planner_config_options

from .targets import (
    BreadAlignment, BreadTopGrasp, BreadTransferGeometry,
    BreadTransferTargets, align_held_bread, build_top_grasp,
    build_transfer_targets,
)


def _pose7(transform: np.ndarray) -> list[float]:
    pose = np.asarray(transform, dtype=np.float64)
    xyzw = Rotation.from_matrix(pose[:3, :3]).as_quat()
    return [*pose[:3, 3].tolist(), float(xyzw[3]),
            float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def new_bread_planner(*, use_cuda_graph: bool = False):
    """Construct the commissioned FR3/Robotiq planner without a fake TaskMode."""
    from autodex.planner import GraspPlanner

    spec = end_effector_spec()
    if (spec.name, spec.robot_arm, spec.arm_dof) != (
            "robotiq_2f85", "franka", 7):
        raise ValueError(
            "bread transfer requires PRECISION_ROBOT_ARM=franka and "
            "PRECISION_END_EFFECTOR=robotiq_2f85")
    return GraspPlanner(
        **selected_fr3_planner_config_options(spec),
        hand=spec.planner_hand,
        robot_urdf_path=str(selected_robot_urdf()),
        use_cuda_graph=bool(use_cuda_graph),
    )


def build_bread_scene(
    *, base_cuboids: dict, bread_mesh: Path, holder_mesh: Path,
    T_robot_bread: np.ndarray, T_robot_source_holder: np.ndarray,
    T_robot_target_holder: np.ndarray,
) -> dict:
    """Build one multi-mesh scene; only ``target`` moves with the gripper."""
    bread_path = Path(bread_mesh).expanduser().resolve()
    holder_path = Path(holder_mesh).expanduser().resolve()
    if not bread_path.is_file() or not holder_path.is_file():
        raise FileNotFoundError("bread and holder collision meshes must exist")
    return {
        "cuboid": dict(base_cuboids),
        "mesh": {
            "target": {"file_path": str(bread_path),
                       "pose": _pose7(T_robot_bread)},
            "source_holder": {"file_path": str(holder_path),
                              "pose": _pose7(T_robot_source_holder)},
            "target_holder": {"file_path": str(holder_path),
                              "pose": _pose7(T_robot_target_holder)},
        },
    }


def _trajectory(result: Any, label: str) -> np.ndarray:
    trajectory = getattr(result, "trajectory", None)
    if not bool(getattr(result, "success", False)) or trajectory is None:
        detail = (getattr(result, "failure_code", None) or
                  getattr(result, "failure_detail", None) or "infeasible")
        raise RuntimeError(f"{label} preflight failed: {detail}")
    return np.asarray(trajectory, dtype=np.float32)


def _fixed_candidate(grasp: BreadTopGrasp, *, grasp_q: float) -> tuple:
    q = float(grasp_q)
    if not np.isfinite(q) or not 0.0 < q < 0.8:
        raise ValueError("Robotiq nominal bread grasp q must lie in (0, 0.8)")
    return (
        grasp.T_robot_hand[None],
        np.asarray([[0.0]], dtype=np.float32),
        np.asarray([[q]], dtype=np.float32),
        [("bread_transfer", "fixed_top_grasp", "000")],
        [np.asarray([0.0], dtype=np.float32)],
    )


@dataclass(frozen=True)
class BreadPreplacementCorrection:
    """Full-SE(3) correction from observed held bread to target bread pose."""

    alignment: BreadAlignment
    trajectory: np.ndarray

    def to_record(self) -> dict:
        return {
            "schema": "bread_preplacement_correction_v1",
            "frame_policy": "full_se3_no_table_normal_constraint",
            "translation_m":
                self.alignment.translation_m.tolist(),
            "rotation_angle_deg":
                self.alignment.rotation_angle_deg,
            "T_robot_bread_observed":
                self.alignment.T_robot_bread_observed.tolist(),
            "T_robot_bread_target":
                self.alignment.T_robot_bread_target.tolist(),
            "T_bread_hand_observed":
                self.alignment.T_bread_hand_observed.tolist(),
            "T_robot_hand_target":
                self.alignment.T_robot_hand_target.tolist(),
            "waypoints": int(len(self.trajectory)),
        }


def plan_preplacement_correction(
    *, planner, current_full_qpos: np.ndarray,
    T_robot_bread_observed: np.ndarray,
    T_robot_bread_target: np.ndarray, scene_cfg: dict,
) -> BreadPreplacementCorrection:
    """Plan one 6-DoF held-object correction at the target-holder mouth."""
    current = np.asarray(current_full_qpos, dtype=np.float32)
    if current.shape != (8,) or not np.all(np.isfinite(current)):
        raise ValueError("bread correction needs one finite FR3+Robotiq 8-vector")
    measured_hand = np.asarray(planner.fk_wrist(current), dtype=np.float64)
    alignment = align_held_bread(
        T_robot_bread_observed=T_robot_bread_observed,
        T_robot_hand_measured=measured_hand,
        T_robot_bread_target=T_robot_bread_target)
    result = planner.plan_cartesian_pose(
        current, alignment.T_robot_hand_target,
        scene_cfg=scene_cfg, include_obj_obstacle=False,
        return_result=True, lock_hand=True,
        timing_phase="bread_preplacement_correction")
    return BreadPreplacementCorrection(
        alignment=alignment,
        trajectory=_trajectory(result, "held bread preplacement correction"))


def plan_target_axis_descent(
    *, planner, start_full_qpos: np.ndarray, targets: BreadTransferTargets,
    scene_cfg: dict, axis_step_m: float = 0.002,
) -> np.ndarray:
    """Plan the final stroke from the current corrected preplacement state."""
    start = np.asarray(start_full_qpos, dtype=np.float32)
    start_wrist = planner.fk_wrist(start)
    end_wrist = np.asarray(start_wrist, dtype=np.float64).copy()
    end_wrist[:3, 3] += (
        targets.target_placement_axis_robot * targets.axial_travel_m)
    result = plan_jacobian_axis_stroke(
        planner, start, start_wrist, end_wrist,
        axis_robot=targets.target_placement_axis_robot,
        scene_cfg=scene_cfg, expected_travel_m=targets.axial_travel_m,
        step_m=axis_step_m, required_static_mesh_name="target_holder")
    return _trajectory(result, "target-holder-axis placement")


def plan_target_axis_retreat(
    *, planner, released_full_qpos: np.ndarray,
    targets: BreadTransferTargets, scene_cfg: dict,
    axis_step_m: float = 0.002,
) -> np.ndarray:
    """Plan open-gripper retreat opposite the measured holder axis."""
    start = np.asarray(released_full_qpos, dtype=np.float32)
    start_wrist = planner.fk_wrist(start)
    end_wrist = np.asarray(start_wrist, dtype=np.float64).copy()
    retreat_axis = -targets.target_placement_axis_robot
    end_wrist[:3, 3] += retreat_axis * targets.axial_travel_m
    result = plan_jacobian_axis_stroke(
        planner, start, start_wrist, end_wrist,
        axis_robot=retreat_axis, scene_cfg=scene_cfg,
        expected_travel_m=targets.axial_travel_m, step_m=axis_step_m,
        required_static_mesh_name="target_holder")
    return _trajectory(result, "post-release holder-axis retreat")


@dataclass(frozen=True)
class BreadTransferPlan:
    pickup: Any
    targets: BreadTransferTargets
    extraction: np.ndarray
    transfer: np.ndarray
    nominal_descent: np.ndarray
    nominal_retreat: np.ndarray
    retract: np.ndarray
    scene_pickup: dict
    scene_released: dict

    def to_record(self) -> dict:
        return {
            "schema": "bread_holder_transfer_plan_v1",
            "post_grasp_motion": "measured_source_holder_axis",
            "placement_motion": "measured_target_holder_axis",
            "selected_scene_info": list(self.pickup.scene_info),
            "targets": self.targets.to_record(),
            "waypoints": {
                "approach": int(len(self.pickup.traj)),
                "extraction": int(len(self.extraction)),
                "transfer": int(len(self.transfer)),
                "nominal_descent": int(len(self.nominal_descent)),
                "nominal_retreat": int(len(self.nominal_retreat)),
                "retract": int(len(self.retract)),
            },
            "pickup_timing": self.pickup.timing,
        }


def plan_bread_transfer(
    *, planner, start_full_qpos: np.ndarray, geometry: BreadTransferGeometry,
    base_cuboids: dict, bread_mesh: Path, holder_mesh: Path,
    T_robot_bread: np.ndarray, T_robot_source_holder: np.ndarray,
    T_robot_target_holder: np.ndarray, contact_height_m: float = 0.095,
    palm_to_contact_m: float = 0.145, pregrasp_offset_m: float = 0.04,
    nominal_grasp_q: float = 0.60, axis_step_m: float = 0.002,
) -> BreadTransferPlan:
    """Preflight pickup, axis extraction, transfer, placement and retreat."""
    start = np.asarray(start_full_qpos, dtype=np.float32)
    if start.shape != (8,) or not np.all(np.isfinite(start)):
        raise ValueError("bread planning needs one finite FR3+Robotiq 8-vector")
    top_grasp = build_top_grasp(
        T_robot_bread, contact_height_m=contact_height_m,
        palm_to_contact_m=palm_to_contact_m,
        pregrasp_offset_m=pregrasp_offset_m)
    targets = build_transfer_targets(
        geometry=geometry, T_robot_bread=T_robot_bread,
        T_robot_source_holder=T_robot_source_holder,
        T_robot_target_holder=T_robot_target_holder,
        T_bread_hand=top_grasp.T_bread_hand,
        pregrasp_offset_m=pregrasp_offset_m)
    scene = build_bread_scene(
        base_cuboids=base_cuboids, bread_mesh=bread_mesh,
        holder_mesh=holder_mesh, T_robot_bread=T_robot_bread,
        T_robot_source_holder=T_robot_source_holder,
        T_robot_target_holder=T_robot_target_holder)

    planner.set_start_state(start)
    pickup = planner.plan(
        scene, geometry.bread_object, "bread_fixed_v1",
        hand="robotiq_2f85", skip_done=False, success_only=False,
        candidate_override=_fixed_candidate(top_grasp, grasp_q=nominal_grasp_q),
        require_vertical_lift_preflight=False)
    if not pickup.success:
        raise RuntimeError("fixed bread top grasp did not pass approach preflight")

    grasp_start = np.asarray(pickup.traj[-1], dtype=np.float32).copy()
    grasp_start[7:] = np.asarray(pickup.grasp_pose, dtype=np.float32)
    extraction_start_wrist = planner.fk_wrist(grasp_start)
    extraction_end_wrist = extraction_start_wrist.copy()
    extraction_end_wrist[:3, 3] += (
        targets.source_outward_axis_robot * targets.axial_travel_m)
    extraction_result = plan_jacobian_axis_stroke(
        planner, grasp_start, extraction_start_wrist, extraction_end_wrist,
        axis_robot=targets.source_outward_axis_robot, scene_cfg=scene,
        expected_travel_m=targets.axial_travel_m, step_m=axis_step_m,
        required_static_mesh_name="source_holder")
    extraction = _trajectory(extraction_result, "source-holder-axis extraction")

    transfer_result = planner.plan_cartesian_pose(
        extraction[-1], targets.T_robot_hand_preplacement,
        scene_cfg=scene, include_obj_obstacle=False, return_result=True,
        lock_hand=True, timing_phase="bread_transfer_preflight")
    transfer = _trajectory(transfer_result, "held bread transfer")

    descent = plan_target_axis_descent(
        planner=planner, start_full_qpos=transfer[-1], targets=targets,
        scene_cfg=scene, axis_step_m=axis_step_m)

    scene_released = {
        "cuboid": dict(base_cuboids),
        "mesh": {
            "placed_bread": {"file_path": str(Path(bread_mesh).resolve()),
                             "pose": _pose7(targets.T_robot_bread_seated)},
            "source_holder": scene["mesh"]["source_holder"],
            "target_holder": scene["mesh"]["target_holder"],
        },
    }
    release_start = np.asarray(descent[-1], dtype=np.float32).copy()
    release_start[7:] = 0.0
    retreat = plan_target_axis_retreat(
        planner=planner, released_full_qpos=release_start, targets=targets,
        scene_cfg=scene_released, axis_step_m=axis_step_m)
    retract = planner.plan_js_to_init(
        scene_released, retreat[-1, :7],
        start_hand_qpos=np.asarray([0.0], dtype=np.float32))
    if retract is None:
        raise RuntimeError("post-release clear-view retract preflight failed")

    return BreadTransferPlan(
        pickup=pickup, targets=targets, extraction=extraction,
        transfer=transfer, nominal_descent=descent,
        nominal_retreat=retreat, retract=np.asarray(retract, dtype=np.float32),
        scene_pickup=scene, scene_released=scene_released)
