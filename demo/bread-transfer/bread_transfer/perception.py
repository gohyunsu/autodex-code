"""Object-generic multi-view CAD pose refinement for bread transfer.

This is a thin semantic wrapper around the same AutoDex SAM/FoundPose,
cross-view IoU selection and joint silhouette refinement used by precision
insertion. It deliberately has no tabletop, upright or support-plane branch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from precision_insertion.geometry import validate_se3
from precision_insertion.live_capture import collect_socket_capture
from precision_insertion.perception_evidence import (
    SocketViewLimits,
    admit_socket_capture,
)
from precision_insertion.socket_refinement import refine_socket_capture


@dataclass(frozen=True)
class RigidObjectPose:
    role: str
    object_name: str
    prompt: str
    pose_world: np.ndarray
    pose_robot: np.ndarray
    capture_id: str
    request_id: int
    selected_camera_id: str
    accepted_camera_ids: tuple[str, ...]
    per_view_iou: dict[str, float]
    source_capture_dir: Path
    evidence_dir: Path | None = None

    def to_record(self) -> dict:
        return {
            "schema": "bread_transfer_rigid_object_pose_v1",
            "role": self.role,
            "object_name": self.object_name,
            "prompt": self.prompt,
            "pose_world": self.pose_world.tolist(),
            "pose_robot": self.pose_robot.tolist(),
            "capture_id": self.capture_id,
            "request_id": self.request_id,
            "selected_camera_id": self.selected_camera_id,
            "accepted_camera_ids": list(self.accepted_camera_ids),
            "per_view_iou": self.per_view_iou,
            "source_capture_dir": str(self.source_capture_dir),
            "evidence_dir": (None if self.evidence_dir is None else
                             str(self.evidence_dir)),
            "pose_policy": (
                "full_se3_multiview_cad_no_table_normal_constraint"),
        }


def collect_and_refine_rigid_object(
    *,
    role: str,
    object_name: str,
    prompt: str,
    raw_mesh: Path,
    foundpose_assets_root: Path,
    init_orchestrator,
    daemon_raw_mesh: Path | None = None,
    daemon_foundpose_assets_root: Path | None = None,
    intrinsics_full: dict,
    extrinsics_full: dict,
    image_hw: tuple[int, int],
    robot_from_world: np.ndarray,
    capture_id: str,
    capture_root: Path,
    calibrated_camera_ids: set[str],
    acquisition_metadata_for_request,
    view_limits: SocketViewLimits,
    timeout_s: float,
    image_write_timeout_s: float,
    minimum_refined_iou: float,
    perception_mode: str = "ignore_sil_loss",
    silhouette_iterations: int = 100,
    silhouette_loss_threshold: float = 0.003,
    evidence_output_dir: Path | None = None,
) -> RigidObjectPose:
    """Measure one named physical instance as an unconstrained full SE(3).

    Identical holders are measured with separate role-specific prompts. The
    same holder CAD and FoundPose representation are reused; only the instance
    mask differs.
    """
    if role not in {"bread", "source_holder", "target_holder"}:
        raise ValueError("unknown bread-transfer object role")
    mesh = Path(raw_mesh).expanduser().resolve()
    assets = Path(foundpose_assets_root).expanduser().resolve()
    daemon_mesh = (mesh if daemon_raw_mesh is None else
                   Path(daemon_raw_mesh).expanduser())
    daemon_assets = (assets if daemon_foundpose_assets_root is None else
                     Path(daemon_foundpose_assets_root).expanduser())
    repre = assets / "object_repre" / "v1" / object_name / "1" / "repre.pth"
    if not mesh.is_file():
        raise FileNotFoundError(mesh)
    if not repre.is_file():
        raise FileNotFoundError(repre)
    if (set(intrinsics_full) != set(calibrated_camera_ids) or
            set(extrinsics_full) != set(calibrated_camera_ids)):
        raise ValueError("bread-transfer cameras differ from calibration")

    # The same live camera session switches CAD identities between bread and
    # two holder instances.  Prepare the local silhouette renderer, then send
    # the matching mesh and FoundPose representation to Capture4 before every
    # object-type transition.  Role-specific prompts distinguish the two
    # physically identical holders without changing their CAD model.
    from precision_insertion.silhouette_compat import prepare_precision_silhouette
    prepare_precision_silhouette(
        init_orchestrator=init_orchestrator,
        object_name=object_name, raw_mesh=mesh)
    if getattr(init_orchestrator, "obj_name", None) != object_name:
        init_orchestrator.init_object(
            obj_name=object_name, mesh_path=str(daemon_mesh),
            assets_root=str(daemon_assets), intrinsics_full=intrinsics_full,
            extrinsics_full=extrinsics_full, image_hw=image_hw,
            mode="live", load_silhouette=False)

    robot_from_world = validate_se3(
        robot_from_world, name="T_robot_world for bread transfer")
    capture = collect_socket_capture(
        init_orchestrator=init_orchestrator,
        socket_object=object_name,
        capture_id=capture_id,
        socket_prompt=prompt,
        capture_root=capture_root,
        calibrated_camera_ids=calibrated_camera_ids,
        acquisition_metadata_for_request=acquisition_metadata_for_request,
        timeout_s=timeout_s,
        image_write_timeout_s=image_write_timeout_s)
    admission = admit_socket_capture(
        capture_id=capture.capture_id,
        masks=capture.masks,
        poses=capture.poses,
        frame_timestamps_s=capture.frame_timestamps_s,
        frame_timestamp_source=capture.frame_timestamp_source,
        calibrated_camera_ids=calibrated_camera_ids,
        limits=view_limits)
    refined = refine_socket_capture(
        capture=capture,
        admission=admission,
        init_orchestrator=init_orchestrator,
        socket_object=object_name,
        raw_mesh=raw_mesh,
        minimum_refined_iou=minimum_refined_iou,
        silhouette_iterations=silhouette_iterations,
        silhouette_loss_threshold=silhouette_loss_threshold,
        perception_mode=perception_mode)
    pose_world = validate_se3(
        refined.pose_world, name=f"{role} refined world pose")
    pose_robot = validate_se3(
        robot_from_world @ pose_world,
        name=f"{role} refined robot pose")
    evidence_dir = None
    if evidence_output_dir is not None:
        evidence_dir = Path(evidence_output_dir).expanduser().resolve()
        evidence_dir.mkdir(parents=True, exist_ok=False)
        stock = getattr(init_orchestrator, "stock", init_orchestrator)
        renderer = getattr(stock, "_sil", None)
        if renderer is None:
            raise RuntimeError("CAD pose evidence needs the bound silhouette renderer")
        from autodex.perception.pose_select import _render_silhouette
        for serial, frame in capture.images_bgr.items():
            mask = np.asarray(capture.masks[serial]["mask"], dtype=bool)
            overlay = np.asarray(frame).copy()
            overlay[mask] = np.clip(
                0.55 * overlay[mask] + 0.45 * np.array([0, 255, 0]),
                0, 255).astype(np.uint8)
            cad_mask = _render_silhouette(
                pose_world,
                stock.intrinsics_undist[serial],
                stock.extrinsics[serial],
                stock.H,
                stock.W,
                renderer.glctx,
                renderer.mesh_tensors,
            )
            cad_overlay = np.asarray(frame).copy()
            cad_overlay[cad_mask] = np.clip(
                0.62 * cad_overlay[cad_mask] +
                0.38 * np.array([255, 220, 0]),
                0, 255).astype(np.uint8)
            contours, _ = cv2.findContours(
                cad_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(
                cad_overlay, contours, -1, (0, 40, 255), 4, cv2.LINE_AA)
            if not cv2.imwrite(str(evidence_dir / f"{serial}_source.png"), frame):
                raise OSError(f"could not save source frame for {serial}")
            if not cv2.imwrite(
                    str(evidence_dir / f"{serial}_mask.png"),
                    mask.astype(np.uint8) * 255):
                raise OSError(f"could not save mask for {serial}")
            if not cv2.imwrite(
                    str(evidence_dir / f"{serial}_sam_overlay.png"), overlay):
                raise OSError(f"could not save SAM overlay for {serial}")
            if not cv2.imwrite(
                    str(evidence_dir / f"{serial}_cad_pose_overlay.png"),
                    cad_overlay):
                raise OSError(f"could not save CAD pose overlay for {serial}")
    return RigidObjectPose(
        role=role,
        object_name=object_name,
        prompt=prompt,
        pose_world=pose_world,
        pose_robot=pose_robot,
        capture_id=capture.capture_id,
        request_id=capture.request_id,
        selected_camera_id=refined.selected_camera_id,
        accepted_camera_ids=tuple(refined.accepted_camera_ids),
        per_view_iou={
            serial: float(score)
            for serial, score in refined.per_view_iou.items()},
        source_capture_dir=(
            Path(capture_root).expanduser().resolve() /
            f"{capture.capture_id}_request_{capture.request_id}"),
        evidence_dir=evidence_dir,
    )
