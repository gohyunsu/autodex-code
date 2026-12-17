"""Object-generic multi-view CAD pose refinement for bread transfer.

This is a thin semantic wrapper around the same AutoDex SAM/FoundPose,
cross-view IoU selection and joint silhouette refinement used by precision
insertion. It deliberately has no tabletop, upright or support-plane branch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
import json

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
    pose_initialization: dict | None = None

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
            "pose_initialization": self.pose_initialization,
            "direct_observation": True,
            "pose_source": "multiview_cad_refinement",
            "pose_policy": (
                "full_se3_multiview_cad_no_table_normal_constraint"),
        }


def _json_native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native(item) for item in value]
    return value


def _mesh_centroid(path: Path) -> np.ndarray:
    import trimesh

    loaded = trimesh.load(str(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [geometry for geometry in loaded.geometry.values()
                  if isinstance(geometry, trimesh.Trimesh)]
        if not meshes:
            raise ValueError("raw mesh scene has no triangle geometry")
        loaded = trimesh.util.concatenate(meshes)
    centroid = np.asarray(loaded.centroid, dtype=np.float64)
    if centroid.shape != (3,) or not np.all(np.isfinite(centroid)):
        raise ValueError("raw mesh has no finite metric centroid")
    return centroid


def _solve_ray_center(rays, weights=None) -> np.ndarray:
    """Least-squares point nearest calibrated camera rays."""
    if weights is None:
        weights = np.ones(len(rays), dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(rays),) or not np.all(np.isfinite(weights)):
        raise ValueError("ray weights must be finite and match the rays")
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for weight, (_serial, origin, direction) in zip(weights, rays):
        projector = np.eye(3) - np.outer(direction, direction)
        A += float(weight) * projector
        b += float(weight) * projector @ origin
    if np.linalg.matrix_rank(A) < 3:
        raise ValueError("mask-centroid camera rays are degenerate")
    return np.linalg.solve(A, b)


def _ray_residuals(center: np.ndarray, rays) -> np.ndarray:
    return np.asarray([
        np.linalg.norm(np.cross(center - origin, direction))
        for _serial, origin, direction in rays
    ], dtype=np.float64)


def _robust_ray_center(rays):
    """Estimate one center while softly suppressing a wrong instance view.

    Text segmentation can select the occupied holder in one view and the
    empty holder in the others. Plain least squares then averages rays from
    two physical objects. We initialize from every calibrated ray pair and
    retain the hypothesis with the smallest median all-view residual. A
    Cauchy IRLS solve subsequently uses every view but gives inconsistent rays
    a near-zero weight. This is an estimator, not a reject/failure gate.
    """
    if len(rays) < 2:
        raise ValueError("robust ray center needs at least two views")
    if len(rays) == 2:
        center = _solve_ray_center(rays)
        return center, np.ones(2, dtype=np.float64), (0, 1)

    hypotheses = []
    for pair in combinations(range(len(rays)), 2):
        pair_rays = [rays[index] for index in pair]
        try:
            center = _solve_ray_center(pair_rays)
        except ValueError:
            continue
        residuals = _ray_residuals(center, rays)
        hypotheses.append((float(np.median(residuals)), pair, center))
    if not hypotheses:
        raise ValueError("no non-degenerate mask-centroid ray pair")
    _score, seed_pair, center = min(hypotheses, key=lambda item: item[0])

    # Fit N-1 consensus rays equally so a pair cannot overfit otherwise
    # consistent observations. The remaining view still participates with a
    # soft Cauchy weight derived from the consensus residual scale.
    seed_residuals = _ray_residuals(center, rays)
    consensus = np.argsort(seed_residuals)[:len(rays) - 1]
    consensus_rays = [rays[index] for index in consensus]
    center = _solve_ray_center(consensus_rays)
    residuals = _ray_residuals(center, rays)
    scale = max(
        float(np.median(residuals[consensus])), np.finfo(np.float64).eps)
    weights = np.ones(len(rays), dtype=np.float64)
    consensus_set = set(int(index) for index in consensus)
    for index in range(len(rays)):
        if index not in consensus_set:
            weights[index] = 1.0 / (
                1.0 + np.square(residuals[index] / (2.0 * scale)))
    center = _solve_ray_center(rays, weights)
    return center, weights, seed_pair


def reanchor_candidates_from_mask_centroids(
    *, capture, admission, intrinsics_undist: dict,
    extrinsics_camera_world: dict, raw_mesh: Path,
):
    """Replace only candidate translations using multi-view mask rays.

    FoundPose still supplies every rotation candidate.  The object silhouette
    centroid is triangulated from the exact admitted masks and calibrated
    camera rays, then converted to the mesh-origin translation for each
    candidate rotation.  No table plane, upright axis, or support normal is
    introduced.
    """
    accepted = tuple(item.camera_id for item in admission.observations)
    rays = []
    for serial in accepted:
        mask = np.asarray(capture.masks[serial]["mask"], dtype=bool)
        ys, xs = np.where(mask)
        if not len(xs):
            continue
        pixel = np.asarray([xs.mean(), ys.mean(), 1.0], dtype=np.float64)
        K = np.asarray(intrinsics_undist[serial], dtype=np.float64).reshape(3, 3)
        camera_from_world = np.asarray(
            extrinsics_camera_world[serial], dtype=np.float64).reshape(4, 4)
        world_from_camera = np.linalg.inv(camera_from_world)
        origin = world_from_camera[:3, 3]
        direction = (world_from_camera[:3, :3] @ np.linalg.inv(K) @ pixel)
        direction /= np.linalg.norm(direction)
        rays.append((serial, origin, direction))
    if len(rays) < 2:
        raise ValueError("mask-centroid initialization needs at least two views")

    unweighted_center = _solve_ray_center(rays)
    unweighted_residuals = _ray_residuals(unweighted_center, rays)
    center_world, ray_weights, seed_pair = _robust_ray_center(rays)
    ray_residuals = _ray_residuals(center_world, rays)
    centroid_local = _mesh_centroid(Path(raw_mesh))

    corrected = dict(capture.poses)
    corrected_count = 0
    for serial in accepted:
        payload = capture.poses.get(serial)
        if not isinstance(payload, dict) or not payload.get("ok"):
            continue
        candidate = validate_se3(
            payload["pose_world"], name=f"{serial} FoundPose candidate")
        candidate[:3, 3] = (
            center_world - candidate[:3, :3] @ centroid_local)
        item = dict(payload)
        item["pose_world"] = candidate
        corrected[serial] = item
        corrected_count += 1
    if corrected_count < 1:
        raise ValueError("no FoundPose rotation candidates to reanchor")
    record = {
        "method": "robust_multiview_mask_centroid_translation",
        "rotation_source": "per_view_foundpose",
        "table_or_support_constraint": False,
        "failure_gate": False,
        "instance_association": "pair_seeded_n_minus_one_consensus_soft_outlier",
        "camera_ids": [serial for serial, _origin, _direction in rays],
        "seed_pair_camera_ids": [rays[index][0] for index in seed_pair],
        "triangulated_silhouette_centroid_world_m": center_world.tolist(),
        "mesh_centroid_local_m": centroid_local.tolist(),
        "unweighted_center_world_m": unweighted_center.tolist(),
        "unweighted_ray_residual_m": unweighted_residuals.tolist(),
        "ray_residual_m": ray_residuals.tolist(),
        "ray_weight": {
            serial: float(weight)
            for weight, (serial, _origin, _direction) in zip(ray_weights, rays)
        },
        "ray_residual_rms_m": float(np.sqrt(np.mean(np.square(ray_residuals)))),
        "weighted_ray_residual_rms_m": float(np.sqrt(
            np.average(np.square(ray_residuals), weights=ray_weights))),
        "corrected_candidate_count": corrected_count,
    }
    return replace(capture, poses=corrected), record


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
    candidate_translation_initialization: str = "foundpose",
) -> RigidObjectPose:
    """Measure one named physical instance as an unconstrained full SE(3).

    Identical holders are measured with separate role-specific prompts. The
    same holder CAD and FoundPose representation are reused; only the instance
    mask differs.
    """
    if role not in {"bread", "source_holder", "target_holder"}:
        raise ValueError("unknown bread-transfer object role")
    if candidate_translation_initialization not in {
            "foundpose", "mask_centroid_triangulation"}:
        raise ValueError("unknown candidate translation initialization")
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
    evidence_dir = None
    if evidence_output_dir is not None:
        evidence_dir = Path(evidence_output_dir).expanduser().resolve()
        evidence_dir.mkdir(parents=True, exist_ok=False)
        for serial, frame in capture.images_bgr.items():
            mask = np.asarray(capture.masks[serial]["mask"], dtype=bool)
            overlay = np.asarray(frame).copy()
            overlay[mask] = np.clip(
                0.55 * overlay[mask] + 0.45 * np.array([0, 255, 0]),
                0, 255).astype(np.uint8)
            if not cv2.imwrite(
                    str(evidence_dir / f"{serial}_source.png"), frame):
                raise OSError(f"could not save source frame for {serial}")
            if not cv2.imwrite(
                    str(evidence_dir / f"{serial}_mask.png"),
                    mask.astype(np.uint8) * 255):
                raise OSError(f"could not save mask for {serial}")
            if not cv2.imwrite(
                    str(evidence_dir / f"{serial}_sam_overlay.png"), overlay):
                raise OSError(f"could not save SAM overlay for {serial}")
        (evidence_dir / "raw_foundpose_candidates.json").write_text(
            json.dumps(_json_native(capture.poses), indent=2, sort_keys=True,
                       allow_nan=False) + "\n", encoding="utf-8")
    admission = admit_socket_capture(
        capture_id=capture.capture_id,
        masks=capture.masks,
        poses=capture.poses,
        frame_timestamps_s=capture.frame_timestamps_s,
        frame_timestamp_source=capture.frame_timestamp_source,
        calibrated_camera_ids=calibrated_camera_ids,
        limits=view_limits)
    pose_initialization = {
        "method": "foundpose_translation",
        "table_or_support_constraint": False,
    }
    refinement_capture = capture
    if candidate_translation_initialization == "mask_centroid_triangulation":
        stock = getattr(init_orchestrator, "stock", init_orchestrator)
        refinement_capture, pose_initialization = (
            reanchor_candidates_from_mask_centroids(
                capture=capture, admission=admission,
                intrinsics_undist=stock.intrinsics_undist,
                extrinsics_camera_world=stock.extrinsics, raw_mesh=mesh))
    refined = refine_socket_capture(
        capture=refinement_capture,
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
    if evidence_dir is not None:
        stock = getattr(init_orchestrator, "stock", init_orchestrator)
        renderer = getattr(stock, "_sil", None)
        if renderer is None:
            raise RuntimeError("CAD pose evidence needs the bound silhouette renderer")
        from autodex.perception.pose_select import _render_silhouette
        for serial, frame in capture.images_bgr.items():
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
        pose_initialization=pose_initialization,
    )
