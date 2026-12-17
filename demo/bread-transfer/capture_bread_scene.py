#!/usr/bin/env python3
"""Measure bread and both holder instances from one four-view Capture4 session.

This camera-only entry point intentionally estimates every object as an
unconstrained full SE(3). It neither uses the table normal nor commands the
robot. The resulting record is the sole pose input to bread transfer
preflight/execution.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from bread_transfer.perception import collect_and_refine_rigid_object
from precision_insertion.camera_stream import (
    attach_running_autodex_camera_stream,
    open_autodex_camera_stream,
)
from precision_insertion.session_launch import (
    load_session_launch,
    open_session_cameras,
)


_ROLES = ("bread", "source_holder", "target_holder")
_MEASURED_ROLES = _ROLES


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, record: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    temporary.replace(path)


def _holder_role_identity_diagnostic(
    *, evidence_root: Path, camera_ids: tuple[str, ...],
    indistinguishable_iou: float = 0.98,
) -> dict:
    """Compare role masks directly; this is identity evidence, not geometry.

    Two distinct rigid holders cannot project to effectively the same pixels
    in every calibrated camera. This catches a semantic prompt collapse
    without assuming a table plane, holder orientation, or inter-holder
    distance.
    """
    root = Path(evidence_root)
    per_view = {}
    for serial in camera_ids:
        source = cv2.imread(
            str(root / "source_holder" / f"{serial}_mask.png"),
            cv2.IMREAD_GRAYSCALE)
        target = cv2.imread(
            str(root / "target_holder" / f"{serial}_mask.png"),
            cv2.IMREAD_GRAYSCALE)
        if source is None or target is None or source.shape != target.shape:
            raise ValueError(f"missing holder identity masks for {serial}")
        source = source > 0
        target = target > 0
        union = int(np.count_nonzero(source | target))
        per_view[serial] = (
            0.0 if union == 0 else
            float(np.count_nonzero(source & target) / union))
    indistinguishable = bool(
        per_view and all(value >= indistinguishable_iou
                         for value in per_view.values()))
    return {
        "method": "per_view_role_mask_iou",
        "per_view_iou": per_view,
        "indistinguishable_iou": float(indistinguishable_iou),
        "all_views_same_instance": indistinguishable,
        "table_or_support_constraint": False,
    }


def _assign_holder_roles_by_bread(
    *, objects: dict, holder_from_bread_seated: np.ndarray,
) -> dict:
    """Bind identical holder instances to task roles using measured geometry.

    The source instance is the holder whose CAD-seated bread origin is nearest
    the independently measured bread origin.  This only resolves a possible
    semantic prompt swap; it does not alter any measured pose or impose a
    support/table orientation.
    """
    bread = np.asarray(objects["bread"]["pose_robot"], dtype=np.float64)
    errors = {}
    for role in ("source_holder", "target_holder"):
        holder = np.asarray(objects[role]["pose_robot"], dtype=np.float64)
        predicted = holder @ holder_from_bread_seated
        errors[role] = float(np.linalg.norm(
            bread[:3, 3] - predicted[:3, 3]))
    swapped = errors["target_holder"] < errors["source_holder"]
    if swapped:
        source = dict(objects["target_holder"])
        target = dict(objects["source_holder"])
        source["role"] = "source_holder"
        target["role"] = "target_holder"
        source["assigned_from_prompt_role"] = "target_holder"
        target["assigned_from_prompt_role"] = "source_holder"
        objects["source_holder"] = source
        objects["target_holder"] = target
    else:
        objects["source_holder"]["assigned_from_prompt_role"] = "source_holder"
        objects["target_holder"]["assigned_from_prompt_role"] = "target_holder"
    return {
        "method": "nearest_nominal_seated_bread_origin",
        "translation_error_m_by_prompt_role": errors,
        "swapped": bool(swapped),
        "table_or_support_constraint": False,
    }


def _object_paths(
    *, asset_root: Path, foundpose_root: Path, object_name: str,
) -> tuple[Path, Path]:
    raw_mesh = (
        asset_root / "object_processing" / object_name /
        "raw_mesh" / f"{object_name}.obj")
    foundpose = foundpose_root / object_name
    repre = (
        foundpose / "object_repre" / "v1" / object_name / "1" / "repre.pth")
    if not raw_mesh.is_file():
        raise FileNotFoundError(raw_mesh)
    if not repre.is_file():
        raise FileNotFoundError(repre)
    return raw_mesh.resolve(), foundpose.resolve()


def capture_bread_scene(
    *, launch_config: Path, runtime_config: Path, asset_root: Path,
    foundpose_root: Path, remote_runtime_root: Path, output_dir: Path,
    init_ports: tuple[int, int, int] = (15006, 15007, 16893),
    init_command_timeout_ms: int = 180000,
    silhouette_iterations: int = 100,
    measured_roles: tuple[str, ...] = _MEASURED_ROLES,
) -> dict:
    """Capture requested rigid-object roles without any support constraint."""
    measured_roles = tuple(measured_roles)
    if (not measured_roles or len(set(measured_roles)) != len(measured_roles)
            or any(role not in _ROLES for role in measured_roles)):
        raise ValueError("measured_roles must be a non-empty role subset")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    launch_path = Path(launch_config).expanduser().resolve()
    launch_record = json.loads(launch_path.read_text(encoding="utf-8"))
    launch = load_session_launch(
        launch_path,
        evidence_dir_override=output / "unused_precision_session_evidence")
    runtime_path = Path(runtime_config).expanduser().resolve()
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    if runtime.get("schema") != "bread_holder_transfer_runtime_v1":
        raise ValueError("unknown bread-transfer runtime config")
    if runtime.get("table_normal_constraint") is not False:
        raise ValueError("bread transfer must use unconstrained full SE(3)")
    objects = runtime.get("objects")
    if not isinstance(objects, dict) or set(objects) != set(_ROLES):
        raise ValueError("runtime config must define bread and both holders")

    asset_root = Path(asset_root).expanduser().resolve()
    foundpose_root = Path(foundpose_root).expanduser().resolve()
    remote_root = Path(remote_runtime_root)
    task_geometry = json.loads(
        (asset_root / "bread_transfer_task.json").read_text(encoding="utf-8"))
    holder_from_bread_seated = np.asarray(
        task_geometry["holder_from_bread_seated"], dtype=np.float64).reshape(4, 4)
    robot_from_world = np.linalg.inv(launch.c2r)
    calib_dir = Path(launch_record["calib_dir"]).expanduser().resolve()
    c2r_path = Path(launch_record["c2r_npy"]).expanduser().resolve()
    run_id = "bread_scene_" + uuid4().hex[:12]
    record = {
        "schema": "bread_transfer_scene_capture_v1",
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pose_policy": "autodex_multiview_full_se3_no_support_constraint",
        "table_normal_constraint": False,
        "camera_ids": sorted(launch.camera_ids),
        "launch_config": str(launch_path),
        "launch_config_sha256": _sha256(launch_path),
        "calibration": {
            "intrinsics_json": str(calib_dir / "intrinsics.json"),
            "intrinsics_sha256": _sha256(calib_dir / "intrinsics.json"),
            "extrinsics_json": str(calib_dir / "extrinsics.json"),
            "extrinsics_sha256": _sha256(calib_dir / "extrinsics.json"),
            "c2r_npy": str(c2r_path),
            "c2r_sha256": _sha256(c2r_path),
            "provenance_json": (
                str(calib_dir / "calibration_provenance.json")
                if (calib_dir / "calibration_provenance.json").is_file()
                else None),
        },
        "robot_from_world": robot_from_world.tolist(),
        "base_scene": launch.base_scene,
        "runtime_config": str(runtime_path),
        "runtime_config_sha256": _sha256(runtime_path),
        "objects": {},
        "complete": False,
    }
    _atomic_json(output / "scene_poses.json", record)

    if os.environ.get("PRECISION_ATTACH_CAMERAS") == "1":
        stream_context = attach_running_autodex_camera_stream(
            launch.pc_list, launch.capture_ips)
    else:
        stream_context = open_autodex_camera_stream(
            launch.pc_list, capture_ips=launch.capture_ips,
            name="bread_transfer_scene_capture",
            acquisition_mode=launch.camera_acquisition_mode)

    with stream_context:
        with open_session_cameras(
                launch, init_ports=init_ports,
                init_daemon_ips=launch.capture_ips,
                init_command_timeout_ms=init_command_timeout_ms,
                init_command_retries=1) as cameras:
            for role in measured_roles:
                item = objects[role]
                object_name = item["object_name"]
                prompt = item["sam_prompt"]
                raw_mesh, local_foundpose = _object_paths(
                    asset_root=asset_root, foundpose_root=foundpose_root,
                    object_name=object_name)
                remote_mesh = (
                    remote_root / "meshes" / f"{object_name}.obj")
                remote_foundpose = (
                    remote_root / "foundpose_assets" / object_name)
                measured = collect_and_refine_rigid_object(
                    role=role,
                    object_name=object_name,
                    prompt=prompt,
                    raw_mesh=raw_mesh,
                    foundpose_assets_root=local_foundpose,
                    init_orchestrator=cameras.init_orchestrator,
                    daemon_raw_mesh=remote_mesh,
                    daemon_foundpose_assets_root=remote_foundpose,
                    intrinsics_full=launch.intrinsics_full,
                    extrinsics_full=launch.extrinsics_full,
                    image_hw=launch.image_hw,
                    robot_from_world=robot_from_world,
                    capture_id=f"{run_id}_{role}",
                    capture_root=launch.capture_root,
                    calibrated_camera_ids=set(launch.camera_ids),
                    acquisition_metadata_for_request=(
                        cameras.acquisition_metadata_for_request),
                    view_limits=launch.view_limits,
                    timeout_s=launch.socket_timeout_s,
                    image_write_timeout_s=launch.image_write_timeout_s,
                    minimum_refined_iou=0.0,
                    perception_mode="ignore_sil_loss",
                    silhouette_iterations=silhouette_iterations,
                    evidence_output_dir=output / role,
                    candidate_translation_initialization=(
                        "mask_centroid_triangulation"))
                row = measured.to_record()
                row["raw_mesh"] = str(raw_mesh)
                row["raw_mesh_sha256"] = _sha256(raw_mesh)
                row["foundpose_root"] = str(local_foundpose)
                record["objects"][role] = row
                _atomic_json(output / "scene_poses.json", record)

    if measured_roles != _MEASURED_ROLES:
        record["capture_scope"] = "partial_object_observation"
        record["planning_ready"] = False
        record["planning_blockers"] = ["partial_capture_not_a_planning_scene"]
        record["complete"] = True
        _atomic_json(output / "scene_poses.json", record)
        return record

    # Resolve a possible semantic source/target prompt swap without changing
    # either measured pose. The same-instance mask diagnostic below remains
    # authoritative when both prompts collapsed to one physical holder.
    record["holder_role_assignment"] = _assign_holder_roles_by_bread(
        objects=record["objects"],
        holder_from_bread_seated=holder_from_bread_seated)
    _atomic_json(output / "scene_poses.json", record)

    # Keep bread and source-holder poses independent.  A bread slice can lean
    # in the source slot, so composing the source pose from a nominal seated
    # bread relation would rotate the extraction axis with the bread.  The
    # relative transform below is diagnostic evidence of the actual lean; it
    # is never used as a table/upright constraint.
    robot_from_bread = np.asarray(
        record["objects"]["bread"]["pose_robot"], dtype=np.float64)
    robot_from_source_holder = np.asarray(
        record["objects"]["source_holder"]["pose_robot"], dtype=np.float64)
    holder_from_bread_observed = (
        np.linalg.inv(robot_from_source_holder) @ robot_from_bread)
    delta = holder_from_bread_observed @ np.linalg.inv(holder_from_bread_seated)
    cosine = np.clip((np.trace(delta[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    record["source_seating_diagnostic"] = {
        "policy": "independent_full_se3_measurements_no_constraint",
        "holder_from_bread_observed": holder_from_bread_observed.tolist(),
        "holder_from_bread_nominal": holder_from_bread_seated.tolist(),
        "nominal_translation_error_m": delta[:3, 3].tolist(),
        "nominal_rotation_error_deg": float(
            np.degrees(np.arccos(cosine))),
        "used_for_source_holder_pose": False,
    }
    _atomic_json(output / "scene_poses.json", record)

    # The caller explicitly selected ignore_sil_loss: keep per-view overlap
    # values as diagnostics, but do not introduce a second conservative gate.
    # Pose/mask completeness and subsequent motion preflight remain separate.
    record["planning_diagnostics"] = {
        role: {
            "accepted_camera_ids": record["objects"][role][
                "accepted_camera_ids"],
            "per_view_iou": record["objects"][role]["per_view_iou"],
        }
        for role in _MEASURED_ROLES
    }
    identity = _holder_role_identity_diagnostic(
        evidence_root=output, camera_ids=tuple(sorted(launch.camera_ids)))
    record["planning_diagnostics"]["holder_role_identity"] = identity
    role_collapse = identity["all_views_same_instance"]
    record["planning_ready"] = not role_collapse
    record["planning_blockers"] = (
        ["source_and_target_holder_masks_are_the_same_instance"]
        if role_collapse else [])
    record["complete"] = True
    _atomic_json(output / "scene_poses.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-config", type=Path, required=True)
    parser.add_argument(
        "--runtime-config", type=Path,
        default=Path(__file__).resolve().parent / "config" / "runtime_v1.json")
    parser.add_argument(
        "--asset-root", type=Path,
        default=Path(
            "/home/hyunsu/precision_insertion_project/assets/"
            "bread_transfer_20261217_final"))
    parser.add_argument(
        "--foundpose-root", type=Path,
        default=Path(
            "/home/hyunsu/precision_insertion_project/assets/"
            "bread_transfer_20261217_final/foundpose_assets"))
    parser.add_argument(
        "--remote-runtime-root", type=Path,
        default=Path(
            "/home/capture4/hyunsu/bread_transfer_runtime_20261217"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--init-ports", nargs=3, type=int, default=(15006, 15007, 16893),
        metavar=("MASK", "POSE", "CMD"),
        help="Mask, pose, and command ports for the selected Init daemon.")
    parser.add_argument("--silhouette-iterations", type=int, default=100)
    args = parser.parse_args(argv)
    result = capture_bread_scene(
        launch_config=args.launch_config,
        runtime_config=args.runtime_config,
        asset_root=args.asset_root,
        foundpose_root=args.foundpose_root,
        remote_runtime_root=args.remote_runtime_root,
        output_dir=args.output_dir,
        init_ports=tuple(args.init_ports),
        silhouette_iterations=args.silhouette_iterations)
    print(json.dumps({
        "scene_poses": str(
            Path(args.output_dir).expanduser().resolve() / "scene_poses.json"),
        "object_roles": sorted(result["objects"]),
        "complete": result["complete"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
