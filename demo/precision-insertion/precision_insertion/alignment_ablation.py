"""Relocate a recorded alignment experiment after a Franka base move.

The camera reference frame is unchanged between hand-eye solutions. ``C2R``
maps robot coordinates into that common camera/world frame, so old Franka
coordinates are re-expressed in the new base with
``inv(C2R_new) @ C2R_old``.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from .campaign_replay import (
    CAMPAIGN_SCHEMA, FIXED_CANDIDATE, POSITION_SCHEMA,
    build_replay_manifest,
)


CONDITIONS = ("nominal_direct", "sam_half_ellipse")
RELOCATION_SCHEMA = "precision_insertion_franka_base_relocation_v1"
PAIR_SCHEMA = "precision_insertion_alignment_ablation_pair_v1"


def _se3(value, *, name: str) -> np.ndarray:
    pose = np.asarray(value, dtype=np.float64)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
            not np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-8) or
            not np.allclose(pose[:3, :3].T @ pose[:3, :3],
                            np.eye(3), atol=1e-5) or
            np.linalg.det(pose[:3, :3]) < .999):
        raise ValueError(f"{name} is not SE(3)")
    return pose


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)


def robot_base_change(c2r_old, c2r_new) -> np.ndarray:
    old = _se3(c2r_old, name="old C2R")
    new = _se3(c2r_new, name="new C2R")
    return _se3(np.linalg.inv(new) @ old, name="robot-base change")


def transform_pose(transform, pose) -> np.ndarray:
    return _se3(
        _se3(transform, name="robot-base change") @
        _se3(pose, name="old-frame pose"), name="new-frame pose")


def transform_point(transform, point) -> np.ndarray:
    transform = _se3(transform, name="robot-base change")
    point = np.asarray(point, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("point must be a finite 3-vector")
    return transform[:3, :3] @ point + transform[:3, 3]


def transform_vector(transform, vector) -> np.ndarray:
    transform = _se3(transform, name="robot-base change")
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("vector must be a finite 3-vector")
    result = transform[:3, :3] @ vector
    norm = float(np.linalg.norm(result))
    if norm <= 1e-10:
        raise ValueError("cannot transform a zero vector")
    return result / norm


def plane_height(point, normal, x: float, y: float) -> float:
    point = np.asarray(point, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    if point.shape != (3,) or normal.shape != (3,) or abs(normal[2]) < 1e-8:
        raise ValueError("table plane cannot determine z at XY")
    return float(point[2] - (
        normal[0] * (x - point[0]) +
        normal[1] * (y - point[1])) / normal[2])


def relocate_table_plane(record: dict, transform: np.ndarray,
                         *, provenance: dict) -> dict:
    if record.get("schema") != "precision_insertion_table_plane_v1":
        raise ValueError("invalid source table-plane schema")
    new_point = transform_point(transform, record["plane_point_robot_m"])
    new_normal = transform_vector(transform, record["normal_robot"])
    result = {
        "schema": record["schema"],
        "source": "rigidly_reexpressed_after_franka_base_relocation",
        "runtime_use": "board_free_support_surface",
        "support_surface": record.get("support_surface", "measured_table"),
        "table_surface_z_m": float(new_point[2]),
        "plane_point_robot_m": new_point.tolist(),
        "normal_robot": new_normal.tolist(),
        "coordinate_relocation": provenance,
    }
    if "T_robot_board" in record:
        result["T_robot_board"] = transform_pose(
            transform, record["T_robot_board"]).tolist()
    return result


def relocate_position_catalog(record: dict, transform: np.ndarray,
                              source_plane: dict, *,
                              provenance: dict) -> dict:
    if record.get("schema") != POSITION_SCHEMA:
        raise ValueError("invalid source position catalog")
    point = np.asarray(source_plane["plane_point_robot_m"], dtype=np.float64)
    normal = np.asarray(source_plane["normal_robot"], dtype=np.float64)
    result = deepcopy(record)
    result["coordinate_frame"] = "franka_base_relocated_20261204_225313"
    result["source_coordinate_frame"] = record.get(
        "coordinate_frame", "franka_base")
    result["coordinate_relocation"] = provenance
    for row in result.get("positions", ()):
        xy = row.get("target_center_xy_robot_m")
        if not isinstance(xy, list) or len(xy) != 2:
            raise ValueError("position catalog row has no metric XY")
        old_xyz = np.asarray([
            float(xy[0]), float(xy[1]),
            plane_height(point, normal, float(xy[0]), float(xy[1]))])
        new_xyz = transform_point(transform, old_xyz)
        row["source_target_center_xy_robot_m"] = list(xy)
        row["source_target_center_xyz_robot_m"] = old_xyz.tolist()
        row["target_center_xy_robot_m"] = new_xyz[:2].tolist()
        row["target_center_xyz_robot_m"] = new_xyz.tolist()
    return result


def relocate_socket_target(record: dict, transform: np.ndarray, *,
                           source_path: Path, provenance: dict) -> dict:
    if "mode" not in record or "socket_collision_mesh" not in record:
        raise ValueError("socket target lacks mode or collision mesh")
    return {
        "schema": "precision_insertion_socket_relocation_target_v1",
        "scope": "desired_fixture_pose_only_not_a_measured_session_calibration",
        "role": record.get("role", source_path.stem),
        "measurement_policy":
            "fresh_gap_specific_socket_measurement_before_every_trial",
        "mode": deepcopy(record["mode"]),
        "socket_collision_mesh": record["socket_collision_mesh"],
        "socket_collision_mesh_sha256":
            record.get("socket_collision_mesh_sha256"),
        "socket_pose_robot": transform_pose(
            transform, record["socket_pose_robot"]).tolist(),
        "source_target": str(source_path),
        "source_target_sha256": _sha256(source_path),
        "coordinate_relocation": provenance,
    }


def materialize_relocated_assets(
    *, old_c2r_path: Path, new_c2r_path: Path,
    old_calibration_dir: Path, new_calibration_dir: Path,
    source_table_plane_path: Path, source_position_catalog_path: Path,
    source_socket_targets_root: Path, output_root: Path,
) -> dict:
    old_c2r_path = old_c2r_path.expanduser().resolve()
    new_c2r_path = new_c2r_path.expanduser().resolve()
    old_calibration_dir = old_calibration_dir.expanduser().resolve()
    new_calibration_dir = new_calibration_dir.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    calibration_hashes = {}
    for name in ("intrinsics.json", "extrinsics.json"):
        old_path = old_calibration_dir / name
        new_path = new_calibration_dir / name
        old_hash = _sha256(old_path)
        new_hash = _sha256(new_path)
        if old_hash != new_hash:
            raise ValueError(
                f"{name} differs; C2R base-frame reexpression is invalid")
        calibration_hashes[name] = old_hash
    old_c2r = _se3(np.load(old_c2r_path), name="old C2R")
    new_c2r = _se3(np.load(new_c2r_path), name="new C2R")
    transform = robot_base_change(old_c2r, new_c2r)
    provenance = {
        "schema": RELOCATION_SCHEMA,
        "created_at_s": time.time(),
        "method": "inverse_C2R_new_times_C2R_old",
        "assumption": "camera_world_frame_is_unchanged",
        "old_c2r_path": str(old_c2r_path),
        "old_c2r_sha256": _sha256(old_c2r_path),
        "new_c2r_path": str(new_c2r_path),
        "new_c2r_sha256": _sha256(new_c2r_path),
        "camera_calibration_sha256": calibration_hashes,
        "T_new_robot_from_old_robot": transform.tolist(),
    }
    source_table_plane_path = source_table_plane_path.expanduser().resolve()
    source_position_catalog_path = (
        source_position_catalog_path.expanduser().resolve())
    source_plane = json.loads(
        source_table_plane_path.read_text(encoding="utf-8"))
    positions = json.loads(
        source_position_catalog_path.read_text(encoding="utf-8"))
    table = relocate_table_plane(
        source_plane, transform, provenance=provenance)
    catalog = relocate_position_catalog(
        positions, transform, source_plane, provenance=provenance)
    _write_json(output_root / "coordinate_relocation.json", provenance)
    _write_json(output_root / "table_plane.json", table)
    _write_json(output_root / "gap1_upright_executed_positions.json", catalog)
    socket_outputs = {}
    source_socket_targets_root = source_socket_targets_root.expanduser().resolve()
    for gap in (1, 3, 5):
        socket_outputs[str(gap)] = {}
        for name in ("proprio_nominal.json",
                     "proprio_relocation_target_compensated.json"):
            source = source_socket_targets_root / f"gap{gap}" / name
            record = json.loads(source.read_text(encoding="utf-8"))
            relocated = relocate_socket_target(
                record, transform, source_path=source,
                provenance=provenance)
            target = output_root / "socket_targets" / f"gap{gap}" / name
            _write_json(target, relocated)
            socket_outputs[str(gap)][name] = str(target)
    report = {
        "schema": RELOCATION_SCHEMA,
        "output_root": str(output_root),
        "table_plane": str(output_root / "table_plane.json"),
        "position_catalog":
            str(output_root / "gap1_upright_executed_positions.json"),
        "socket_targets": socket_outputs,
        "positions": [{
            "position_id": row["position_id"],
            "source_xy_robot_m": row["source_target_center_xy_robot_m"],
            "relocated_xy_robot_m": row["target_center_xy_robot_m"],
            "relocated_xyz_robot_m": row["target_center_xyz_robot_m"],
        } for row in catalog["positions"]],
        "transform_translation_mm": (transform[:3, 3] * 1000.).tolist(),
        "transform_rotation_trace": float(np.trace(transform[:3, :3])),
    }
    _write_json(output_root / "relocation_report.json", report)
    return report


def prepare_ablation_pair(*, pair_root: Path, position_catalog_path: Path,
                          gap_mm: int, repeats: int = 3,
                          grasp_relation_path: Path | None = None,
                          upright_adaptation: str = "top_down_pad") -> dict:
    pair_root = pair_root.expanduser().resolve()
    catalog_path = position_catalog_path.expanduser().resolve()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    positions = [row for row in catalog.get("positions", ())
                 if row.get("replay_eligible") is True]
    if len(positions) != 4 or repeats != 3:
        raise ValueError(
            "the commissioned ablation is exactly four positions x three repeats")
    if upright_adaptation != "top_down_pad":
        raise ValueError("the upright campaign requires top_down_pad")
    grasp_contract = {
        "end_effector": "robotiq_2f85",
        "fixed_candidate": FIXED_CANDIDATE,
        "upright_adaptation": upright_adaptation,
        "approach": "top_down_with_horizontal_parallel_jaw_closing",
    }
    if grasp_relation_path is not None:
        relation = grasp_relation_path.expanduser().resolve()
        if not relation.is_file():
            raise FileNotFoundError(f"grasp relation does not exist: {relation}")
        grasp_contract.update({
            "relation_path": str(relation),
            "relation_sha256": _sha256(relation),
        })
    if pair_root.exists() and any(pair_root.iterdir()):
        raise FileExistsError(f"ablation pair root is not empty: {pair_root}")
    pair_root.mkdir(parents=True, exist_ok=True)
    campaigns = {}
    for condition in CONDITIONS:
        root = pair_root / condition
        root.mkdir()
        manifest = build_replay_manifest(
            campaign_root=root, position_catalog=catalog, gap_mm=gap_mm,
            repeats=repeats,
            campaign_tag=f"alignment_{condition}_gap{gap_mm}")
        if manifest.get("schema") != CAMPAIGN_SCHEMA:
            raise AssertionError("unexpected campaign schema")
        manifest["alignment_condition"] = condition
        manifest["comparison_pair_root"] = str(pair_root)
        manifest["position_replay_policy"] = (
            "same_physical_world_positions_reexpressed_in_new_franka_base")
        manifest["grasp_contract"] = deepcopy(grasp_contract)
        _write_json(root / "campaign.json", manifest)
        snapshot = deepcopy(catalog)
        snapshot["snapshot_source_path"] = str(catalog_path)
        snapshot["snapshot_source_sha256"] = _sha256(catalog_path)
        _write_json(root / "position_catalog_snapshot.json", snapshot)
        campaigns[condition] = {
            "root": str(root),
            "manifest": str(root / "campaign.json"),
            "expected_trials": manifest["expected_trials"],
        }
    pair = {
        "schema": PAIR_SCHEMA,
        "created_at_s": time.time(),
        "gap_mm": gap_mm,
        "conditions": list(CONDITIONS),
        "fixed_candidate": FIXED_CANDIDATE,
        "grasp_contract": grasp_contract,
        "positions": len(positions),
        "repeats_per_position": repeats,
        "trials_per_condition": len(positions) * repeats,
        "position_catalog": str(catalog_path),
        "position_catalog_sha256": _sha256(catalog_path),
        "campaigns": campaigns,
    }
    _write_json(pair_root / "pair_manifest.json", pair)
    return pair
