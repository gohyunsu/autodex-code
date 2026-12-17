#!/usr/bin/env python3
"""Build metric bread and holder assets from calibrated Capture4 evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import triangulate
import trimesh

from bread_transfer.board_pose import estimate_board_pose
from bread_transfer.planar_footprint import reconstruct_planar_footprint


BREAD_OBJECT = "bread_slice_rigid_v1"
HOLDER_OBJECT = "bread_slice_stand_v1"


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _raw_image_dir(observation_dir: Path) -> Path:
    report = json.loads((observation_dir / "report.json").read_text())
    path = Path(report["raw_png_dir"])
    if not path.is_dir():
        raise FileNotFoundError(f"raw image directory no longer exists: {path}")
    return path


def _robust_median(values: list[float]) -> tuple[float, list[bool]]:
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    threshold = max(0.002, 2.5 * 1.4826 * mad)
    keep = np.abs(array - median) <= threshold
    if not np.any(keep):
        keep[:] = True
    return float(np.median(array[keep])), keep.tolist()


def _bread_prism(contour_xz: np.ndarray, thickness_m: float) -> trimesh.Trimesh:
    polygon = Polygon(contour_xz).buffer(0)
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda item: item.area)
    if not polygon.is_valid or polygon.area <= 0.0:
        raise ValueError("bread face contour is not a valid polygon")
    polygon = polygon.simplify(0.00075, preserve_topology=True)

    vertices_2d: list[tuple[float, float]] = []
    index: dict[tuple[float, float], int] = {}

    def vertex_id(point: tuple[float, float]) -> int:
        key = (round(float(point[0]), 12), round(float(point[1]), 12))
        if key not in index:
            index[key] = len(vertices_2d)
            vertices_2d.append(key)
        return index[key]

    triangles: list[tuple[int, int, int]] = []
    for triangle in triangulate(polygon):
        if not polygon.covers(triangle.representative_point()):
            continue
        coords = list(triangle.exterior.coords)[:3]
        signed = sum(
            coords[i][0] * coords[(i + 1) % 3][1]
            - coords[(i + 1) % 3][0] * coords[i][1]
            for i in range(3)
        )
        if signed < 0.0:
            coords[1], coords[2] = coords[2], coords[1]
        triangles.append(tuple(vertex_id(point) for point in coords))

    count = len(vertices_2d)
    half = thickness_m / 2.0
    vertices = np.asarray(
        [[x, -half, z] for x, z in vertices_2d]
        + [[x, half, z] for x, z in vertices_2d],
        dtype=np.float64,
    )
    faces: list[list[int]] = []
    for a, b, c in triangles:
        faces.append([a, b, c])
        faces.append([a + count, c + count, b + count])
    exterior = list(polygon.exterior.coords)[:-1]
    ids = [vertex_id(point) for point in exterior]
    if len(vertices_2d) != count:
        raise RuntimeError("triangulation omitted a boundary vertex")
    for a, b in zip(ids, ids[1:] + ids[:1]):
        faces.extend(([a, a + count, b + count], [a, b + count, b]))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals(multibody=True)
    if not mesh.is_watertight or mesh.volume <= 0.0:
        raise RuntimeError("bread extrusion did not produce a valid watertight mesh")
    return mesh


def _write_mtl(path: Path, color: tuple[float, float, float]) -> None:
    path.write_text(
        "newmtl object_material\n"
        f"Kd {color[0]:.6f} {color[1]:.6f} {color[2]:.6f}\n"
        "Ka 0.050000 0.050000 0.050000\n"
        "Ks 0.080000 0.080000 0.080000\n"
        "Ns 24.000000\n",
        encoding="utf-8",
    )


def _export_obj(mesh: trimesh.Trimesh, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path, file_type="obj", include_color=False)


def _bounds_info(mesh: trimesh.Trimesh, note: str) -> dict:
    transform = np.eye(4)
    transform[:3, 3] = 0.5 * (mesh.bounds[0] + mesh.bounds[1])
    return {
        "gravity_center": mesh.center_mass.tolist(),
        "obb": mesh.extents.tolist(),
        "obb_transform": transform.tolist(),
        "scale": 1.0,
        "density": 1.0,
        "mass": float(mesh.volume),
        "physical_mass_measured": False,
        "mass_note": note,
    }


def _write_urdf(
    path: Path,
    *,
    name: str,
    mesh: trimesh.Trimesh,
    collision_file: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    center = mesh.center_mass
    path.write_text(
        f'''<?xml version="1.0"?>
<robot name="{name}">
  <link name="object">
    <inertial>
      <origin xyz="{center[0]:.9f} {center[1]:.9f} {center[2]:.9f}" rpy="0 0 0"/>
      <mass value="{mesh.volume:.12f}"/>
      <inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/>
    </inertial>
    <visual><geometry><mesh filename="../mesh/simplified.obj" scale="1 1 1"/></geometry></visual>
    <collision><geometry><mesh filename="{collision_file}" scale="1 1 1"/></geometry></collision>
  </link>
</robot>
''',
        encoding="utf-8",
    )


def _build_object_tree(
    root: Path,
    *,
    object_name: str,
    mesh: trimesh.Trimesh,
    color: tuple[float, float, float],
    static_fixture: bool,
) -> None:
    raw = root / "raw_mesh"
    processed_mesh = root / "processed_data" / "mesh"
    info = root / "processed_data" / "info"
    urdf = root / "processed_data" / "urdf"
    for directory in (raw, processed_mesh, info, urdf / "meshes"):
        directory.mkdir(parents=True, exist_ok=True)
    _write_mtl(raw / "material.mtl", color)
    _write_mtl(processed_mesh / "material.mtl", color)
    _export_obj(mesh, raw / f"{object_name}.obj")
    for name in ("raw.obj", "manifold.obj", "simplified.obj"):
        _export_obj(mesh, processed_mesh / name)
    if static_fixture:
        _export_obj(mesh, processed_mesh / "static_collision.obj")
        _write_urdf(
            urdf / "static_exact.urdf", name=object_name, mesh=mesh,
            collision_file="../mesh/static_collision.obj",
        )
    else:
        hull = mesh.convex_hull
        _export_obj(hull, processed_mesh / "coacd.obj")
        _export_obj(hull, urdf / "meshes" / "convex_piece_000.obj")
        _write_urdf(
            urdf / "coacd.urdf", name=object_name, mesh=mesh,
            collision_file="meshes/convex_piece_000.obj",
        )
    _json(
        info / "simplified.json",
        _bounds_info(mesh, "unit-density geometry proxy; physical mass not measured"),
    )
    _json(
        info / "symmetry.json",
        {
            "type": "none",
            "center": mesh.center_mass.tolist(),
            "scale": float(np.linalg.norm(mesh.extents)),
            "axes": [],
            "rel_tol": 0.01,
            "reason": "no task-relevant rigid rotational symmetry is assumed",
        },
    )


def _bread_tabletop_poses(
    mesh: trimesh.Trimesh,
) -> list[tuple[str, str, np.ndarray]]:
    """Return only the two broad-face-down stable tabletop placements."""
    rotations = (
        (
            "000",
            "front_face_down",
            np.asarray(
                [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
                dtype=np.float64,
            ),
        ),
        (
            "001",
            "back_face_down",
            np.asarray(
                [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
                dtype=np.float64,
            ),
        ),
    )
    poses = []
    for stem, label, rotation in rotations:
        transformed = (rotation @ mesh.vertices.T).T
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation
        pose[2, 3] = -float(transformed[:, 2].min())
        poses.append((stem, label, pose))
    return poses


def _write_bread_tabletop_assets(root: Path, mesh: trimesh.Trimesh) -> None:
    info = root / "processed_data" / "info"
    tabletop = info / "tabletop"
    tabletop.mkdir(parents=True, exist_ok=True)
    records = []
    for stem, label, pose in _bread_tabletop_poses(mesh):
        np.save(tabletop / f"{stem}.npy", pose)
        records.append({
            "stem": stem,
            "label": label,
            "support_surface": "-Y cap" if stem == "000" else "+Y cap",
        })
    _json(
        info / "tabletop_policy.json",
        {
            "schema_version": 1,
            "poses": records,
            "stable_pose_count": len(records),
            "recommended_bringup_pose": "000",
            "excluded": [
                "flat_bottom_edge_down",
                "crown_edge_down",
                "left_edge_down",
                "right_edge_down",
            ],
            "reason": (
                "only the two broad photographed faces are approved as stable "
                "tabletop supports; narrow-edge balancing is outside the task"
            ),
        },
    )


def build(args: argparse.Namespace) -> dict:
    config = json.loads(args.observations.read_text())
    cameras = tuple(config["cameras"])
    stereo_thickness_records: list[dict] = []
    for entry in config.get("stereo_thickness_results", []):
        result_path = (args.observations.parent / entry["result"]).resolve()
        result = json.loads(result_path.read_text(encoding="utf-8"))
        thickness_m = float(result["thickness_trimmed_mean_mm"]) * 0.001
        if not np.isfinite(thickness_m) or thickness_m <= 0.0:
            raise ValueError(f"invalid stereo thickness in {result_path}")
        stereo_thickness_records.append(
            {
                "name": entry["name"],
                "result": str(result_path),
                "result_sha256": _sha256(result_path),
                "thickness_m": thickness_m,
                "measurement": result,
            }
        )
    records: list[dict] = []
    footprints = {}
    geometry_roles = {"face_outline", "thickness"}
    for entry in config["observations"]:
        if entry["role"] not in geometry_roles:
            records.append({**entry, "used_for_geometry": False})
            continue
        directory = args.evidence_root / entry["directory"]
        estimate = estimate_board_pose(
            image_dir=_raw_image_dir(directory),
            board_config=args.board_config,
            intrinsics_path=args.calibration_dir / "intrinsics.json",
            extrinsics_path=args.calibration_dir / "extrinsics.json",
            cameras=cameras,
        )
        footprint = reconstruct_planar_footprint(
            estimate=estimate,
            mask_paths={
                camera: directory / f"{camera}_mask.png" for camera in cameras
            },
        )
        footprints[entry["name"]] = footprint
        records.append(
            {
                **entry,
                "used_for_geometry": True,
                "board_pose": estimate.as_dict(),
                "footprint": footprint.as_dict(),
                "mask_sha256": {
                    camera: _sha256(directory / f"{camera}_mask.png")
                    for camera in cameras
                },
            }
        )

    face_names = [
        item["name"] for item in config["observations"]
        if item["role"] == "face_outline"
    ]
    thickness_names = [
        item["name"] for item in config["observations"]
        if item["role"] == "thickness"
    ]
    face_extents = np.asarray(
        [footprints[name].pca_extents_m for name in face_names]
    )
    target_width_m, target_height_m = np.median(face_extents, axis=0)
    thickness_samples = [
        float(footprints[name].pca_extents_m[0]) for name in thickness_names
    ]
    # A pose balanced on a short corner does not expose a reliable full
    # contact strip at z=0. Retain upright captures whose support span covers
    # at least 75% of the measured face width, then apply a robust median.
    support_keep = [
        float(footprints[name].pca_extents_m[1]) >= 0.75 * target_width_m
        for name in thickness_names
    ]
    eligible = [
        value for value, keep in zip(thickness_samples, support_keep) if keep
    ]
    silhouette_thickness_m, eligible_keep = _robust_median(eligible)
    iterator = iter(eligible_keep)
    thickness_keep = [next(iterator) if keep else False for keep in support_keep]
    if stereo_thickness_records:
        target_thickness_m = float(np.median([
            record["thickness_m"] for record in stereo_thickness_records
        ]))
        thickness_source = "capture4_stereo_flat_surface_to_table_plane"
    else:
        target_thickness_m = silhouette_thickness_m
        thickness_source = "upright_multiview_silhouette"

    source_name = max(face_names, key=lambda name: footprints[name].area_m2)
    contour = footprints[source_name].contour_canonical_m.copy()
    contour[:, 0] *= target_width_m / np.ptp(contour[:, 0])
    contour[:, 1] *= target_height_m / np.ptp(contour[:, 1])
    contour[:, 0] -= 0.5 * (contour[:, 0].min() + contour[:, 0].max())
    contour[:, 1] -= contour[:, 1].min()
    bread = _bread_prism(contour, target_thickness_m)

    holder = trimesh.load(args.holder_stl, force="mesh", process=True)
    if float(np.max(holder.extents)) > 1.0:
        holder.apply_scale(0.001)
    holder.remove_unreferenced_vertices()
    holder.fix_normals(multibody=True)
    if not holder.is_watertight:
        raise RuntimeError("holder STL is not watertight")
    # Use the center of the holder support footprint as the object-frame
    # origin. This makes measured translations and rotations directly describe
    # the fixture center rather than one end of the source STL.
    holder_source_base_center = np.array([
        *np.mean(holder.bounds[:, :2], axis=0), holder.bounds[0, 2],
    ])
    holder.apply_translation(-holder_source_base_center)

    output = args.output_root.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    object_root = output / "object_processing"
    _build_object_tree(
        object_root / BREAD_OBJECT,
        object_name=BREAD_OBJECT, mesh=bread, color=(0.20, 0.78, 0.08),
        static_fixture=False,
    )
    _write_bread_tabletop_assets(object_root / BREAD_OBJECT, bread)
    _build_object_tree(
        object_root / HOLDER_OBJECT,
        object_name=HOLDER_OBJECT, mesh=holder, color=(0.82, 0.82, 0.82),
        static_fixture=True,
    )

    slot_clear_width_m = 0.024
    seated = np.eye(4)
    seated[:3, 3] = [0.0, 0.0, 0.005]
    task = {
        "schema_version": 1,
        "units": "m",
        "bread_object": BREAD_OBJECT,
        "holder_object": HOLDER_OBJECT,
        "bread_frame": {
            "x": "face width",
            "y": "thickness / holder-slot normal",
            "z": "height from flat bottom to crown",
        },
        "holder_frame": {
            "origin": "center of the support footprint on the base plane",
            "x": "50 mm trough length",
            "y": "slot-width direction",
            "z": "up / placement direction",
        },
        "slot_clear_width_m": slot_clear_width_m,
        "bread_thickness_m": target_thickness_m,
        "total_slot_clearance_m": slot_clear_width_m - target_thickness_m,
        "holder_from_bread_seated": seated.tolist(),
        "placement_axis_holder": [0.0, 0.0, -1.0],
        "preplacement_offset_m": 0.03,
        "bread_tabletop_pose_policy": {
            "path": (
                f"object_processing/{BREAD_OBJECT}/processed_data/info/"
                "tabletop_policy.json"
            ),
            "allowed_stems": ["000", "001"],
            "allowed_labels": ["front_face_down", "back_face_down"],
        },
        "seated_transform_status": "geometry-derived; live pose validation required",
    }
    _json(output / "bread_transfer_task.json", task)
    reconstruction = {
        "schema_version": 1,
        "method": (
            "calibrated multiview board-plane silhouette face outline; "
            "Capture4 stereo flat-surface thickness; prismatic extrusion"
        ),
        "cameras": list(cameras),
        "face_source_observation": source_name,
        "face_dimension_samples_m": face_extents.tolist(),
        "target_width_m": float(target_width_m),
        "target_height_m": float(target_height_m),
        "thickness_samples_m": thickness_samples,
        "thickness_support_span_m": [
            float(footprints[name].pca_extents_m[1])
            for name in thickness_names
        ],
        "thickness_samples_kept": thickness_keep,
        "silhouette_thickness_audit_m": silhouette_thickness_m,
        "stereo_thickness_records": stereo_thickness_records,
        "thickness_source": thickness_source,
        "target_thickness_m": target_thickness_m,
        "holder_slot_prior_used_as_limit": True,
        "holder_slot_clear_width_m": slot_clear_width_m,
        "bread_mesh": {
            "vertices": int(len(bread.vertices)),
            "faces": int(len(bread.faces)),
            "watertight": bool(bread.is_watertight),
            "volume_m3": float(bread.volume),
            "bounds_m": bread.bounds.tolist(),
        },
        "holder_mesh": {
            "source": str(args.holder_stl),
            "source_sha256": _sha256(args.holder_stl),
            "source_base_center_m": holder_source_base_center.tolist(),
            "object_from_source_translation_m": (-holder_source_base_center).tolist(),
            "vertices": int(len(holder.vertices)),
            "faces": int(len(holder.faces)),
            "watertight": bool(holder.is_watertight),
            "bounds_m": holder.bounds.tolist(),
        },
        "observations": records,
    }
    _json(output / "reconstruction_report.json", reconstruction)
    shutil.copy2(args.holder_stl, output / "source_bread_slice_stand.stl")
    manifest = {
        "schema_version": 1,
        "task": "rigid_bread_holder_transfer",
        "geometry_ready": True,
        "runtime_ready": False,
        "objects": {
            "bread": BREAD_OBJECT,
            "holder": HOLDER_OBJECT,
        },
        "task_geometry": "bread_transfer_task.json",
        "reconstruction_report": "reconstruction_report.json",
        "remaining_runtime_assets": [
            "FoundPose representation for bread",
            "FoundPose representation for holder",
            "MV-GoTrack onboarding representation for bread and holder",
            "Robotiq bread grasp candidates and physical grasp validation",
            "collision-aware pick-transfer-place trajectory validation",
            "physical validation of holder seated transform",
        ],
    }
    _json(output / "asset_manifest.json", manifest)
    _json(
        output / "GENERATION_REQUIRED.json",
        {
            "status": "geometry_complete_runtime_onboarding_required",
            "robot_ready": False,
            "remaining": manifest["remaining_runtime_assets"],
        },
    )
    return {
        "output": str(output), "task": task,
        "reconstruction": reconstruction, "manifest": manifest,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    parser.add_argument(
        "--observations", type=Path,
        default=here / "config" / "observations_20261217.json",
    )
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--board-config", type=Path, required=True)
    parser.add_argument(
        "--holder-stl", type=Path,
        default=here / "assets" / "source" / "bread_slice_stand.stl",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(build(parse_args()), indent=2))
