#!/usr/bin/env python3
"""Validate generated bread-transfer geometry and measurement provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _close(name: str, actual: float, expected: float, tolerance: float) -> dict:
    error = abs(actual - expected)
    return {
        "name": name,
        "pass": bool(error <= tolerance),
        "actual": float(actual),
        "expected": float(expected),
        "absolute_error": float(error),
        "tolerance": float(tolerance),
    }


def validate(root: Path) -> dict:
    task = json.loads((root / "bread_transfer_task.json").read_text())
    report = json.loads((root / "reconstruction_report.json").read_text())
    bread_id = task["bread_object"]
    holder_id = task["holder_object"]
    bread_root = root / "object_processing" / bread_id
    holder_root = root / "object_processing" / holder_id
    bread_mesh = trimesh.load(
        bread_root / "processed_data" / "mesh" / "simplified.obj",
        force="mesh", process=True)
    holder_mesh = trimesh.load(
        holder_root / "processed_data" / "mesh" / "simplified.obj",
        force="mesh", process=True)

    checks: list[dict] = []
    checks.extend([
        {"name": "bread_watertight", "pass": bool(bread_mesh.is_watertight)},
        {"name": "holder_watertight", "pass": bool(holder_mesh.is_watertight)},
        {"name": "bread_positive_volume", "pass": bool(bread_mesh.volume > 0)},
        {"name": "holder_positive_volume", "pass": bool(holder_mesh.volume > 0)},
    ])
    holder_base_center = np.array([
        *np.mean(holder_mesh.bounds[:, :2], axis=0), holder_mesh.bounds[0, 2],
    ])
    checks.append({
        "name": "holder_object_origin_is_base_center",
        "pass": bool(np.linalg.norm(holder_base_center) <= 1e-9),
        "derived_base_center_m": holder_base_center.tolist(),
    })
    seated = np.asarray(task["holder_from_bread_seated"], dtype=np.float64)
    checks.append({
        "name": "seated_bread_is_centered_in_holder_xy",
        "pass": bool(np.linalg.norm(seated[:2, 3]) <= 1e-12),
        "seated_translation_m": seated[:3, 3].tolist(),
    })
    checks.append({
        "name": "holder_frame_origin_is_documented",
        "pass": task.get("holder_frame", {}).get("origin")
        == "center of the support footprint on the base plane",
    })

    checks.append(_close(
        "bread_mesh_thickness_matches_task",
        float(bread_mesh.extents[1]), float(task["bread_thickness_m"]), 1e-8))
    checks.append(_close(
        "task_clearance_arithmetic",
        float(task["total_slot_clearance_m"]),
        float(task["slot_clear_width_m"] - task["bread_thickness_m"]), 1e-12))
    checks.append({
        "name": "bread_fits_holder_slot",
        "pass": bool(task["bread_thickness_m"] < task["slot_clear_width_m"]),
        "bread_thickness_m": float(task["bread_thickness_m"]),
        "slot_clear_width_m": float(task["slot_clear_width_m"]),
    })

    stereo = report.get("stereo_thickness_records", [])
    checks.append({
        "name": "two_independent_stereo_faces",
        "pass": len(stereo) == 2,
        "count": len(stereo),
    })
    if len(stereo) == 2:
        stereo_values = np.asarray(
            [entry["thickness_m"] for entry in stereo], dtype=np.float64)
        checks.append(_close(
            "mesh_thickness_matches_stereo_median",
            float(bread_mesh.extents[1]), float(np.median(stereo_values)), 1e-8))
        checks.append({
            "name": "stereo_faces_agree_submillimeter",
            "pass": bool(np.ptp(stereo_values) < 0.001),
            "range_m": float(np.ptp(stereo_values)),
        })
        for entry in stereo:
            measurement = entry["measurement"]
            checks.extend([
                {
                    "name": f"{entry['name']}_stereo_order_corrected",
                    "pass": bool(measurement["camera_order_auto_corrected"]),
                    "left_camera": measurement["left_camera"],
                    "right_camera": measurement["right_camera"],
                },
                {
                    "name": f"{entry['name']}_table_plane_submillimeter_median",
                    "pass": bool(
                        measurement["table_plane_residual_median_mm"] < 1.0),
                    "residual_median_mm": float(
                        measurement["table_plane_residual_median_mm"]),
                },
            ])
            result_path = Path(entry["result"])
            checks.append({
                "name": f"{entry['name']}_measurement_hash",
                "pass": bool(
                    result_path.is_file()
                    and _sha256(result_path) == entry["result_sha256"]),
                "path": str(result_path),
            })

    required = {
        bread_root / "raw_mesh" / f"{bread_id}.obj",
        bread_root / "processed_data" / "mesh" / "coacd.obj",
        bread_root / "processed_data" / "urdf" / "coacd.urdf",
        bread_root / "processed_data" / "info" / "symmetry.json",
        holder_root / "raw_mesh" / f"{holder_id}.obj",
        holder_root / "processed_data" / "mesh" / "static_collision.obj",
        holder_root / "processed_data" / "urdf" / "static_exact.urdf",
        holder_root / "processed_data" / "info" / "symmetry.json",
    }
    checks.append({
        "name": "required_runtime_files",
        "pass": all(path.is_file() for path in required),
        "missing": [str(path) for path in sorted(required) if not path.is_file()],
    })
    passed = all(check["pass"] for check in checks)
    return {
        "schema_version": 1,
        "asset_root": str(root),
        "pass": passed,
        "checks": checks,
        "bread_bounds_m": bread_mesh.bounds.tolist(),
        "holder_bounds_m": holder_mesh.bounds.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("asset_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate(args.asset_root.expanduser().resolve())
    payload = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
