#!/usr/bin/env python3
"""Validate and summarize the portable bread-transfer runtime assets."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


OBJECTS = ("bread_slice_rigid_v1", "bread_slice_stand_v1")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    temporary.replace(path)


def build_runtime_status(asset_root: Path) -> dict:
    root = Path(asset_root).expanduser().resolve()
    validation_path = root / "validation_report.json"
    task_path = root / "bread_transfer_task.json"
    required_geometry = [
        task_path,
        validation_path,
        root / "object_processing/bread_slice_rigid_v1/processed_data/mesh/coacd.obj",
        root / "object_processing/bread_slice_stand_v1/processed_data/mesh/static_collision.obj",
    ]
    missing_geometry = [str(path.relative_to(root)) for path in required_geometry
                        if not path.is_file()]
    validation_pass = False
    if validation_path.is_file():
        validation_pass = bool(json.loads(
            validation_path.read_text(encoding="utf-8")).get("pass"))

    foundpose = {}
    for object_name in OBJECTS:
        relative = Path(
            f"foundpose_assets/{object_name}/object_repre/v1/"
            f"{object_name}/1/repre.pth")
        path = root / relative
        foundpose[object_name] = {
            "path": str(relative),
            "ready": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": _sha256(path) if path.is_file() else None,
        }

    geometry_ready = not missing_geometry and validation_pass
    perception_assets_ready = all(row["ready"] for row in foundpose.values())
    code_ready = geometry_ready and perception_assets_ready
    remaining = []
    if not geometry_ready:
        remaining.append("repair or regenerate missing/invalid geometry assets")
    if not perception_assets_ready:
        remaining.append("finish missing FoundPose object representations")
    remaining.extend([
        "resolve any live-scene SAM/FoundPose mismatch until planning_ready is true",
        "run full collision/IK/axis-motion plan-only preflight from live robot state",
        "physically validate the fixed top grasp and CAD-derived seated transform",
        "execute and observe one complete holder-to-holder transfer",
    ])
    return {
        "schema": "bread_transfer_runtime_status_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "asset_root": str(root),
        "geometry_ready": geometry_ready,
        "geometry_validation_pass": validation_pass,
        "missing_geometry": missing_geometry,
        "foundpose": foundpose,
        "perception_assets_ready": perception_assets_ready,
        "planning_implementation_ready": True,
        "runtime_code_ready": code_ready,
        "physical_validation_complete": False,
        "robot_ready": False,
        "pose_policy": "autodex_multiview_full_se3_no_support_constraint",
        "motion_policy": {
            "grasp": "fixed bread-relative Robotiq top grasp",
            "extraction": "measured source-holder outward axis",
            "preplacement": "target-holder full-SE3 composition at 30 mm offset",
            "placement": "measured target-holder inward axis",
            "retreat": "measured target-holder outward axis",
        },
        "online_tracking": {
            "connected": False,
            "required_for_initial_poc": False,
            "note": "current runtime uses one full-SE3 scene capture before motion",
        },
        "remaining": remaining,
    }


def write_runtime_status(asset_root: Path) -> dict:
    root = Path(asset_root).expanduser().resolve()
    status = build_runtime_status(root)
    _atomic_json(root / "runtime_status.json", status)
    manifest = {
        "schema_version": 2,
        "task": "rigid_bread_holder_transfer",
        "geometry_ready": status["geometry_ready"],
        "perception_assets_ready": status["perception_assets_ready"],
        "runtime_code_ready": status["runtime_code_ready"],
        "physical_validation_complete": False,
        "objects": {
            "bread": "bread_slice_rigid_v1",
            "holder": "bread_slice_stand_v1",
        },
        "task_geometry": "bread_transfer_task.json",
        "reconstruction_report": "reconstruction_report.json",
        "runtime_status": "runtime_status.json",
        "foundpose": status["foundpose"],
        "remaining": status["remaining"],
    }
    _atomic_json(root / "asset_manifest.json", manifest)
    _atomic_json(root / "GENERATION_REQUIRED.json", {
        "status": (
            "runtime_assets_complete_physical_validation_required"
            if status["runtime_code_ready"] else
            "runtime_assets_incomplete"),
        "robot_ready": False,
        "remaining": status["remaining"],
        "authoritative_status": "runtime_status.json",
    })
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset_root", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    status = (write_runtime_status(args.asset_root) if args.write else
              build_runtime_status(args.asset_root))
    print(json.dumps(status, indent=2, sort_keys=True))
    return 0 if status["runtime_code_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
