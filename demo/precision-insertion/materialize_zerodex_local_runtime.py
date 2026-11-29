#!/usr/bin/env python3
"""Materialize the ZeroDex live runtime on the main PC's local SSD.

NAS is read only during this explicit preparation command. The resulting
runtime contains regular files rather than NAS-pointing symlinks, and active
JSON paths are rebound to the local tree. Live launchers never invoke this
script or copy data to/from NAS.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

from precision_insertion.project_layout import (
    local_project_root, nas_project_root, path_is_on_nas,
)


def _rsync(source: Path, destination: Path, *extra: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    print(f"[local-runtime] {source} -> {destination}", flush=True)
    subprocess.run([
        "rsync", "-a", "--no-owner", "--no-group", "--no-perms", *extra,
        str(source) + "/", str(destination) + "/",
    ], check=True)


def _rewrite(value, replacements: tuple[tuple[str, str], ...], *,
             qwen_model: Path, sam_checkpoint: Path,
             daemon_binary: Path):
    if isinstance(value, dict):
        return {key: _rewrite(child, replacements,
                              qwen_model=qwen_model,
                              sam_checkpoint=sam_checkpoint,
                              daemon_binary=daemon_binary)
                for key, child in value.items()}
    if isinstance(value, list):
        return [_rewrite(child, replacements,
                         qwen_model=qwen_model,
                         sam_checkpoint=sam_checkpoint,
                         daemon_binary=daemon_binary)
                for child in value]
    if not isinstance(value, str):
        return value
    result = value
    for old, new in replacements:
        result = result.replace(old, new)
    if result.endswith("/AutoDex/models/Qwen3-VL-2B-Instruct"):
        return str(qwen_model)
    if result.endswith("/AutoDex/weights/sam3/sam3.pt"):
        return str(sam_checkpoint)
    if result.endswith("/franka_daemon/build/franka_daemon"):
        return str(daemon_binary)
    return result


def materialize(*, source_shared: Path, destination_shared: Path,
                qwen_model: Path, sam_checkpoint: Path,
                daemon_binary: Path, gaps_mm: tuple[int, ...] = (5,)) -> dict:
    source_shared = source_shared.expanduser().resolve()
    destination_shared = destination_shared.expanduser().resolve()
    qwen_model = qwen_model.expanduser().resolve()
    sam_checkpoint = sam_checkpoint.expanduser().resolve()
    daemon_binary = daemon_binary.expanduser().resolve()
    if not path_is_on_nas(source_shared):
        raise ValueError("source_shared must be the explicit NAS source")
    if path_is_on_nas(destination_shared):
        raise ValueError("destination_shared must be local")
    for required in (qwen_model, sam_checkpoint, daemon_binary):
        if not required.exists() or path_is_on_nas(required):
            raise FileNotFoundError(f"required local dependency missing: {required}")

    source_stage = (source_shared / "AutoDex/precision_insertion/"
                    "zerodex_capture4")
    destination_stage = (destination_shared / "AutoDex/precision_insertion/"
                          "zerodex_capture4")
    if not (source_stage / "launch.json").is_file():
        raise FileNotFoundError(f"source runtime is incomplete: {source_stage}")

    # Copy only immutable live inputs. Historical request images, stage runs,
    # archives and robot dependency snapshots are not read by the live path.
    _rsync(source_stage, destination_stage,
           "--exclude=calibration", "--exclude=robot_deps",
           "--exclude=runs", "--exclude=archive",
           "--exclude=*_request_*")
    _rsync(source_stage / "calibration", destination_stage / "calibration",
           "--copy-links")
    _rsync(source_shared / "object_processing",
           destination_shared / "object_processing", "--copy-links")
    for end_effector in ("inspire", "franka_gripper", "robotiq_2f85"):
        candidate_source = (source_shared / "AutoDex/candidates" /
                            end_effector / "v8" /
                            "precision_key_cylinder_r15_h80")
        if candidate_source.is_dir():
            _rsync(candidate_source, destination_shared /
                   "AutoDex/candidates" / end_effector / "v8" /
                   "precision_key_cylinder_r15_h80", "--copy-links")
        scene_source = (source_shared / "AutoDex/scene" / end_effector /
                        "precision_key_cylinder_r15_h80")
        if scene_source.is_dir():
            _rsync(scene_source, destination_shared / "AutoDex/scene" /
                   end_effector / "precision_key_cylinder_r15_h80",
                   "--copy-links")
    fixtures = source_shared / "AutoDex/precision_insertion/fixtures"
    if fixtures.is_dir():
        _rsync(fixtures, destination_shared /
               "AutoDex/precision_insertion/fixtures", "--copy-links")

    # The main process validates the exact FoundPose representations before it
    # asks capture4 to initialize perception. Keep only the active cylinder key
    # and selected socket gaps local rather than copying every historical object.
    source_foundpose = (
        nas_project_root() / "assets/shared_data/AutoDex/foundpose_assets"
    ).resolve()
    foundpose_objects = ["precision_key_cylinder_r15_h80", *(
        f"precision_socket_cylinder_gap_{gap:02d}mm" for gap in gaps_mm)]
    for object_name in foundpose_objects:
        source_object = source_foundpose / object_name
        if not source_object.is_dir():
            raise FileNotFoundError(
                f"FoundPose object is missing from NAS: {source_object}")
        representation = (source_object / "object_repre/v1" / object_name /
                          "1")
        if not (representation / "repre.pth").is_file():
            raise FileNotFoundError(
                f"FoundPose representation is missing: {representation}")
        _rsync(representation, destination_shared / "AutoDex/foundpose_assets" /
               object_name / "object_repre/v1" / object_name / "1",
               "--copy-links")

    source_assets = (nas_project_root() / "assets/shared_data").resolve()
    replacements = (
        (str(source_shared), str(destination_shared)),
        (str(source_assets), str(destination_shared)),
        ("/home/robot/shared_data", str(destination_shared)),
    )
    rewritten = 0
    for path in destination_shared.rglob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        updated = _rewrite(record, replacements, qwen_model=qwen_model,
                           sam_checkpoint=sam_checkpoint,
                           daemon_binary=daemon_binary)
        if updated != record:
            path.write_text(json.dumps(
                updated, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8")
            rewritten += 1

    nas_links = [str(path) for path in destination_shared.rglob("*")
                 if path.is_symlink() and path_is_on_nas(path.resolve())]
    if nas_links:
        raise RuntimeError(f"local runtime retains NAS symlinks: {nas_links[:3]}")
    active_json = (destination_stage / "launch.json",
                   destination_stage / "franka_runtime.json")
    for path in active_json:
        if "/mnt/paradex2" in path.read_text(encoding="utf-8"):
            raise RuntimeError(f"active JSON retains a NAS path: {path}")

    manifest = {
        "schema": "precision_insertion_local_runtime_v1",
        "materialized_at": datetime.now(timezone.utc).isoformat(),
        "source_shared": str(source_shared),
        "destination_shared": str(destination_shared),
        "qwen_model": str(qwen_model),
        "sam_checkpoint": str(sam_checkpoint),
        "daemon_binary": str(daemon_binary),
        "foundpose_objects": foundpose_objects,
        "rewritten_json_count": rewritten,
        "file_count": sum(path.is_file()
                          for path in destination_shared.rglob("*")),
        "live_policy": "nas_not_used_after_materialization",
    }
    manifest_path = destination_shared / "LOCAL_RUNTIME_MANIFEST.json"
    manifest_path.write_text(json.dumps(
        manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    local = local_project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-shared", type=Path, default=(
        nas_project_root() / "runtime/active_shared_data"))
    parser.add_argument("--destination-shared", type=Path, default=(
        local / "runtime/active_shared_data"))
    parser.add_argument("--qwen-model", type=Path, default=(
        local / "cache/models/Qwen3-VL-2B-Instruct"))
    parser.add_argument("--sam-checkpoint", type=Path, default=(
        local / "cache/models/sam3.pt"))
    parser.add_argument("--daemon-binary", type=Path, default=Path(
        "/home/hyunsu/vive-teleop/franka_control/franka_daemon/build/"
        "franka_daemon"))
    parser.add_argument("--gaps-mm", default="5",
                        help="comma-separated socket gaps to materialize")
    args = parser.parse_args()
    args.gaps_mm = tuple(int(value) for value in args.gaps_mm.split(",")
                         if value.strip())
    if not args.gaps_mm or any(value not in {1, 3, 5, 10, 15, 20}
                               for value in args.gaps_mm):
        parser.error("--gaps-mm must contain 1,3,5,10,15,20")
    print(json.dumps(materialize(**vars(args)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
