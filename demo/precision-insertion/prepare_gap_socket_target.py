#!/usr/bin/env python3
"""Create gap-specific socket relocation targets from one commissioned pose.

The copied transform is a desired robot-frame fixture location, not a
perception result. Each replay trial still measures the physically installed
3/5 mm socket afresh before deciding whether relocation is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from precision_insertion.assets import AssetPaths
from precision_insertion.config import select_mode


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--source-target", type=Path, required=True)
    parser.add_argument("--gap-mm", type=int, choices=(3, 5), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    source = args.source_target.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    pose = payload["socket_pose_robot"]
    if (not isinstance(pose, list) or len(pose) != 4 or
            any(not isinstance(row, list) or len(row) != 4 for row in pose)):
        raise ValueError("source target lacks a 4x4 socket_pose_robot")
    mode = select_mode("cylinder", args.gap_mm)
    mesh = AssetPaths(
        args.shared_root.expanduser().resolve(), mode).socket_collision_mesh
    if not mesh.is_file():
        raise FileNotFoundError(mesh)
    record = {
        "schema": "precision_insertion_socket_relocation_target_v1",
        "created_at_s": time.time(),
        "role": "derived_same_robot_target_pose_for_gap_replay",
        "scope": (
            "desired_fixture_pose_only_not_a_measured_session_calibration"),
        "mode": {
            "family": mode.family,
            "gap_mm": mode.gap_mm,
            "key_object": mode.key_object,
            "socket_object": mode.socket_object,
        },
        "socket_pose_robot": pose,
        "socket_collision_mesh": str(mesh),
        "socket_collision_mesh_sha256": sha256(mesh),
        "source_target": str(source),
        "source_target_sha256": sha256(source),
        "measurement_policy": (
            "fresh_gap_specific_socket_measurement_before_every_trial"),
    }
    atomic_json(output, record)
    print(json.dumps({
        "output": str(output), "gap_mm": args.gap_mm,
        "socket_collision_mesh": str(mesh),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
