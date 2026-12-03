#!/usr/bin/env python3
"""Create a provenance-preserving hand-eye session without duplicate poses."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _pose_distance(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    translation_mm = float(
        np.linalg.norm(second[:3, 3] - first[:3, 3]) * 1000.0)
    relative = np.linalg.inv(first) @ second
    rotation_deg = float(np.degrees(
        Rotation.from_matrix(relative[:3, :3]).magnitude()))
    return translation_mm, rotation_deg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--translation-threshold-mm", type=float, default=2.0)
    parser.add_argument("--rotation-threshold-deg", type=float, default=1.0)
    parser.add_argument(
        "--exclude-capture", action="append", default=[], metavar="INDEX",
        help="numbered capture to exclude explicitly; repeat as needed")
    parser.add_argument(
        "--exclusion-reason", default="operator_excluded_pose",
        help="provenance reason recorded for explicit exclusions")
    args = parser.parse_args(argv)
    if (args.translation_threshold_mm < 0 or
            args.rotation_threshold_deg < 0):
        parser.error("duplicate thresholds must be non-negative")

    source = args.session_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"deduplicated session already exists: {output}")
    capture_dirs = sorted(
        path for path in source.iterdir()
        if path.is_dir() and path.name.isdigit())
    if not capture_dirs:
        raise RuntimeError(f"no numbered captures in {source}")

    kept: list[tuple[Path, np.ndarray, dict]] = []
    excluded = []
    explicit_exclusions = {str(value).zfill(4)
                           for value in args.exclude_capture}
    known_captures = {path.name for path in capture_dirs}
    unknown = sorted(explicit_exclusions - known_captures)
    if unknown:
        raise ValueError(f"unknown captures requested for exclusion: {unknown}")
    for capture_dir in capture_dirs:
        if capture_dir.name in explicit_exclusions:
            excluded.append({
                "capture": capture_dir.name,
                "reason": args.exclusion_reason,
            })
            continue
        record = json.loads(
            (capture_dir / "capture.json").read_text(encoding="utf-8"))
        transform = np.asarray(
            record["robot_after"]["T_robot_ee"], dtype=np.float64)
        if transform.shape != (4, 4):
            raise ValueError(f"invalid robot pose in {capture_dir}")
        duplicate = None
        for kept_dir, kept_transform, _ in kept:
            translation_mm, rotation_deg = _pose_distance(
                kept_transform, transform)
            if (translation_mm <= args.translation_threshold_mm and
                    rotation_deg <= args.rotation_threshold_deg):
                duplicate = {
                    "capture": capture_dir.name,
                    "duplicate_of": kept_dir.name,
                    "reason": "duplicate_pose",
                    "translation_mm": translation_mm,
                    "rotation_deg": rotation_deg,
                }
                break
        if duplicate is None:
            kept.append((capture_dir, transform, record))
        else:
            excluded.append(duplicate)

    output.mkdir(parents=True, exist_ok=False)
    try:
        for capture_dir, _, _ in kept:
            shutil.copytree(
                capture_dir, output / capture_dir.name, copy_function=os.link)

        source_manifest = json.loads(
            (source / "session.json").read_text(encoding="utf-8"))
        deduplication = {
            "method": "greedy_full_ee_pose_first_observation",
            "translation_threshold_mm": args.translation_threshold_mm,
            "rotation_threshold_deg": args.rotation_threshold_deg,
            "source_session": str(source),
            "input_capture_count": len(capture_dirs),
            "output_capture_count": len(kept),
            "kept_captures": [path.name for path, _, _ in kept],
            "excluded_captures": excluded,
            "created_at": datetime.now().astimezone().isoformat(),
        }
        source_manifest["capture_mode"] = (
            "deduplicated_automatic_taught_trajectory_replay")
        source_manifest["deduplication"] = deduplication
        _write_json(output / "session.json", source_manifest)
        _write_json(output / "deduplication.json", deduplication)

        waypoints = []
        for capture_dir, _, record in kept:
            state = record["robot_after"]
            waypoint = {
                "capture_index": int(record["capture_index"]),
                "qpos": state["qpos"],
                "T_robot_ee": state["T_robot_ee"],
            }
            if "source_waypoint" in record:
                waypoint["source_waypoint"] = int(record["source_waypoint"])
            waypoints.append(waypoint)
        _write_json(output / "trajectory.json", {
            "schema_version": 1,
            "source": "deduplicated_stationary_handeye_captures",
            "source_session": str(source),
            "waypoint_count": len(waypoints),
            "waypoints": waypoints,
        })
        np.save(output / "trajectory_qpos.npy", np.asarray(
            [row["qpos"] for row in waypoints], dtype=np.float64))
        np.save(output / "trajectory_T_robot_ee.npy", np.asarray(
            [row["T_robot_ee"] for row in waypoints], dtype=np.float64))
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise

    print(json.dumps(deduplication, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
