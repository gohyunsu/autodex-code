#!/usr/bin/env python3
"""Export contact-start RL evaluations to the common research schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
DEMO = REPOSITORY / "demo" / "precision-insertion"
sys.path.insert(0, str(DEMO))

from precision_insertion.proprioception_research_episode import (  # noqa: E402
    adapt_proprioception_episode,
    source_report_sha256,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--method-version", required=True)
    parser.add_argument("--split", default="development",
                        choices=("development", "validation", "held_out", "final"))
    parser.add_argument("--task-variant", required=True)
    parser.add_argument("--object-id", required=True)
    parser.add_argument("--target-id", required=True)
    parser.add_argument("--clearance-mm", type=float)
    parser.add_argument("--target-pose-id", required=True)
    parser.add_argument("--geometry-split", required=True)
    parser.add_argument("--geometry-generalization-contract", required=True,
                        choices=(
                            "seen_geometry",
                            "held_out_instance_known_geometry",
                            "held_out_family_known_geometry",
                            "held_out_instance_unknown_geometry",
                            "held_out_family_unknown_geometry"))
    parser.add_argument("--symmetry-group")
    parser.add_argument("--attachment", required=True,
                        choices=("fixed", "repeatable_grasp", "randomized_grasp"))
    parser.add_argument("--robot", default="Franka FR3")
    parser.add_argument("--end-effector", default="Robotiq 2F-85")
    parser.add_argument("--code-revision")
    parser.add_argument("--training-manifest")
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    episodes = report.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        parser.error("report has no episode list")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    common = {
        "method_name": args.method_name,
        "method_version": args.method_version,
        "split": args.split,
        "task_variant": args.task_variant,
        "object_id": args.object_id,
        "target_id": args.target_id,
        "clearance_mm": args.clearance_mm,
        "target_pose_id": args.target_pose_id,
        "geometry_split": args.geometry_split,
        "geometry_generalization_contract": args.geometry_generalization_contract,
        "symmetry_group": args.symmetry_group,
        "attachment": args.attachment,
        "robot": args.robot,
        "end_effector": args.end_effector,
        "code_revision": args.code_revision,
        "training_manifest": args.training_manifest,
    }
    for index in range(len(episodes)):
        record = adapt_proprioception_episode(args.report, index, **common)
        path = output_dir / f"episode_{index:04d}_seed_{record['condition']['randomization_seed']}.json"
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
        rows.append({
            "episode_index": index,
            "episode_id": record["episode_id"],
            "path": str(path),
            "success": record["outcome"]["task_success"],
            "primary_category": record["outcome"]["primary_category"],
        })
    manifest = {
        "schema": "precision_research_episode_export_v1",
        "source_report": str(args.report.expanduser().resolve()),
        "source_report_sha256": source_report_sha256(args.report),
        "source_schema": report.get("schema"),
        "episodes": len(rows),
        "successes": sum(row["success"] for row in rows),
        "records": rows,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
