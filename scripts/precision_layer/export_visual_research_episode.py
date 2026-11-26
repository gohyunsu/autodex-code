#!/usr/bin/env python3
"""Export one finalized visual attempt to precision_research_episode_v1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
DEMO = REPOSITORY / "demo" / "precision-insertion"
sys.path.insert(0, str(DEMO))

from precision_insertion.research_episode import adapt_visual_attempt  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt_dir", type=Path)
    parser.add_argument("--method-family", required=True, choices=(
        "open_loop", "mvgotrack_modular", "proprioception_contact",
        "fixed_handoff", "direct_vla", "task_belief",
        "geometry_conditioned_inference"))
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--method-version", required=True)
    parser.add_argument("--split", default="development",
                        choices=("development", "validation", "held_out", "final"))
    parser.add_argument("--target-pose-id", required=True)
    parser.add_argument("--visibility", default="partial",
                        choices=("full", "partial", "contact_occluded", "unknown"))
    parser.add_argument("--attachment", default="tabletop_pick", choices=(
        "fixed", "repeatable_grasp", "randomized_grasp", "tabletop_pick"))
    parser.add_argument("--robot", default="Franka FR3")
    parser.add_argument("--end-effector", required=True)
    parser.add_argument("--code-revision")
    parser.add_argument("--video", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = adapt_visual_attempt(
        args.attempt_dir,
        method_family=args.method_family,
        method_name=args.method_name,
        method_version=args.method_version,
        split=args.split,
        target_pose_id=args.target_pose_id,
        visibility=args.visibility,
        attachment=args.attachment,
        robot=args.robot,
        end_effector=args.end_effector,
        videos=args.video,
        code_revision=args.code_revision,
    )
    rendered = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
