#!/usr/bin/env python3
"""Export MV-GoTrack/controller evidence into the task-agnostic estimator API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from precision_layer.physical_observation import export_physical_observation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracker_journal", type=Path)
    parser.add_argument("program", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument(
        "--partition", choices=("train", "validation", "test"),
        required=True)
    parser.add_argument(
        "--entity-id", default="payload",
        help="constraint-program entity represented by the tracker pose")
    parser.add_argument(
        "--object-name", default=None,
        help="optional exact forgehand.tracked_pose.v1 object filter")
    parser.add_argument(
        "--controller-trace", type=Path, action="append", default=[],
        help="repeat for measured lift/transfer controller_trace.json files")
    args = parser.parse_args()
    observation, manifest = export_physical_observation(
        tracker_journal=args.tracker_journal,
        program_path=args.program,
        output_directory=args.output_directory,
        case_id=args.case_id,
        partition=args.partition,
        entity_id=args.entity_id,
        object_name=args.object_name,
        controller_traces=args.controller_trace,
    )
    print(json.dumps({
        "observation": str(observation),
        "manifest": str(manifest),
    }, indent=2))


if __name__ == "__main__":
    main()
