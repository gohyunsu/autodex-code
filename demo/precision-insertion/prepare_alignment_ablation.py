#!/usr/bin/env python3
"""Prepare relocated assets and paired 12-trial alignment campaigns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from precision_insertion.alignment_ablation import (
    materialize_relocated_assets,
    prepare_ablation_pair,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    relocate = sub.add_parser("relocate")
    relocate.add_argument("--old-c2r", type=Path, required=True)
    relocate.add_argument("--new-c2r", type=Path, required=True)
    relocate.add_argument("--old-calibration-dir", type=Path, required=True)
    relocate.add_argument("--new-calibration-dir", type=Path, required=True)
    relocate.add_argument("--source-table-plane", type=Path, required=True)
    relocate.add_argument("--source-position-catalog", type=Path, required=True)
    relocate.add_argument("--source-socket-targets-root",
                          type=Path, required=True)
    relocate.add_argument("--output-root", type=Path, required=True)
    pair = sub.add_parser("prepare-pair")
    pair.add_argument("--pair-root", type=Path, required=True)
    pair.add_argument("--position-catalog", type=Path, required=True)
    pair.add_argument("--gap-mm", type=int, choices=(1, 3, 5), required=True)
    pair.add_argument("--repeats", type=int, default=3)
    pair.add_argument("--grasp-relation", type=Path)
    pair.add_argument(
        "--upright-adaptation", default="top_down_pad",
        choices=("top_down_pad",))
    args = parser.parse_args(argv)
    if args.command == "relocate":
        result = materialize_relocated_assets(
            old_c2r_path=args.old_c2r, new_c2r_path=args.new_c2r,
            old_calibration_dir=args.old_calibration_dir,
            new_calibration_dir=args.new_calibration_dir,
            source_table_plane_path=args.source_table_plane,
            source_position_catalog_path=args.source_position_catalog,
            source_socket_targets_root=args.source_socket_targets_root,
            output_root=args.output_root)
    else:
        result = prepare_ablation_pair(
            pair_root=args.pair_root,
            position_catalog_path=args.position_catalog,
            gap_mm=args.gap_mm, repeats=args.repeats,
            grasp_relation_path=args.grasp_relation,
            upright_adaptation=args.upright_adaptation)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
