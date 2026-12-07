#!/usr/bin/env python3
"""Prepare 3/5 mm upright replay campaigns from completed 1 mm positions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from precision_insertion.campaign_replay import (
    prepare_replay_campaign,
    write_position_catalog,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sync = sub.add_parser("sync-positions")
    sync.add_argument("--fixed-campaign", type=Path, action="append",
                      default=[])
    sync.add_argument("--random-root", type=Path, action="append", default=[])
    sync.add_argument("--output", type=Path, required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--position-catalog", type=Path, required=True)
    prepare.add_argument("--gap-mm", type=int, choices=(1, 3, 5), required=True)
    prepare.add_argument("--campaign-root", type=Path, required=True)
    prepare.add_argument("--repeats", type=int, default=3)
    prepare.add_argument("--campaign-tag")
    args = parser.parse_args(argv)

    if args.command == "sync-positions":
        payload = write_position_catalog(
            args.output, fixed_campaigns=args.fixed_campaign,
            random_roots=args.random_root)
        print(json.dumps({
            "output": str(args.output.expanduser().resolve()),
            "positions_observed": payload["positions_observed"],
            "positions_replayable": payload["positions_replayable"],
        }, indent=2))
        return 0
    manifest = prepare_replay_campaign(
        campaign_root=args.campaign_root,
        position_catalog_path=args.position_catalog,
        gap_mm=args.gap_mm, repeats=args.repeats,
        campaign_tag=args.campaign_tag)
    print(json.dumps({
        "campaign_root": manifest["campaign_root"],
        "gap_mm": manifest["gap_mm"],
        "positions": manifest["grid"]["shape"][1],
        "expected_trials": manifest["expected_trials"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
