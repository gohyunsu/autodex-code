#!/usr/bin/env python3
"""Report native payload-contact coverage in a procedural physics corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.contact_observability import (  # noqa: E402
    audit_contact_observability,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("physics_root", type=Path)
    parser.add_argument("--physics-steps-per-waypoint", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_contact_observability(
        args.physics_root,
        physics_steps_per_waypoint=args.physics_steps_per_waypoint)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
