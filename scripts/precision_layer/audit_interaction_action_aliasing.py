#!/usr/bin/env python3
"""Export the privileged interaction action-aliasing microbenchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from precision_layer.interaction_alias_benchmark import (
    build_interaction_alias_report,
    dumps_report,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--radius-m", type=float, default=0.02)
    args = parser.parse_args()

    report = build_interaction_alias_report(radius_m=args.radius_m)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(dumps_report(report), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
