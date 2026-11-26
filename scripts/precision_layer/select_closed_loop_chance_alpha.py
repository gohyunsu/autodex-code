#!/usr/bin/env python3
"""Select posterior chance alpha from validation-only closed-loop reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from precision_layer.closed_loop_controller_benchmark import (
    select_validation_chance_alpha,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in args.reports]
    selection = select_validation_chance_alpha(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
