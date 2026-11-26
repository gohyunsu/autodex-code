#!/usr/bin/env python3
"""Score task-name-free active-constraint belief predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.belief_metrics import load_jsonl, score_samples  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--violation-alert-threshold", type=float, default=0.5,
                        help="reported analysis threshold; never a runtime gate")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    metrics = score_samples(
        load_jsonl(args.samples),
        ece_bins=args.ece_bins,
        violation_alert_threshold=args.violation_alert_threshold,
    )
    rendered = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
