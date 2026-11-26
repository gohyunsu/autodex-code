#!/usr/bin/env python3
"""Run the matched one-step posterior-controller diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from precision_layer.controller_diagnostic import run_controller_diagnostic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--partition", action="append", choices=("validation", "test"))
    parser.add_argument("--particle-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chance-alpha", type=float, default=0.1)
    parser.add_argument("--process-noise-std-m", type=float, default=0.0005)
    parser.add_argument(
        "--summary-only", action="store_true",
        help="write the aggregate report without the per-decision JSONL")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, report = run_controller_diagnostic(
        args.corpus_root,
        partitions=args.partition or ("validation", "test"),
        particle_count=args.particle_count,
        seed=args.seed,
        chance_alpha=args.chance_alpha,
        process_noise_std_m=args.process_noise_std_m,
    )
    if not args.summary_only:
        records_path = args.output_dir / "decisions.jsonl"
        records_path.write_text("".join(
            json.dumps(record, sort_keys=True) + "\n" for record in records),
            encoding="utf-8")
    report_path = args.output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(report_path)


if __name__ == "__main__":
    main()
