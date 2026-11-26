#!/usr/bin/env python3
"""Run the R3-gamma short-horizon contact-dynamics diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from precision_layer.short_horizon_controller_benchmark import (
    run_short_horizon_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--partition", action="append", choices=("validation", "test"))
    parser.add_argument("--particle-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chance-alpha", type=float, default=0.1)
    parser.add_argument("--decision-horizon-steps", type=int, default=3)
    parser.add_argument("--decision-particle-count", type=int, default=8)
    parser.add_argument("--physics-steps-per-action", type=int, default=5)
    parser.add_argument("--maximum-cases", type=int, default=None)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes, report = run_short_horizon_benchmark(
        args.corpus_root,
        partitions=args.partition or ("validation", "test"),
        particle_count=args.particle_count,
        seed=args.seed,
        chance_alpha=args.chance_alpha,
        decision_horizon_steps=args.decision_horizon_steps,
        decision_particle_count=args.decision_particle_count,
        physics_steps_per_action=args.physics_steps_per_action,
        maximum_cases=args.maximum_cases,
    )
    if not args.summary_only:
        (args.output_dir / "episodes.jsonl").write_text("".join(
            json.dumps(episode, sort_keys=True) + "\n"
            for episode in episodes), encoding="utf-8")
    report_path = args.output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(report_path)


if __name__ == "__main__":
    main()
