#!/usr/bin/env python3
"""Train and score the shared task-ID-free geometry-history GRU baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.geometry_history_baseline import (  # noqa: E402
    train_and_export_geometry_history,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument(
        "--partition", action="append", choices=("validation", "test"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--margin-std-floor", type=float, default=0.05)
    args = parser.parse_args()
    output = args.output_directory.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "geometry_history_gru.pt"
    samples, report = train_and_export_geometry_history(
        args.corpus_root,
        model_path,
        partitions=tuple(args.partition or ("validation", "test")),
        seed=args.seed,
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        margin_std_floor=args.margin_std_floor,
    )
    samples_path = output / "belief_samples.jsonl"
    samples_path.write_text(
        "".join(json.dumps(sample, sort_keys=True) + "\n"
                for sample in samples),
        encoding="utf-8")
    report_path = output / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "model": str(model_path),
        "samples": str(samples_path),
        "report": str(report_path),
        "metrics": report["metrics"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
