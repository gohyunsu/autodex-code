#!/usr/bin/env python3
"""Train the task-ID-free recurrent predicate-graph belief diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.predicate_graph_history_belief import (  # noqa: E402
    train_and_export_predicate_graph,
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
    parser.add_argument("--disable-graph-relations", action="store_true")
    args = parser.parse_args()
    output = args.output_directory.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    samples, report = train_and_export_predicate_graph(
        args.corpus_root, output / "predicate_graph_belief.pt",
        partitions=tuple(args.partition or ("validation", "test")),
        seed=args.seed, hidden_size=args.hidden_size, epochs=args.epochs,
        learning_rate=args.learning_rate,
        margin_std_floor=args.margin_std_floor,
        use_graph_relations=not args.disable_graph_relations)
    (output / "belief_samples.jsonl").write_text(
        "".join(json.dumps(sample, sort_keys=True) + "\n"
                for sample in samples), encoding="utf-8")
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "model": str(output / "predicate_graph_belief.pt"),
        "samples": str(output / "belief_samples.jsonl"),
        "report": str(output / "report.json"),
        "metrics": report["metrics"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
