#!/usr/bin/env python3
"""Train and score the variable-graph explicit constraint belief."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from precision_layer.compositional_explicit_belief import (  # noqa: E402
    train_and_export_compositional_explicit_belief,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--partitions", nargs="+", default=["validation", "test"],
        choices=("validation", "test"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--contact-hidden-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--no-graph-relations", action="store_true")
    arguments = parser.parse_args()
    if arguments.output_dir.exists() and any(arguments.output_dir.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {arguments.output_dir}")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    samples, report = train_and_export_compositional_explicit_belief(
        arguments.corpus_root, arguments.output_dir / "model.pt",
        partitions=arguments.partitions, seed=arguments.seed,
        hidden_size=arguments.hidden_size,
        contact_hidden_size=arguments.contact_hidden_size,
        epochs=arguments.epochs, learning_rate=arguments.learning_rate,
        use_graph_relations=not arguments.no_graph_relations)
    (arguments.output_dir / "belief_samples.jsonl").write_text(
        "".join(json.dumps(sample, sort_keys=True) + "\n"
                for sample in samples), encoding="utf-8")
    report_path = arguments.output_dir / "summary.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(report_path)


if __name__ == "__main__":
    main()
