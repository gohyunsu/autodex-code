#!/usr/bin/env python3
"""Run matched point-state and causal-history interaction-factor baselines."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from precision_layer.compositional_interaction_factor_baselines import (  # noqa: E402
    run_interaction_factor_baselines,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("interaction_mode_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--partition", action="append", choices=("validation", "test"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--response-class-weight-exponent", type=float, default=0.5,
        help=("Exponent for inverse response-class frequency; 0.5 preserves "
              "the original square-root weighting and 1.0 is fully balanced."))
    arguments = parser.parse_args()
    result = run_interaction_factor_baselines(
        arguments.corpus_root,
        arguments.interaction_mode_root,
        arguments.output_dir,
        partitions=tuple(arguments.partition or ("validation", "test")),
        seed=arguments.seed,
        hidden_size=arguments.hidden_size,
        epochs=arguments.epochs,
        learning_rate=arguments.learning_rate,
        response_class_weight_exponent=(
            arguments.response_class_weight_exponent))
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
