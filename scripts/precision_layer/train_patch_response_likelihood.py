#!/usr/bin/env python3
"""Train the geometry-prior-free shared patch response likelihood."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from precision_layer.patch_response_likelihood import (  # noqa: E402
    train_patch_response_likelihood,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--calibration-steps", type=int, default=500)
    arguments = parser.parse_args()
    print(train_patch_response_likelihood(
        arguments.corpus_root,
        arguments.output_dir,
        seed=arguments.seed,
        hidden_size=arguments.hidden_size,
        epochs=arguments.epochs,
        learning_rate=arguments.learning_rate,
        calibration_steps=arguments.calibration_steps,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
