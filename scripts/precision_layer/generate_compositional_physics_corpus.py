#!/usr/bin/env python3
"""Generate variable-entity MuJoCo evidence for structural-v3 programs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.compositional_mujoco import (  # noqa: E402
    write_compositional_physics_corpus,
)
from precision_layer.compositional_program_generator import (  # noqa: E402
    CompositionalGeneratorConfig,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-count", type=int, default=48)
    parser.add_argument("--validation-count", type=int, default=12)
    parser.add_argument("--test-count", type=int, default=24)
    parser.add_argument("--max-boundary-entities", type=int, default=3)
    parser.add_argument("--max-movable-entities", type=int, default=3)
    parser.add_argument("--physics-steps-per-waypoint", type=int, default=5)
    args = parser.parse_args()
    manifest = write_compositional_physics_corpus(
        args.output_dir,
        CompositionalGeneratorConfig(
            seed=args.seed,
            train_count=args.train_count,
            validation_count=args.validation_count,
            test_count=args.test_count,
            max_boundary_entities=args.max_boundary_entities,
            max_movable_entities=args.max_movable_entities),
        physics_steps_per_waypoint=args.physics_steps_per_waypoint)
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
