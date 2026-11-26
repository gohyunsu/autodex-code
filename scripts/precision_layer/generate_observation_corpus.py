#!/usr/bin/env python3
"""Generate split-safe multi-view pose/proprioception observation sequences."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.observation_generator import (  # noqa: E402
    ObservationGeneratorConfig,
    generate_observation_corpus,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("physics_corpus", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--view-count", type=int, default=4)
    parser.add_argument("--translation-noise-mm", type=float, default=1.5)
    parser.add_argument("--rotation-noise-deg", type=float, default=0.86)
    parser.add_argument("--view-dropout-probability", type=float, default=0.1)
    parser.add_argument("--include-environment-entities", action="store_true")
    parser.add_argument(
        "--environment-entity-dropout-probability", type=float, default=0.0)
    parser.add_argument(
        "--environment-entity-blackout-count", type=int, default=0,
        help=("Number of independently seeded contiguous environment-entity "
              "blackouts per sequence. The schedule never reads labels."))
    parser.add_argument(
        "--environment-entity-blackout-length-samples", type=int, default=0)
    parser.add_argument("--sample-period-s", type=float, default=0.02)
    args = parser.parse_args()
    import math
    manifest = generate_observation_corpus(
        args.physics_corpus,
        args.output_dir,
        config=ObservationGeneratorConfig(
            seed=args.seed,
            view_count=args.view_count,
            translation_noise_std_m=args.translation_noise_mm / 1000.0,
            rotation_noise_std_rad=math.radians(args.rotation_noise_deg),
            view_dropout_probability=args.view_dropout_probability,
            include_environment_entities=args.include_environment_entities,
            environment_entity_dropout_probability=(
                args.environment_entity_dropout_probability),
            environment_entity_blackout_count=(
                args.environment_entity_blackout_count),
            environment_entity_blackout_length_samples=(
                args.environment_entity_blackout_length_samples),
            sample_period_s=args.sample_period_s,
        ),
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
