#!/usr/bin/env python3
"""Train and export the shared geometry-conditioned contact factor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.learned_contact_factor_belief import (  # noqa: E402
    train_and_export_learned_factor,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument(
        "--partition", action="append", choices=("validation", "test"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument(
        "--continuous-entity-motion", action="store_true",
        help=("Drive the explicit constrained-entity displacement posterior "
              "with the learned contact likelihood."))
    parser.add_argument(
        "--entity-motion-transition-model",
        choices=("action_vector", "contact_normal", "response_linear",
                 "interaction_mixture", "temporal_interaction_mixture"),
        default="contact_normal")
    parser.add_argument("--temporal-mode-hidden-size", type=int, default=32)
    parser.add_argument("--temporal-mode-epochs", type=int, default=120)
    parser.add_argument(
        "--temporal-mode-learning-rate", type=float, default=1e-3)
    parser.add_argument("--process-noise-mm", type=float, default=0.5)
    parser.add_argument("--normalized-std-floor", type=float, default=0.05)
    args = parser.parse_args()
    output = args.output_directory.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    samples, report = train_and_export_learned_factor(
        args.corpus_root,
        output / "learned_contact_factor.pt",
        partitions=tuple(args.partition or ("validation", "test")),
        seed=args.seed,
        hidden_size=args.hidden_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        class_weight_power=args.class_weight_power,
        continuous_entity_motion=args.continuous_entity_motion,
        entity_motion_transition_model=args.entity_motion_transition_model,
        temporal_mode_hidden_size=args.temporal_mode_hidden_size,
        temporal_mode_epochs=args.temporal_mode_epochs,
        temporal_mode_learning_rate=args.temporal_mode_learning_rate,
        process_noise_std_m=args.process_noise_mm / 1000.0,
        normalized_std_floor=args.normalized_std_floor)
    samples_path = output / "belief_samples.jsonl"
    samples_path.write_text(
        "".join(json.dumps(sample, sort_keys=True) + "\n"
                for sample in samples), encoding="utf-8")
    report_path = output / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "model": str(output / "learned_contact_factor.pt"),
        "samples": str(samples_path),
        "report": str(report_path),
        "metrics": report["metrics"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
