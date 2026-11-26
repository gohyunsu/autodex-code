#!/usr/bin/env python3
"""Fit and export the explicit structured active-constraint belief."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.structured_graph_belief import (  # noqa: E402
    train_and_export_structured_belief,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument(
        "--partition", action="append", choices=("validation", "test"))
    parser.add_argument("--dirichlet-alpha", type=float, default=1.0)
    parser.add_argument(
        "--transition-tying",
        choices=("identity_specific", "shared_contact"),
        default="identity_specific")
    parser.add_argument(
        "--emission-power", action="append", type=float,
        dest="emission_powers")
    parser.add_argument("--process-noise-mm", type=float, default=0.5)
    parser.add_argument("--normalized-std-floor", type=float, default=0.05)
    parser.add_argument(
        "--couple-contact-semantics", action="store_true",
        help=("Use contact posterior probabilities for required/forbidden "
              "contact satisfaction and graph transitions."))
    parser.add_argument(
        "--calibrate-disturbance-on-validation", action="store_true",
        help=("Fit one shared disturbance logit calibrator on validation, "
              "freeze it, and evaluate only on test."))
    parser.add_argument(
        "--observability-conditioned-calibration", action="store_true",
        help=("Add one validation-only logit bias gated by occlusion and "
              "posterior bound-entity contact. Requires continuous entity "
              "motion and disturbance calibration."))
    parser.add_argument(
        "--continuous-entity-motion", action="store_true",
        help=("Track continuous relative pose for entities bound by "
              "disturbance predicates and propagate it through contact."))
    parser.add_argument(
        "--entity-motion-mode",
        choices=("full", "vision_only", "contact_only"), default="full",
        help="Ablate pose measurements or contact transitions.")
    parser.add_argument(
        "--entity-motion-transition-model",
        choices=("action_vector", "contact_normal", "response_linear",
                 "interaction_mixture"),
        default="action_vector",
        help=("Map contact action directly, project it into the local "
              "interaction normal, or fit a shared action/response linear "
              "transition, or infer a latent contact-transfer mixture before "
              "predicting entity motion."))
    args = parser.parse_args()
    output = args.output_directory.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    samples, report = train_and_export_structured_belief(
        args.corpus_root,
        output / "structured_contact_filter.json",
        partitions=tuple(args.partition or ("validation", "test")),
        dirichlet_alpha=args.dirichlet_alpha,
        transition_tying=args.transition_tying,
        emission_powers=tuple(
            args.emission_powers or (0.5, 1.0, 2.0, 4.0)),
        process_noise_std_m=args.process_noise_mm / 1000.0,
        normalized_std_floor=args.normalized_std_floor,
        couple_contact_semantics=args.couple_contact_semantics,
        calibrate_disturbance_on_validation=(
            args.calibrate_disturbance_on_validation),
        observability_conditioned_calibration=(
            args.observability_conditioned_calibration),
        continuous_entity_motion=args.continuous_entity_motion,
        entity_motion_mode=args.entity_motion_mode,
        entity_motion_transition_model=(
            args.entity_motion_transition_model))
    samples_path = output / "belief_samples.jsonl"
    samples_path.write_text(
        "".join(json.dumps(sample, sort_keys=True) + "\n"
                for sample in samples), encoding="utf-8")
    report_path = output / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "artifact": str(output / "structured_contact_filter.json"),
        "samples": str(samples_path),
        "report": str(report_path),
        "selected_emission_power": report["selected_emission_power"],
        "metrics": report["metrics"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
