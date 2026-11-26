#!/usr/bin/env python3
"""Run and score the task-ID-free variable-entity point-state baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from precision_layer.compositional_point_state_baseline import (  # noqa: E402
    export_compositional_point_state_beliefs,
    score_compositional_point_state,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--partitions", nargs="+", default=["validation", "test"],
        choices=("train", "validation", "test"))
    parser.add_argument("--translation-process-std-m", type=float, default=0.0005)
    parser.add_argument("--rotation-process-std-rad", type=float, default=0.005)
    parser.add_argument("--normalized-std-floor", type=float, default=0.05)
    arguments = parser.parse_args()
    if arguments.output_dir.exists() and any(arguments.output_dir.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {arguments.output_dir}")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    samples = export_compositional_point_state_beliefs(
        arguments.corpus_root,
        partitions=arguments.partitions,
        translation_process_std_m=arguments.translation_process_std_m,
        rotation_process_std_rad=arguments.rotation_process_std_rad,
        normalized_std_floor=arguments.normalized_std_floor)
    beliefs_path = arguments.output_dir / "belief_samples.jsonl"
    beliefs_path.write_text(
        "".join(json.dumps(sample, sort_keys=True) + "\n" for sample in samples),
        encoding="utf-8")
    summary = {
        "schema": "precision_compositional_point_state_report_v1",
        "method": "task_id_free_se3_point_state_linearized_constraint_covariance",
        "corpus_root": str(arguments.corpus_root.expanduser().resolve()),
        "partitions": arguments.partitions,
        "configuration": {
            "translation_process_std_m": arguments.translation_process_std_m,
            "rotation_process_std_rad": arguments.rotation_process_std_rad,
            "normalized_std_floor": arguments.normalized_std_floor,
        },
        "metrics": score_compositional_point_state(samples),
        "claim": (
            "required analytical baseline only; no active-constraint belief "
            "or zero-shot superiority is claimed"),
    }
    summary_path = arguments.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()
