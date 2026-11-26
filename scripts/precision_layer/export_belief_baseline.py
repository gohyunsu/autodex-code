#!/usr/bin/env python3
"""Export and score frozen belief baselines on a procedural corpus."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.belief_baselines import export_baseline_samples  # noqa: E402
from precision_layer.belief_metrics import score_samples  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--baseline", required=True,
                        choices=("primitive_prior", "privileged_oracle"))
    parser.add_argument("--partition", action="append",
                        choices=("train", "validation", "test"))
    parser.add_argument("--margin-std-floor", type=float, default=0.05)
    parser.add_argument("--ece-bins", type=int, default=10)
    args = parser.parse_args()
    partitions = args.partition or ["validation", "test"]
    samples, priors = export_baseline_samples(
        args.corpus_root,
        baseline=args.baseline,
        partitions=partitions,
        margin_std_floor=args.margin_std_floor,
    )
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    samples_path = output / "samples.jsonl"
    samples_path.write_text(
        "".join(json.dumps(sample, sort_keys=True) + "\n" for sample in samples),
        encoding="utf-8")
    metrics = score_samples(samples, ece_bins=args.ece_bins)
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    corpus_manifest = args.corpus_root.expanduser().resolve() / "physics_manifest.json"
    manifest = {
        "schema": "precision_belief_baseline_export_v1",
        "baseline": args.baseline,
        "privileged_prediction": args.baseline == "privileged_oracle",
        "fit_partition": "train",
        "evaluation_partitions": partitions,
        "corpus_manifest": str(corpus_manifest),
        "corpus_manifest_sha256": _sha256(corpus_manifest),
        "sample_count": len(samples),
        "margin_std_floor": args.margin_std_floor,
        "primitive_priors": {
            f"{kind}:{evaluator}": asdict(prior)
            for (kind, evaluator), prior in sorted(priors.items())
        },
        "samples": str(samples_path),
        "metrics": str(output / "metrics.json"),
        "claim_scope": (
            "privileged estimator ceiling; not deployable"
            if args.baseline == "privileged_oracle" else
            "training-partition predicate/evaluator prior; no observations"),
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
