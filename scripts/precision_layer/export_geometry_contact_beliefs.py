#!/usr/bin/env python3
"""Export Gaussian-margin plus geometry-conditioned contact beliefs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.contact_association_baseline import (  # noqa: E402
    export_geometry_contact_beliefs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--partition", action="append", choices=("train", "validation", "test"))
    parser.add_argument("--process-noise-mm", type=float, default=0.5)
    parser.add_argument("--normalized-std-floor", type=float, default=0.05)
    args = parser.parse_args()
    samples = export_geometry_contact_beliefs(
        args.corpus_root,
        partitions=tuple(args.partition or ("validation", "test")),
        process_noise_std_m=args.process_noise_mm / 1000.0,
        normalized_std_floor=args.normalized_std_floor)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(sample, sort_keys=True) + "\n"
                for sample in samples),
        encoding="utf-8")
    print(f"wrote {len(samples)} samples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
