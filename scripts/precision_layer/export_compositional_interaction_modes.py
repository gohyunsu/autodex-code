#!/usr/bin/env python3
"""Export evaluation-only factored interaction modes for a corpus."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from precision_layer.compositional_interaction_modes import (  # noqa: E402
    InteractionModeThresholds,
    export_interaction_mode_sidecars,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("estimator_corpus_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--relative-motion-epsilon-m", type=float, default=1e-5)
    parser.add_argument(
        "--transfer-motion-epsilon-m", type=float, default=1e-5)
    arguments = parser.parse_args()
    result = export_interaction_mode_sidecars(
        arguments.estimator_corpus_root, arguments.output_dir,
        thresholds=InteractionModeThresholds(
            relative_motion_epsilon_m=arguments.relative_motion_epsilon_m,
            transfer_motion_epsilon_m=arguments.transfer_motion_epsilon_m))
    print(result)


if __name__ == "__main__":
    main()
