#!/usr/bin/env python3
"""Run a frozen explicit interaction belief over point-state emissions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from precision_layer.compositional_structured_interaction_belief import (  # noqa: E402
    StructuredInteractionBeliefConfig,
    run_structured_interaction_belief,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("interaction_mode_root", type=Path)
    parser.add_argument("point_model", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--partition", action="append", choices=("validation", "test"))
    parser.add_argument(
        "--config-json", type=Path,
        help="JSON object whose keys match StructuredInteractionBeliefConfig")
    arguments = parser.parse_args()
    config = StructuredInteractionBeliefConfig()
    if arguments.config_json is not None:
        payload = json.loads(arguments.config_json.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("config JSON must contain an object")
        config = StructuredInteractionBeliefConfig(**payload)
    result = run_structured_interaction_belief(
        arguments.corpus_root,
        arguments.interaction_mode_root,
        arguments.point_model,
        arguments.output_dir,
        config=config,
        partitions=tuple(arguments.partition or ("validation", "test")))
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
