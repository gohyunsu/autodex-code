#!/usr/bin/env python3
"""Select explicit interaction-belief transitions on validation only."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from precision_layer.compositional_structured_interaction_belief import (  # noqa: E402
    select_structured_interaction_belief_config,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("interaction_mode_root", type=Path)
    parser.add_argument("point_model", type=Path)
    parser.add_argument("output_dir", type=Path)
    arguments = parser.parse_args()
    result = select_structured_interaction_belief_config(
        arguments.corpus_root,
        arguments.interaction_mode_root,
        arguments.point_model,
        arguments.output_dir)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
