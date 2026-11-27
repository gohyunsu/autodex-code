#!/usr/bin/env python3
"""Build a frozen provider-independent VLA constraint-compiler request."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.compiler_prompt import (  # noqa: E402
    build_constraint_compiler_request,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="JSON object with instruction, scene_entities and optional scene_geometry",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    source = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("compiler request input must be a JSON object")
    request = build_constraint_compiler_request(
        source.get("instruction"),
        source.get("scene_entities"),
        source.get("scene_geometry"),
    )
    rendered = json.dumps(request, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
