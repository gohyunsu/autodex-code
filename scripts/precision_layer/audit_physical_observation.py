#!/usr/bin/env python3
"""Audit a physical observation export without adding runtime gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from precision_layer.physical_admission import audit_physical_observation


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("program", type=Path)
    parser.add_argument("--entity-id", default="payload")
    parser.add_argument("--export-manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    audit = audit_physical_observation(
        _json(args.observation),
        _json(args.program),
        entity_id=args.entity_id,
        export_manifest=(
            None if args.export_manifest is None
            else _json(args.export_manifest)),
    )
    payload = json.dumps(audit, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(args.output)


if __name__ == "__main__":
    main()
