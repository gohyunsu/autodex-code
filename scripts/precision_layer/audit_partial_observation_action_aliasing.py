#!/usr/bin/env python3
"""Export the partial-observation action-alias information contract."""

from __future__ import annotations

import argparse
from pathlib import Path

from precision_layer.partial_observation_alias_benchmark import (
    build_partial_observation_alias_report,
    dumps_report,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        dumps_report(build_partial_observation_alias_report()),
        encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
