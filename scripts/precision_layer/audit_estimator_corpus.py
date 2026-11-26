#!/usr/bin/env python3
"""Audit separation of deployable observations and privileged estimator labels."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.estimator_corpus import audit_estimator_corpus  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    args = parser.parse_args()
    errors = audit_estimator_corpus(args.corpus_root)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("estimator corpus audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
