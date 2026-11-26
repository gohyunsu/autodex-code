#!/usr/bin/env python3
"""Audit whether a corpus identifies joint constraint/contact beliefs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from precision_layer.joint_belief_support import audit_joint_belief_support


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_joint_belief_support(args.corpus_root)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print(args.output)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
