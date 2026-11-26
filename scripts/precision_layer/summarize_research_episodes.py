#!/usr/bin/env python3
"""Summarize common research records without mixing evaluation scopes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

from precision_layer.research_summary import (
    load_records,
    render_markdown,
    summarize_records,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path,
                        help="episode JSON files or export manifests")
    parser.add_argument("--require-matched-scope", action="store_true")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args()
    summary = summarize_records(
        load_records(args.inputs),
        require_matched_scope=args.require_matched_scope,
    )
    rendered_json = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    rendered_markdown = render_markdown(summary)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered_json, encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(rendered_markdown, encoding="utf-8")
    if not args.json_output and not args.markdown_output:
        print(rendered_markdown, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
