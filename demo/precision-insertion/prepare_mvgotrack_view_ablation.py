#!/usr/bin/env python3
"""Prepare ordered 12-trial campaigns for MV-GoTrack view-count ablation."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

from precision_insertion.campaign_replay import build_replay_manifest


CONDITIONS = (
    ("two_view_25322642_26053248", ("25322642", "26053248")),
    ("one_view_25322642", ("25322642",)),
    ("four_view_capture4", (
        "26053248", "25322639", "25305462", "25322642")),
)
SCHEMA = "precision_insertion_mvgotrack_view_ablation_v2"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)


def prepare(root: Path, catalog_path: Path,
            source_campaign_path: Path) -> dict:
    root = root.expanduser().resolve()
    catalog_path = catalog_path.expanduser().resolve()
    source_campaign_path = source_campaign_path.expanduser().resolve()
    pair_path = root / "experiment_manifest.json"
    if pair_path.is_file():
        return json.loads(pair_path.read_text(encoding="utf-8"))
    unexpected = ([] if not root.exists() else [
        path for path in root.iterdir() if path.name != "service.log"])
    if unexpected:
        raise FileExistsError(
            f"view-ablation root contains prior results: {root}")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    source_campaign = json.loads(
        source_campaign_path.read_text(encoding="utf-8"))
    grasp_contract = source_campaign.get("grasp_contract")
    if not isinstance(grasp_contract, dict):
        raise ValueError("source campaign has no fixed grasp contract")
    if (grasp_contract.get("fixed_candidate") != "table/0/000" or
            grasp_contract.get("upright_adaptation") != "top_down_pad"):
        raise ValueError("source campaign is not the commissioned top-down grasp")
    eligible = [row for row in catalog.get("positions", ())
                if row.get("replay_eligible") is True]
    if len(eligible) != 4:
        raise ValueError("view ablation needs the four commissioned positions")
    campaigns = {}
    for condition, camera_ids in CONDITIONS:
        campaign_root = root / condition
        campaign_root.mkdir(parents=True)
        manifest = build_replay_manifest(
            campaign_root=campaign_root, position_catalog=catalog,
            gap_mm=1, repeats=3,
            campaign_tag=f"mvgotrack_{condition}_gap1")
        manifest.update({
            "alignment_condition": "mvgotrack",
            "grasp_contract": deepcopy(grasp_contract),
            "comparison_experiment_root": str(root),
            "tracking_view_condition": condition,
            "tracker_camera_ids": list(camera_ids),
            "tracking_view_count": len(camera_ids),
            "initial_pose_perception_camera_policy": "all_four_capture4_views",
            "position_replay_policy": (
                "same_four_relocated_gap1_positions_three_repeats_each"),
        })
        _write(campaign_root / "campaign.json", manifest)
        snapshot = deepcopy(catalog)
        snapshot["snapshot_source_path"] = str(catalog_path)
        snapshot["snapshot_source_sha256"] = _sha256(catalog_path)
        _write(campaign_root / "position_catalog_snapshot.json", snapshot)
        campaigns[condition] = {
            "campaign_root": str(campaign_root),
            "camera_ids": list(camera_ids),
            "expected_trials": 12,
        }
    experiment = {
        "schema": SCHEMA,
        "created_at_s": time.time(),
        "gap_mm": 1,
        "ordered_conditions": [name for name, _ in CONDITIONS],
        "initial_pose_perception_camera_policy": "all_four_capture4_views",
        "tracking_camera_policy": "condition_specific_subset",
        "fixed_candidate": "table/0/000",
        "positions": 4,
        "repeats_per_position": 3,
        "trials_per_condition": 12,
        "total_trials": 36,
        "position_catalog": str(catalog_path),
        "position_catalog_sha256": _sha256(catalog_path),
        "source_campaign": str(source_campaign_path),
        "source_campaign_sha256": _sha256(source_campaign_path),
        "campaigns": campaigns,
    }
    _write(pair_path, experiment)
    return experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--position-catalog", type=Path, required=True)
    parser.add_argument("--source-campaign", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(
        prepare(args.root, args.position_catalog, args.source_campaign),
        indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
