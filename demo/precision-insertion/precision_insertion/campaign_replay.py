"""Build gap-replay campaigns from physically completed 1 mm positions.

This module is orchestration only. It never commands a camera or robot and
does not infer task success. A position is replayable only after every slot
at that metric XY has been credited as a completed physical trial by the
ordinary campaign runner.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time


POSITION_SCHEMA = "precision_insertion_key_position_catalog_v1"
CAMPAIGN_SCHEMA = "precision_insertion_zerodex_campaign_v2"
FIXED_CANDIDATE = "table/0/000"
SUPPORTED_REPLAY_GAPS_MM = (1, 3, 5)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)


def _manifest_path(value: Path) -> Path:
    value = value.expanduser().resolve()
    return value / "campaign.json" if value.is_dir() else value


def _source_manifests(fixed_campaigns: list[Path],
                      random_roots: list[Path]) -> list[Path]:
    paths = [_manifest_path(value) for value in fixed_campaigns]
    for root in random_roots:
        paths.extend(sorted(
            root.expanduser().resolve().glob("positions/*/campaign.json")))
    unique = []
    seen = set()
    for path in paths:
        path = path.resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        unique.append(path)
    return unique


def build_position_catalog(*, fixed_campaigns: list[Path],
                           random_roots: list[Path],
                           source_gap_mm: int = 1) -> dict:
    """Return completed upright XY positions in first-executed order."""
    if source_gap_mm != 1:
        raise ValueError("the replay source gap is currently fixed to 1 mm")
    positions = []
    by_xy: dict[tuple[float, float], dict] = {}
    sources = []
    for manifest_path in _source_manifests(fixed_campaigns, random_roots):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sources.append({
            "campaign_manifest": str(manifest_path),
            "sha256": _sha256(manifest_path),
        })
        groups: dict[tuple[str, tuple[float, float]], list[dict]] = {}
        for slot in manifest.get("slots", ()):
            if slot.get("pose_name") != "upright":
                continue
            xy = slot.get("target_center_xy_robot_m")
            if not isinstance(xy, list) or len(xy) != 2:
                continue
            key = (str(slot.get("position_id")),
                   (float(xy[0]), float(xy[1])))
            groups.setdefault(key, []).append(slot)
        for (source_position_id, xy), slots in groups.items():
            completed = [row for row in slots
                         if row.get("status") == "completed"]
            if not completed:
                continue
            entry = by_xy.get(xy)
            source_entry = {
                "campaign_manifest": str(manifest_path),
                "source_position_id": source_position_id,
                "completed_trials": len(completed),
                "required_trials": len(slots),
                "source_slot_indices": [row.get("slot_index")
                                        for row in completed],
            }
            if entry is None:
                entry = {
                    "position_id": f"executed_{len(positions):04d}",
                    "target_center_xy_robot_m": list(xy),
                    "pose_name": "upright",
                    "candidate_id": FIXED_CANDIDATE,
                    "completed_trials": len(completed),
                    "required_trials": len(slots),
                    "replay_eligible": len(completed) == len(slots),
                    "sources": [source_entry],
                }
                by_xy[xy] = entry
                positions.append(entry)
            else:
                entry["completed_trials"] += len(completed)
                entry["required_trials"] += len(slots)
                entry["replay_eligible"] = bool(
                    entry["replay_eligible"] and
                    len(completed) == len(slots))
                entry["sources"].append(source_entry)
    return {
        "schema": POSITION_SCHEMA,
        "created_at_s": time.time(),
        "source_gap_mm": source_gap_mm,
        "coordinate_frame": "franka_base",
        "selection_policy": (
            "upright_positions_with_all_recorded_source_trials_completed"),
        "fixed_candidate": FIXED_CANDIDATE,
        "positions_observed": len(positions),
        "positions_replayable": sum(
            row["replay_eligible"] for row in positions),
        "sources": sources,
        "positions": positions,
    }


def write_position_catalog(path: Path, *, fixed_campaigns: list[Path],
                           random_roots: list[Path],
                           source_gap_mm: int = 1) -> dict:
    payload = build_position_catalog(
        fixed_campaigns=fixed_campaigns, random_roots=random_roots,
        source_gap_mm=source_gap_mm)
    _atomic_json(path.expanduser().resolve(), payload)
    return payload


def build_replay_manifest(*, campaign_root: Path, position_catalog: dict,
                          gap_mm: int, repeats: int = 3,
                          campaign_tag: str | None = None) -> dict:
    if gap_mm not in SUPPORTED_REPLAY_GAPS_MM:
        raise ValueError(f"replay gap must be one of {SUPPORTED_REPLAY_GAPS_MM}")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if position_catalog.get("schema") != POSITION_SCHEMA:
        raise ValueError("invalid position catalog schema")
    positions = [row for row in position_catalog.get("positions", ())
                 if row.get("replay_eligible") is True]
    if not positions:
        raise ValueError("position catalog has no replayable positions")
    tag = campaign_tag or f"gap{gap_mm}_upright_replay"
    if not tag.replace("_", "").replace("-", "").isalnum():
        raise ValueError("campaign tag must be path-safe")
    slots = []
    for position_index, position in enumerate(positions):
        grid_row = int(position.get("grid_row", 0))
        grid_column = int(position.get("grid_column", position_index))
        for repeat in range(1, repeats + 1):
            slots.append({
                "slot_index": len(slots),
                "position_id": position["position_id"],
                "grid_row": grid_row,
                "grid_column": grid_column,
                "target_center_xy_robot_m": list(
                    position["target_center_xy_robot_m"]),
                "pose_name": "upright",
                "repeat": repeat,
                "candidate_id": FIXED_CANDIDATE,
                "campaign_tag": tag,
                "status": "pending",
                "launch_attempts": [],
            })
    now = time.time()
    rows = [int(row.get("grid_row", 0)) for row in positions]
    columns = [int(row.get("grid_column", index))
               for index, row in enumerate(positions)]
    return {
        "schema": CAMPAIGN_SCHEMA,
        "campaign_tag": tag,
        "expected_trials": len(slots),
        "campaign_root": str(campaign_root.expanduser().resolve()),
        "created_at_s": now,
        "updated_at_s": now,
        "order": "recorded_1mm_position_then_repeat",
        "source_gap_mm": 1,
        "gap_mm": gap_mm,
        "grid": {
            "shape": [max(rows) + 1, max(columns) + 1],
            "spacing_m": position_catalog.get("spacing_m"),
            "center_xy_robot_m": position_catalog.get(
                "center_xy_robot_m"),
            "source": position_catalog.get(
                "grid_source", "recorded_1mm_completed_positions"),
        },
        "poses": ["upright"],
        "repeats_per_pose": repeats,
        "label_policy": "no_vlm_or_manual_labels_during_execution",
        "force_policy": (
            "force_limit_exceeded_recorded_separately_release_and_continue"),
        "socket_policy": "fresh_session_measurement_every_slot",
        "candidate_policy": {
            "upright": FIXED_CANDIDATE,
            "fixed_within_pose": True,
        },
        "position_replay_policy": (
            "same_franka_base_xy_as_completed_1mm_campaign"),
        "slots": slots,
    }


def prepare_replay_campaign(*, campaign_root: Path,
                            position_catalog_path: Path, gap_mm: int,
                            repeats: int = 3,
                            campaign_tag: str | None = None) -> dict:
    root = campaign_root.expanduser().resolve()
    manifest_path = root / "campaign.json"
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"campaign root is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    catalog_path = position_catalog_path.expanduser().resolve()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    manifest = build_replay_manifest(
        campaign_root=root, position_catalog=catalog, gap_mm=gap_mm,
        repeats=repeats, campaign_tag=campaign_tag)
    _atomic_json(manifest_path, manifest)
    snapshot = dict(catalog)
    snapshot["snapshot_source_path"] = str(catalog_path)
    snapshot["snapshot_source_sha256"] = _sha256(catalog_path)
    _atomic_json(root / "position_catalog_snapshot.json", snapshot)
    return manifest
