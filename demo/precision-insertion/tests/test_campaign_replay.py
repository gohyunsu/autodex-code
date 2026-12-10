import json
from pathlib import Path

from precision_insertion.campaign_replay import (
    FIXED_CANDIDATE,
    build_position_catalog,
    build_replay_manifest,
    prepare_replay_campaign,
)


def _campaign(path: Path, positions: list[tuple[str, list[float], int]]) -> Path:
    slots = []
    for position_id, xy, completed in positions:
        for repeat in range(1, 4):
            slots.append({
                "slot_index": len(slots), "position_id": position_id,
                "target_center_xy_robot_m": xy, "pose_name": "upright",
                "repeat": repeat, "candidate_id": FIXED_CANDIDATE,
                "status": "completed" if repeat <= completed else "pending",
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"slots": slots}), encoding="utf-8")
    return path


def test_catalog_excludes_unexecuted_and_marks_partial(tmp_path):
    fixed = _campaign(tmp_path / "fixed.json", [
        ("r0c0", [.31, -.25], 3),
        ("r0c1", [.41, -.25], 2),
    ])
    _campaign(tmp_path / "random" / "positions" / "p0000" /
              "campaign.json", [("random_0000", [.39, -.23], 0)])
    catalog = build_position_catalog(
        fixed_campaigns=[fixed], random_roots=[tmp_path / "random"])
    assert catalog["positions_observed"] == 2
    assert catalog["positions_replayable"] == 1
    assert [row["replay_eligible"] for row in catalog["positions"]] == [
        True, False]


def test_gap3_manifest_replays_same_xy_with_fixed_candidate(tmp_path):
    fixed = _campaign(tmp_path / "fixed.json", [
        ("r0c0", [.31, -.25], 3), ("r0c1", [.41, -.25], 3)])
    catalog = build_position_catalog(
        fixed_campaigns=[fixed], random_roots=[])
    manifest = build_replay_manifest(
        campaign_root=tmp_path / "gap3", position_catalog=catalog,
        gap_mm=3, repeats=3)
    assert manifest["expected_trials"] == 6
    assert manifest["gap_mm"] == 3
    assert [row["target_center_xy_robot_m"] for row in manifest["slots"]
            if row["repeat"] == 1] == [[.31, -.25], [.41, -.25]]
    assert {row["candidate_id"] for row in manifest["slots"]} == {
        FIXED_CANDIDATE}


def test_manifest_preserves_two_by_two_grid_metadata(tmp_path):
    catalog = {
        "schema": "precision_insertion_key_position_catalog_v1",
        "spacing_m": .1,
        "center_xy_robot_m": [.55, -.02],
        "grid_source": "verified_current_key_neighborhood",
        "positions": [
            {"position_id": f"r{row}c{column}",
             "target_center_xy_robot_m": [.5 + .1 * column,
                                           -.07 + .1 * row],
             "grid_row": row, "grid_column": column,
             "replay_eligible": True}
            for row in range(2) for column in range(2)
        ],
    }
    manifest = build_replay_manifest(
        campaign_root=tmp_path / "campaign", position_catalog=catalog,
        gap_mm=1, repeats=3)
    assert manifest["grid"] == {
        "shape": [2, 2], "spacing_m": .1,
        "center_xy_robot_m": [.55, -.02],
        "source": "verified_current_key_neighborhood",
    }
    assert [(row["grid_row"], row["grid_column"])
            for row in manifest["slots"][::3]] == [
                (0, 0), (0, 1), (1, 0), (1, 1)]


def test_prepare_writes_catalog_snapshot(tmp_path):
    fixed = _campaign(tmp_path / "fixed.json", [("r0c0", [.31, -.25], 3)])
    catalog = build_position_catalog(
        fixed_campaigns=[fixed], random_roots=[])
    catalog_path = tmp_path / "positions.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    manifest = prepare_replay_campaign(
        campaign_root=tmp_path / "gap5",
        position_catalog_path=catalog_path, gap_mm=5)
    snapshot = json.loads((tmp_path / "gap5" /
                           "position_catalog_snapshot.json").read_text())
    assert manifest["expected_trials"] == 3
    assert snapshot["snapshot_source_path"] == str(catalog_path.resolve())
