import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from precision_insertion.research_episode import adapt_visual_attempt


SCHEMA = json.loads((Path(__file__).resolve().parents[1] /
                     "config/research_episode.schema.json").read_text())


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _attempt(tmp_path: Path, *, success=True) -> Path:
    directory = tmp_path / "attempt_1"
    session = tmp_path / "_pipeline_runs/run_1/session_run.json"
    attempt = {
        "schema": "precision_insertion_attempt_v1",
        "attempt_id": "attempt_1",
        "mode": "cylinder",
        "gap_mm": 5.0,
        "key_object": "key",
        "socket_object": "socket",
        "session_calibration_sha256": "a" * 64,
        "candidate_id": "table/0/42",
        "tabletop_pose_stem": "000",
        "xy_offset_socket_m": [0.0, 0.0],
        "wrist_correction_socket_m": [0.0, 0.0],
        "grasp_success": True,
        "preinsert_reached": True,
        "insertion_success": success,
        "release_success": None,
        "retreat_success": None,
        "reset_success": None,
        "reorient_success": None,
        "failure_code": None,
        "events": [
            {"stage": "grasp_success", "value": True,
             "timestamp_s": 101.0, "evidence_refs": {}},
            {"stage": "preinsert_reached", "value": True,
             "timestamp_s": 102.0, "evidence_refs": {}},
            {"stage": "insertion_success", "value": success,
             "timestamp_s": 104.0,
             "evidence_refs": {"vlm_observation": "/evidence/report.json"},
             "detail": {
                 "label_mode": "manual",
                 "manual_annotation": {"value": success},
                 "outcome": {
                     "scope": "human_task_label_not_verified_20mm_depth",
                     "vlm_label": {"value": success},
                 },
             }},
        ],
    }
    _write(directory / "state_003.json", attempt)
    _write(directory / "result.json", {
        "schema": "precision_insertion_episode_result_v1",
        "episode_id": "attempt_1",
        "success": success,
        "started_at_s": 100.0,
        "last_event_at_s": 104.0,
        "latest_state": "state_003.json",
        "session_run": str(session),
    })
    for name, start, end in (
        ("pickup_execution.json", 100.1, 100.5),
        ("lift_execution.json", 100.6, 101.0),
        ("transfer_execution.json", 101.1, 101.8),
        ("guarded_insertion_execution.json", 102.1, 103.0),
        ("socket_release_execution.json", 103.1, 103.8),
    ):
        _write(directory / name, {
            "started_at_s": start, "completed_at_s": end,
        })
    return directory


def _adapt(directory: Path) -> dict:
    return adapt_visual_attempt(
        directory,
        method_family="geometry_conditioned_inference",
        method_name="legacy_endpoint_visual",
        method_version="2026-10-30",
        split="development",
        target_pose_id="fixed_socket_pose_0",
        visibility="partial",
        attachment="tabletop_pick",
        robot="Franka FR3",
        end_effector="Inspire Hand",
    )


def test_adapter_preserves_human_and_vlm_labels(tmp_path):
    record = _adapt(_attempt(tmp_path))

    Draft202012Validator(SCHEMA, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(record)
    assert record["run_id"] == "run_1"
    assert record["outcome"] == {
        "task_success": True,
        "primary_category": "task_success",
        "success_followed_by_instability": None,
        "label_source": "combined",
        "human_label": True,
        "vlm_label": True,
        "notes": "human_task_label_not_verified_20mm_depth",
    }
    assert record["task"]["success_definition"].endswith(
        "20 mm physical depth is not independently claimed")


def test_adapter_does_not_turn_negative_visual_label_into_jam_claim(tmp_path):
    record = _adapt(_attempt(tmp_path, success=False))

    Draft202012Validator(SCHEMA).validate(record)
    assert record["outcome"]["task_success"] is False
    assert record["outcome"]["primary_category"] == (
        "partial_insertion_or_placement")
    assert record["metrics"]["time_to_success_s"] is None


def test_adapter_rejects_unlabeled_attempt(tmp_path):
    directory = _attempt(tmp_path)
    state_path = directory / "state_003.json"
    state = json.loads(state_path.read_text())
    state["insertion_success"] = None
    state["events"] = state["events"][:-1]
    _write(state_path, state)

    with pytest.raises(ValueError, match="observed insertion label"):
        _adapt(directory)
