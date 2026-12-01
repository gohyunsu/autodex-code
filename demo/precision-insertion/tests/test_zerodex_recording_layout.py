"""ZeroDex recording references remain separate from immutable assets."""

import importlib.util
import io
import json
from pathlib import Path

import pytest


def _module():
    source = (Path(__file__).resolve().parents[1] /
              "run_zerodex_recorded.py")
    spec = importlib.util.spec_from_file_location("run_zerodex_recorded", source)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _upload_module():
    source = (Path(__file__).resolve().parents[1] /
              "upload_zerodex_recording.py")
    spec = importlib.util.spec_from_file_location(
        "upload_zerodex_recording", source)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_recording_receipt_uses_run_tree(tmp_path):
    path = _module().recording_receipt_directory(
        tmp_path / "runs/zerodex_capture4/_recording_receipts",
        "20261030_123456_123")
    assert path == (tmp_path / "runs/zerodex_capture4/_recording_receipts" /
                    "20261030_123456_123")


def test_recording_receipt_rejects_path_components(tmp_path):
    with pytest.raises(ValueError, match="path-safe"):
        _module().recording_receipt_directory(tmp_path, "../other")


def test_post_run_uploader_accepts_all_view_manifest():
    recording = {
        "schema": "precision_insertion_multiview_recording_manifest_v1",
        "camera_ids": ["100", "101"],
        "missing_camera_ids": [],
        "views": {
            "100": {"video": "100.avi", "video_sha256": "a" * 64,
                    "frame_count": 12},
            "101": {"video": "101.avi", "video_sha256": "b" * 64,
                    "frame_count": 13},
        },
    }
    assert _upload_module().recording_entries(recording) == [
        {"camera_id": "100", "relative_path": "video/100/100.avi",
         "video_sha256": "a" * 64, "frame_count": 12},
        {"camera_id": "101", "relative_path": "video/101/101.avi",
         "video_sha256": "b" * 64, "frame_count": 13},
    ]


def test_post_run_uploader_rejects_incomplete_all_view_manifest():
    recording = {
        "schema": "precision_insertion_multiview_recording_manifest_v1",
        "camera_ids": ["100", "101"],
        "missing_camera_ids": ["101"],
        "views": {"100": {"video": "100.avi"}},
    }
    with pytest.raises(ValueError, match="incomplete"):
        _upload_module().recording_entries(recording)


def test_campaign_run_id_uses_remote_directory_day():
    module = _upload_module()
    day, run_id = module.recording_day_and_id({
        "run_id": "campaign81_s003_r0c0_lying_x_n1_20261130_160000",
        "remote_directory": (
            "/home/capture4/precision_insertion_capture4_20261027/"
            "recordings/20261130/"
            "campaign81_s003_r0c0_lying_x_n1_20261130_160000"),
    })
    assert day == "20261130"
    assert run_id.startswith("campaign81_s003")


def test_all_view_recording_spans_first_motion_to_final_capture(
        tmp_path, monkeypatch):
    module = _module()
    receipt_root = tmp_path / "receipts"
    trigger_root = tmp_path / "triggers"
    monkeypatch.setenv("PRECISION_RUN_OUTPUT_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("PRECISION_RECORDING_RECEIPT_ROOT", str(receipt_root))
    monkeypatch.setenv("PRECISION_RECORDING_TRIGGER_ROOT", str(trigger_root))
    monkeypatch.setenv("PRECISION_RUN_TAG", "20261030_123456_test")
    monkeypatch.setenv("PRECISION_CODE_COMMIT", "a" * 40)
    monkeypatch.setenv(
        "PRECISION_CAPTURE4_CAMERA_IDS", "100,101,102,103")
    events = []

    class Pipeline:
        def __init__(self, _argv, *, env, **_kwargs):
            self.env = env
            self.polls = 0
            self.stdout = io.StringIO("pipeline started\npipeline finished\n")
            events.append("pipeline_started")

        def poll(self):
            self.polls += 1
            if self.polls == 1:
                marker = Path(self.env["PRECISION_EXECUTION_READY_MARKER"])
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(json.dumps({
                    "schema": "precision_insertion_execution_ready_v1",
                    "attempt_id": "attempt_1",
                    "candidate_id": "table/0/20195",
                    "confirmed_at_unix_ns": 10,
                }), encoding="utf-8")
                events.append("execution_ready")
                return None
            if self.polls == 2:
                marker = Path(self.env[
                    "PRECISION_FINAL_CAPTURE_COMPLETED_MARKER"])
                marker.write_text(json.dumps({
                    "schema": "precision_insertion_final_capture_completed_v1",
                    "attempt_id": "attempt_1",
                    "candidate_id": "table/0/20195",
                    "confirmed_at_unix_ns": 20,
                }), encoding="utf-8")
                events.append("final_capture_completed")
                return None
            return 0

    monkeypatch.setattr(module.subprocess, "Popen", Pipeline)
    monkeypatch.setattr(module, "_start_recorder",
                        lambda **_kwargs: events.append("recorder_started"))
    monkeypatch.setattr(
        module, "_stop_recorder",
        lambda **_kwargs: (events.append("recorder_stopped") or {
            "schema": "precision_insertion_multiview_recording_manifest_v1",
            "camera_ids": ["100", "101", "102", "103"],
            "views": {}, "missing_camera_ids": []}))
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    assert module.run("--run") == 0
    assert events == [
        "pipeline_started", "execution_ready", "recorder_started",
        "final_capture_completed", "recorder_stopped"]
    receipt = json.loads((receipt_root / "20261030_123456_test" /
                          "recording_ref.json").read_text())
    assert receipt["recording_policy"] == (
        "after_planning_before_first_motion_until_final_capture_before_vlm")
    assert receipt["camera_ids"] == ["100", "101", "102", "103"]
    assert receipt["recording_trigger"]["candidate_id"] == "table/0/20195"
    assert receipt["recording_started_unix_ns"] is not None
    assert receipt["recording_stop_trigger"]["candidate_id"] == (
        "table/0/20195")
    assert receipt["recording_stopped_unix_ns"] is not None
    assert receipt["recording_stop_reason"] == (
        "final_capture_completed_before_vlm_label")
    assert receipt["pipeline_log"]["path"] == "pipeline.log"
    assert receipt["pipeline_log"]["size_bytes"] > 0
    assert len(receipt["pipeline_log"]["sha256"]) == 64
    assert (receipt_root / "20261030_123456_test" /
            "pipeline.log").read_text() == (
                "pipeline started\npipeline finished\n")


def test_failed_plan_preserves_pipeline_diagnostic(tmp_path, monkeypatch):
    module = _module()
    receipt_root = tmp_path / "receipts"
    trigger_root = tmp_path / "triggers"
    monkeypatch.setenv("PRECISION_RUN_OUTPUT_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("PRECISION_RECORDING_RECEIPT_ROOT", str(receipt_root))
    monkeypatch.setenv("PRECISION_RECORDING_TRIGGER_ROOT", str(trigger_root))
    monkeypatch.setenv("PRECISION_RUN_TAG", "20261127_failed_plan")
    monkeypatch.setenv("PRECISION_CODE_COMMIT", "b" * 40)

    class FailedPipeline:
        def __init__(self, _argv, *, env, **_kwargs):
            self.stdout = io.StringIO(
                "planning initialized\nplanner failed: no solution\n")

        def poll(self):
            return 1

    monkeypatch.setattr(module.subprocess, "Popen", FailedPipeline)
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    assert module.run("--plan-only") == 1
    run_dir = receipt_root / "20261127_failed_plan"
    receipt = json.loads((run_dir / "recording_ref.json").read_text())
    assert receipt["pipeline_exit_code"] == 1
    assert receipt["recording"] is None
    assert receipt["pipeline_log"]["path"] == "pipeline.log"
    assert (run_dir / "pipeline.log").read_text() == (
        "planning initialized\nplanner failed: no solution\n")


def test_disabled_video_mode_never_starts_capture4_recorder(
        tmp_path, monkeypatch):
    module = _module()
    receipt_root = tmp_path / "receipts"
    trigger_root = tmp_path / "triggers"
    monkeypatch.setenv("PRECISION_RUN_OUTPUT_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("PRECISION_RECORDING_RECEIPT_ROOT", str(receipt_root))
    monkeypatch.setenv("PRECISION_RECORDING_TRIGGER_ROOT", str(trigger_root))
    monkeypatch.setenv("PRECISION_RUN_TAG", "random_position_no_video")
    monkeypatch.setenv("PRECISION_DISABLE_VIDEO_RECORDING", "1")
    monkeypatch.setenv("PRECISION_CODE_COMMIT", "c" * 40)
    observed = {}

    class Pipeline:
        def __init__(self, _argv, *, env, **_kwargs):
            observed["env"] = env
            self.stdout = io.StringIO("pipeline without video\n")

        def poll(self):
            return 0

    monkeypatch.setattr(module.subprocess, "Popen", Pipeline)
    monkeypatch.setattr(
        module, "_start_recorder",
        lambda **_kwargs: pytest.fail("recorder must stay disabled"))
    assert module.run("--run") == 0
    for name in (
            "PRECISION_EXECUTION_READY_MARKER",
            "PRECISION_RECORDING_READY_ACK",
            "PRECISION_FINAL_CAPTURE_COMPLETED_MARKER"):
        assert name not in observed["env"]
    receipt = json.loads((receipt_root / "random_position_no_video" /
                          "recording_ref.json").read_text())
    assert receipt["video_recording_enabled"] is False
    assert receipt["recording_policy"] == (
        "disabled_for_additional_random_positions")
    assert receipt["remote_directory"] is None
    assert receipt["recording"] is None
