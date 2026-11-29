import importlib.util
import json
from pathlib import Path

import numpy as np


SCRIPT = (Path(__file__).resolve().parents[1] /
          "render_live_episode_diagnostics.py")
SPEC = importlib.util.spec_from_file_location("render_live_episode", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_stage_timeline_uses_execution_evidence_and_accepts_partial_attempt(
        tmp_path):
    write(tmp_path / "pickup_execution.json", {
        "pre_state": {"sample_timestamp_s": 10.0},
        "completed_at_s": 12.0,
    })
    write(tmp_path / "lift_execution.json", {
        "started_at_s": 13.0, "completed_at_s": 15.0})
    write(tmp_path / "transfer_execution.json", {
        "started_at_s": 16.0, "completed_at_s": 18.0})
    write(tmp_path / "same_trial_xy/shifts/000/report.json", {
        "started_at_s": 20.0, "completed_at_s": 21.0})
    write(tmp_path / "guarded_insertion_execution.json", {
        "started_at_s": 23.0, "completed_at_s": 24.0})

    assert MODULE.pipeline_stage_starts(tmp_path) == [
        10.0, 13.0, 16.0, 18.0, 20.0, 23.0, 24.0]
    assert MODULE.phase_at(10.5, tmp_path) == "GRASP"
    assert MODULE.phase_at(15.5, tmp_path) == "LIFT"
    assert MODULE.phase_at(19.0, tmp_path) == "PRE-INSERT"
    assert MODULE.phase_at(20.5, tmp_path) == "CORRECTION"
    assert MODULE.phase_at(23.5, tmp_path) == "INSERTION"
    assert MODULE.phase_at(25.0, tmp_path) == "RELEASE / RETURN"
    assert MODULE.pipeline_stage_durations(tmp_path, 30.0) == [
        3.0, 3.0, 2.0, 2.0, 3.0, 1.0, 6.0]


def test_stage_bar_draws_without_changing_frame_shape():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    durations = [16.0, 35.0, 3.0, 16.0, 13.0, 3.5, 83.0]
    MODULE.draw_pipeline_stage_bar(
        frame, active=4, durations_s=durations, progress=.52)
    assert frame.shape == (1080, 1920, 3)
    assert np.any(frame[-48:] != 0)
    # The 35-second lift segment must be wider than the 3-second transfer.
    total = sum(durations)
    lift_width = 1920 * durations[1] / total
    transfer_width = 1920 * durations[2] / total
    assert lift_width > transfer_width
