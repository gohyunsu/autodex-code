"""A new physical attempt consumes the latest socket pose without averaging."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion.calibration import SessionCalibration  # noqa: E402
from precision_insertion.config import select_mode  # noqa: E402
from precision_insertion.session_runner import SessionRunner  # noqa: E402
from precision_insertion import session_runner  # noqa: E402


def _calibration(x: float, yaw_rad: float, tag: str) -> SessionCalibration:
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    pose = np.array([
        [c, -s, 0., x],
        [s, c, 0., 0.],
        [0., 0., 1., .06],
        [0., 0., 0., 1.],
    ])
    record = {"tag": tag, "socket_pose_robot": pose.tolist()}
    return SessionCalibration({}, pose, {}, {"mesh": {}, "cuboid": {}}, record)


def test_refresh_replaces_pose_and_rebinds_pending_xy(tmp_path, monkeypatch):
    runner = object.__new__(SessionRunner)
    runner.mode = select_mode("cylinder", 5)
    runner.catalog = {"test": True}
    runner.catalog_sha256 = "c" * 64
    runner.output_dir = tmp_path / "run"
    runner.output_dir.mkdir()
    runner._capture_id = "previous_key"
    runner._socket_refresh_index = 0
    old = _calibration(.50, 0., "old")
    new = _calibration(.501, np.pi / 2., "new")
    runner.calibration = old
    runner.session_sha256 = session_runner._digest(old.record)
    runner._pending_next_trial_xy = {
        "increment_socket_xy_m": [0.001, 0.],
        "applied_step_socket_xy_m": [0.001, 0.],
        "prior_wrist_correction_socket_m": [0.002, 0.],
        "next_wrist_correction_socket_m": [0.003, 0.],
        "session_calibration_sha256": runner.session_sha256,
    }
    monkeypatch.setattr(
        SessionRunner, "current_decision",
        lambda self: SimpleNamespace(action="capture_fresh_key"))
    monkeypatch.setattr(session_runner, "validate_catalog_session",
                        lambda *args, **kwargs: None)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "session_calibration.json").write_text(
        json.dumps(new.record), encoding="utf-8")
    (evidence / "evidence_manifest.json").write_text(
        json.dumps({"test": True}), encoding="utf-8")

    binding = runner.refresh_socket_calibration(new, evidence_dir=evidence)

    assert runner.calibration is new
    assert runner.session_sha256 == session_runner._digest(new.record)
    assert runner.socket_refresh_index == 1
    # Old +X points along new -Y after a +90 degree socket-frame rotation.
    assert np.allclose(
        runner._pending_next_trial_xy["next_wrist_correction_socket_m"],
        [0., -0.003], atol=1e-12)
    saved = json.loads(binding.read_text(encoding="utf-8"))
    assert np.allclose(
        saved["translation_delta_robot_mm"], [1.0, 0.0, 0.0], atol=1e-12)
    assert saved["pending_xy_rebound"] is True
    assert saved["session_calibration_sha256"] == runner.session_sha256
    assert saved["source_calibration_sha256"] == hashlib.sha256(
        (evidence / "session_calibration.json").read_bytes()).hexdigest()
