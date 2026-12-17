import importlib.util
import json
from pathlib import Path

import pytest


def _module():
    path = Path(__file__).resolve().parents[1] / "run_bread_transfer.py"
    spec = importlib.util.spec_from_file_location("bread_run_gate", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _scene(planning_ready):
    return {
        "schema": "bread_transfer_scene_capture_v1",
        "complete": True,
        "planning_ready": planning_ready,
        "planning_blockers": [{"role": "bread"}],
        "objects": {
            "bread": {}, "source_holder": {}, "target_holder": {},
        },
    }


def test_scene_gate_rejects_diagnostic_only_capture(tmp_path):
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(_scene(False)))
    with pytest.raises(ValueError, match="diagnostic-only"):
        _module()._load_scene(path)


def test_scene_gate_accepts_planning_ready_capture(tmp_path):
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(_scene(True)))
    assert _module()._load_scene(path)["planning_ready"] is True


def test_main_forwards_read_live_start(tmp_path, monkeypatch):
    module = _module()
    seen = {}
    monkeypatch.setattr(module, "run_bread_transfer", lambda **kwargs: (
        seen.update(kwargs) or {"status": "preflight_passed"}))
    output = tmp_path / "out"
    assert module.main([
        "--scene-poses", str(tmp_path / "scene.json"),
        "--output-dir", str(output),
        "--read-live-start",
    ]) == 0
    assert seen["read_live_start"] is True
