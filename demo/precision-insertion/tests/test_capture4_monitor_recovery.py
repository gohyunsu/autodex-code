from pathlib import Path
import queue
import time

import numpy as np

from monitor_capture4_cameras import _grid, _recover_stream, _stale_serials
from src.execution.daemon.snapshot_daemon import shared_memory_fingerprint


def test_stale_serials_ignores_placeholders_and_recent_frames():
    assert _stale_serials(
        ["cam-a", "cam-b", "camera 3"],
        {"cam-a": 9.0, "cam-b": 3.0},
        now=10.0, started_at=2.0, stale_after_s=5.0,
    ) == ["cam-b"]


def test_stale_serials_eventually_includes_never_seen_camera():
    assert _stale_serials(
        ["cam-a"], {}, now=8.0, started_at=2.0, stale_after_s=5.0,
    ) == ["cam-a"]


def test_recover_stream_reloads_before_rearming():
    calls = []

    class Controller:
        def reload_cameras(self):
            calls.append("reload")

        def start(self, mode, *, syncMode, fps):
            calls.append(("start", mode, syncMode, fps))

    results = queue.SimpleQueue()
    _recover_stream(
        Controller(), 10, results, ("cam-a",), ("cam-a",),
        lambda: ["cam-a"],
        expected_count=1)
    assert results.get() == ("recovered", ["cam-a"])
    assert calls == ["reload", ("start", "stream", False, 10)]


def test_recover_stream_does_not_reload_while_camera_is_unplugged():
    class Controller:
        def reload_cameras(self):
            raise AssertionError("must wait for the device to reappear")

    results = queue.SimpleQueue()
    _recover_stream(
        Controller(), 10, results, ("cam-a",), ("cam-a",), lambda: [],
        expected_count=1)
    assert results.get() == (
        "waiting", {"missing": ["cam-a"], "available": [],
                    "newly_visible": []})


def test_recover_stream_accepts_a_replacement_camera_set():
    calls = []

    class Controller:
        def reload_cameras(self):
            calls.append("reload")

        def start(self, mode, *, syncMode, fps):
            calls.append(("start", mode, syncMode, fps))

    results = queue.SimpleQueue()
    _recover_stream(
        Controller(), 10, results, ("cam-old",), ("cam-old",),
        lambda: ["cam-new"],
        expected_count=1)
    assert results.get() == ("recovered", ["cam-new"])
    assert calls == ["reload", ("start", "stream", False, 10)]


def test_recover_stream_accepts_a_smaller_changed_topology_once():
    calls = []

    class Controller:
        def reload_cameras(self):
            calls.append("reload")

        def start(self, mode, *, syncMode, fps):
            calls.append(("start", mode, syncMode, fps))

    results = queue.SimpleQueue()
    _recover_stream(
        Controller(), 10, results, ("cam-removed",), ("cam-removed",),
        lambda: ["cam-still-connected"], expected_count=2)
    assert results.get() == ("recovered", ["cam-still-connected"])
    assert calls == ["reload", ("start", "stream", False, 10)]


def test_recover_stream_adds_newly_visible_camera_to_placeholder():
    calls = []

    class Controller:
        def reload_cameras(self):
            calls.append("reload")

        def start(self, mode, *, syncMode, fps):
            calls.append(("start", mode, syncMode, fps))

    results = queue.SimpleQueue()
    _recover_stream(
        Controller(), 10, results, (), ("cam-a",),
        lambda: ["cam-a", "cam-b"], expected_count=3)
    assert results.get() == ("recovered", ["cam-a", "cam-b"])
    assert calls == ["reload", ("start", "stream", False, 10)]


def test_shared_memory_fingerprint_changes_when_names_are_recreated(tmp_path: Path):
    suffixes = ("_image_a", "_image_b", "_fid_a", "_fid_b", "_flag")
    for suffix in suffixes:
        (tmp_path / f"cam-a{suffix}").write_bytes(b"old")
    before = shared_memory_fingerprint(["cam-a"], root=tmp_path)

    target = tmp_path / "cam-a_image_a"
    target.unlink()
    time.sleep(0.01)
    target.write_bytes(b"new")
    after = shared_memory_fingerprint(["cam-a"], root=tmp_path)

    assert before != after


def test_five_camera_grid_uses_three_by_two_layout():
    order = [f"cam-{index}" for index in range(5)]
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    grid = _grid(
        {serial: image for serial in order}, order, 80,
        {serial: 10.0 for serial in order}, stale_after_s=5.0)
    assert grid.shape == (120, 240, 3)
