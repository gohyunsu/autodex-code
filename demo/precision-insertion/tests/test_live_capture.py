"""Stock AutoDex camera collectors remain injectable and fail closed on provenance."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion.live_capture import (  # noqa: E402
    _load_saved_frames, collect_board_snapshot, collect_key_capture,
    collect_socket_capture, IncompleteBoardSnapshotError,
)
from precision_insertion.frame_provenance import image_sha256  # noqa: E402


CAMERAS = {"cam_a", "cam_b"}
TIMES = {"cam_a": 100.0, "cam_b": 100.005}
FRAME_IDS = {"cam_a": 7, "cam_b": 8}
IMAGE = np.zeros((24, 32, 3), dtype=np.uint8)


def _provider(request_id, *, source="camera_acquisition"):
    return {"request_id": request_id, "source": source,
            "frames": {serial: {
                "frame_id": FRAME_IDS[serial],
                "image_sha256": image_sha256(IMAGE),
                "timestamp_s": TIMES[serial],
                "max_error_s": 0.001,
                "timestamp_method": "hardware_exposure",
                "clock_domain": "unix_utc",
            } for serial in CAMERAS}}


class SnapshotStub:
    def snap(self, **kwargs):
        assert kwargs["decode"] is True
        assert kwargs["n_expected"] == 2
        return ({serial: {"image": IMAGE.copy(),
                          "frame_id": FRAME_IDS[serial]}
                 for serial in CAMERAS},
                {"request_id": kwargs["request_id"]})


class FoundPoseStub:
    obj_name = "socket_model"
    intrinsics_undist = {"cam_a": {}, "cam_b": {}}
    extrinsics = {"cam_a": {}, "cam_b": {}}

    def __init__(self, *, write_images=True):
        self.write_images = write_images

    def collect_payloads(self, **kwargs):
        assert kwargs["prompt"] == "white socket"
        assert kwargs["n_expected_serials"] == 2
        capture_dir = (None if kwargs["save_capture_dir"] is None else
                       Path(kwargs["save_capture_dir"]))
        if self.write_images and capture_dir is not None:
            image_dir = capture_dir / "images"
            image_dir.mkdir(parents=True)
            for serial in CAMERAS:
                assert cv2.imwrite(str(image_dir / f"{serial}.png"),
                                   IMAGE)
        mask = np.zeros((24, 32), dtype=bool)
        mask[6:15, 8:20] = True
        return (
            {serial: {"mask": mask.copy(), "ts": 200.0,
                      "frame_id": FRAME_IDS[serial],
                      "image_sha256": image_sha256(IMAGE),
                      "image_space": "autodex_undistorted_full_frame"}
             for serial in CAMERAS},
            {serial: {"ok": True, "pose_world": np.eye(4),
                      "quality": 0.8, "inliers": 20, "mask_pixels": 108,
                      "ts": 210.0, "frame_id": FRAME_IDS[serial],
                      "image_sha256": image_sha256(IMAGE),
                      "image_space": "autodex_undistorted_full_frame"}
             for serial in CAMERAS},
            {"request_id": kwargs["request_id"]},
        )


class InlineFoundPoseStub(FoundPoseStub):
    inline_frames = True

    def collect_payloads(self, **kwargs):
        assert kwargs["save_capture_dir"] is None
        assert kwargs["run_info_extra"] == {"return_source_frames": True}
        return super().collect_payloads(**kwargs)

    def take_source_frames(self, request_id, serials, timeout_s):
        assert request_id == 42 and serials == CAMERAS and timeout_s > 0
        ok, payload = cv2.imencode(".png", IMAGE)
        assert ok
        return {serial: {"image": IMAGE.copy(), "png": payload.tobytes()}
                for serial in serials}


def test_socket_inline_frames_are_saved_locally_without_remote_png(tmp_path):
    capture = collect_socket_capture(
        init_orchestrator=InlineFoundPoseStub(write_images=False),
        socket_object="socket_model", capture_id="socket_inline",
        socket_prompt="white socket", capture_root=tmp_path,
        calibrated_camera_ids=CAMERAS,
        acquisition_metadata_for_request=_provider,
        timeout_s=2.0, image_write_timeout_s=1.0,
        request_id_factory=lambda: 42)
    assert set(capture.images_bgr) == CAMERAS
    for serial in CAMERAS:
        path = tmp_path / "socket_inline_request_42" / "images" / f"{serial}.png"
        assert path.is_file()
        assert image_sha256(cv2.imread(str(path))) == image_sha256(IMAGE)


def test_board_uses_original_distorted_jpegs_and_independent_times():
    result = collect_board_snapshot(
        snapshot_orchestrator=SnapshotStub(),
        calibrated_camera_ids=CAMERAS,
        acquisition_metadata_for_request=_provider,
        timeout_s=2.0, request_id_factory=lambda: 42)
    assert result.request_id == 42
    assert set(result.images_bgr) == CAMERAS
    assert result.frame_timestamps_s == TIMES
    assert result.frame_timestamp_source == "camera_acquisition"
    assert result.frame_evidence["cam_a"]["frame_id"] == 7


def test_board_distinguishes_transient_incomplete_camera_payload():
    class IncompleteSnapshot(SnapshotStub):
        def snap(self, **kwargs):
            payload, timing = super().snap(**kwargs)
            del payload["cam_b"]
            return payload, timing

    with pytest.raises(
            IncompleteBoardSnapshotError,
            match="missing or uncalibrated cameras"):
        collect_board_snapshot(
            snapshot_orchestrator=IncompleteSnapshot(),
            calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=_provider,
            timeout_s=2.0, request_id_factory=lambda: 42)


def test_board_rejects_publication_time_even_with_matching_request():
    with pytest.raises(ValueError, match="acquisition-time metadata"):
        collect_board_snapshot(
            snapshot_orchestrator=SnapshotStub(),
            calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=lambda req: _provider(
                req, source="snapshot_publish"),
            timeout_s=2.0, request_id_factory=lambda: 42)


def test_socket_uses_same_request_saved_frames_and_foundpose(tmp_path):
    result = collect_socket_capture(
        init_orchestrator=FoundPoseStub(), socket_object="socket_model",
        capture_id="socket_001", socket_prompt="white socket",
        capture_root=tmp_path, calibrated_camera_ids=CAMERAS,
        acquisition_metadata_for_request=_provider, timeout_s=2.0,
        request_id_factory=lambda: 43)
    assert result.request_id == 43
    assert result.frame_timestamps_s == TIMES
    assert result.frame_evidence["cam_b"]["image_sha256"] == image_sha256(IMAGE)
    assert set(result.images_bgr) == set(result.masks) == set(result.poses)
    assert (tmp_path / "socket_001_request_43/images/cam_a.png").is_file()
    with pytest.raises(FileExistsError):
        collect_socket_capture(
            init_orchestrator=FoundPoseStub(), socket_object="socket_model",
            capture_id="socket_001", socket_prompt="white socket",
            capture_root=tmp_path, calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=_provider, timeout_s=2.0,
            request_id_factory=lambda: 43)


def test_board_socket_requests_mask_only_inference_with_bound_frames(tmp_path):
    class MaskOnlyStub(FoundPoseStub):
        def collect_payloads(self, **kwargs):
            assert kwargs["run_info_extra"] == {"skip_foundpose": True}
            masks, poses, timing = super().collect_payloads(**kwargs)
            for serial, pose in poses.items():
                pose.clear()
                pose.update({"ok": False, "frame_id": FRAME_IDS[serial],
                    "image_sha256": image_sha256(IMAGE),
                    "image_space": "autodex_undistorted_full_frame"})
            return masks, poses, timing

    capture = collect_socket_capture(
        init_orchestrator=MaskOnlyStub(), socket_object="socket_model",
        capture_id="socket_masks", socket_prompt="white socket",
        capture_root=tmp_path, calibrated_camera_ids=CAMERAS,
        acquisition_metadata_for_request=_provider, timeout_s=2.0,
        request_id_factory=lambda: 49, mask_only=True)
    assert set(capture.images_bgr) == CAMERAS
    assert all(row["ok"] is False for row in capture.poses.values())
    assert capture.frame_evidence["cam_b"]["frame_id"] == FRAME_IDS["cam_b"]


def test_saved_frame_reader_waits_for_complete_async_png(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    encoded = cv2.imencode(".png", IMAGE)[1].tobytes()
    source = image_dir / "cam_a.png"
    source.write_bytes(encoded[:-12])
    with pytest.raises(TimeoutError, match="same-request socket frames"):
        _load_saved_frames(tmp_path, {"cam_a"}, timeout_s=0.05)

    def finish_write():
        time.sleep(0.1)
        with source.open("ab") as stream:
            stream.write(encoded[-12:])

    writer = threading.Thread(target=finish_write)
    writer.start()
    try:
        recovered = _load_saved_frames(tmp_path, {"cam_a"}, timeout_s=1.0)
    finally:
        writer.join()
    np.testing.assert_array_equal(recovered["cam_a"], IMAGE)


def test_saved_frame_reader_checks_queued_files_after_wait_deadline(
        tmp_path, monkeypatch):
    from precision_insertion import raw_camera_capture

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for camera in CAMERAS:
        cv2.imwrite(str(image_dir / f"{camera}.png"), IMAGE)
    monkeypatch.setattr(raw_camera_capture, "configured_capture_io_workers",
                        lambda: 1)
    original_imread = cv2.imread

    def slow_first_read(path, mode):
        if path.endswith("cam_a.png"):
            time.sleep(0.04)
        return original_imread(path, mode)

    monkeypatch.setattr(cv2, "imread", slow_first_read)
    recovered = _load_saved_frames(tmp_path, CAMERAS, timeout_s=0.01)
    assert set(recovered) == CAMERAS


def test_incorrect_object_color_is_rejected_before_camera_request(tmp_path):
    for color, collector, object_name, prompt_name in (
            ("red", collect_socket_capture, "socket_model", "socket_prompt"),
            ("blue", collect_key_capture, "key_model", "key_prompt"),
            ("silver", collect_socket_capture, "socket_model", "socket_prompt"),
            ("beige", collect_key_capture, "key_model", "key_prompt"),
            ("cyan", collect_socket_capture, "socket_model", "socket_prompt"),
            ("magenta", collect_key_capture, "key_model", "key_prompt"),
            ("gold", collect_socket_capture, "socket_model", "socket_prompt")):
        with pytest.raises(ValueError, match="key and socket are white"):
            collector(
                init_orchestrator=SimpleNamespace(obj_name=object_name),
                **({"socket_object": object_name} if prompt_name == "socket_prompt"
                   else {"key_object": object_name}),
                capture_id="capture_1", **{prompt_name: f"{color} {object_name}"},
                capture_root=tmp_path, calibrated_camera_ids=CAMERAS,
                acquisition_metadata_for_request=_provider, timeout_s=2.0)


def test_socket_rejects_mask_pose_hash_from_another_camera_frame(tmp_path):
    class WrongSource(FoundPoseStub):
        def collect_payloads(self, **kwargs):
            masks, poses, timing = super().collect_payloads(**kwargs)
            masks["cam_b"]["image_sha256"] = "0" * 64
            return masks, poses, timing

    with pytest.raises(ValueError, match="source pixels differ"):
        collect_socket_capture(
            init_orchestrator=WrongSource(), socket_object="socket_model",
            capture_id="socket_wrong_source", socket_prompt="white socket",
            capture_root=tmp_path, calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=_provider, timeout_s=2.0,
            request_id_factory=lambda: 55)


def test_socket_rejects_missing_same_request_image(tmp_path):
    with pytest.raises(TimeoutError, match="same-request socket frames"):
        collect_socket_capture(
            init_orchestrator=FoundPoseStub(write_images=False),
            socket_object="socket_model", capture_id="socket_002",
            socket_prompt="white socket", capture_root=tmp_path,
            calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=_provider, timeout_s=1.0,
            image_write_timeout_s=0.05, request_id_factory=lambda: 44)


def test_socket_rejects_wrong_initialized_foundpose_model(tmp_path):
    with pytest.raises(ValueError, match="not initialized"):
        collect_socket_capture(
            init_orchestrator=FoundPoseStub(), socket_object="other_socket",
            capture_id="socket_001", socket_prompt="white socket",
            capture_root=tmp_path, calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=_provider, timeout_s=1.0,
            request_id_factory=lambda: 43)


def test_board_rejects_same_request_but_wrong_frame_id_or_pixels():
    def wrong_frame(req):
        metadata = _provider(req)
        metadata["frames"]["cam_a"]["frame_id"] = 99
        return metadata

    with pytest.raises(ValueError, match="frame ID mismatch"):
        collect_board_snapshot(
            snapshot_orchestrator=SnapshotStub(), calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=wrong_frame, timeout_s=2.0,
            request_id_factory=lambda: 42)

    def wrong_pixels(req):
        metadata = _provider(req)
        metadata["frames"]["cam_b"]["image_sha256"] = "0" * 64
        return metadata

    with pytest.raises(ValueError, match="image digest mismatch"):
        collect_board_snapshot(
            snapshot_orchestrator=SnapshotStub(), calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=wrong_pixels, timeout_s=2.0,
            request_id_factory=lambda: 42)
    # The independent VLM snapshot keeps the producer's frame identity and
    # timestamps while its saved undistorted pixels are checked separately.
    visual = collect_board_snapshot(
        snapshot_orchestrator=SnapshotStub(), calibrated_camera_ids=CAMERAS,
        acquisition_metadata_for_request=wrong_pixels, timeout_s=2.0,
        request_id_factory=lambda: 49, verify_pixels=False)
    assert visual.frame_evidence["cam_b"]["image_sha256"] == "0" * 64


def test_rejects_old_stock_payload_without_frame_id(tmp_path):
    class StockSnapshot(SnapshotStub):
        def snap(self, **kwargs):
            result, timing = super().snap(**kwargs)
            for item in result.values():
                del item["frame_id"]
            return result, timing

    with pytest.raises(ValueError, match="frame ID mismatch"):
        collect_board_snapshot(
            snapshot_orchestrator=StockSnapshot(), calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=_provider, timeout_s=2.0,
            request_id_factory=lambda: 42)

    class StockFoundPose(FoundPoseStub):
        def collect_payloads(self, **kwargs):
            masks, poses, timing = super().collect_payloads(**kwargs)
            for item in list(masks.values()) + list(poses.values()):
                del item["frame_id"]
            return masks, poses, timing

    with pytest.raises(ValueError, match="frame ID mismatch"):
        collect_socket_capture(
            init_orchestrator=StockFoundPose(), socket_object="socket_model",
            capture_id="socket_old", socket_prompt="white socket",
            capture_root=tmp_path, calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=_provider, timeout_s=2.0,
            request_id_factory=lambda: 45)


def test_key_capture_reuses_strict_foundpose_frame_binding(tmp_path):
    class KeyFoundPoseStub(FoundPoseStub):
        obj_name = "key_model"

        def collect_payloads(self, **kwargs):
            assert kwargs["prompt"] == "white key on tabletop"
            kwargs["prompt"] = "white socket"
            return super().collect_payloads(**kwargs)

    capture = collect_key_capture(
        init_orchestrator=KeyFoundPoseStub(), key_object="key_model",
        capture_id="key_001", key_prompt="white key on tabletop",
        capture_root=tmp_path, calibrated_camera_ids=CAMERAS,
        acquisition_metadata_for_request=_provider, timeout_s=2.0,
        request_id_factory=lambda: 46)
    assert capture.request_id == 46
    assert capture.frame_evidence["cam_a"]["frame_id"] == 7
    assert set(capture.images_bgr) == CAMERAS
    with pytest.raises(ValueError, match="selected key"):
        collect_key_capture(
            init_orchestrator=FoundPoseStub(), key_object="key_model",
            capture_id="key_002", key_prompt="white key on tabletop",
            capture_root=tmp_path, calibrated_camera_ids=CAMERAS,
            acquisition_metadata_for_request=_provider, timeout_s=2.0,
            request_id_factory=lambda: 47)


def test_pose_only_key_capture_does_not_wait_for_daemon_pngs(tmp_path):
    class KeyFoundPoseStub(FoundPoseStub):
        obj_name = "key_model"

        def collect_payloads(self, **kwargs):
            kwargs["prompt"] = "white socket"
            return super().collect_payloads(**kwargs)

    result = collect_key_capture(
        init_orchestrator=KeyFoundPoseStub(write_images=False),
        key_object="key_model", capture_id="key_pose_only",
        key_prompt="white key on tabletop", capture_root=tmp_path,
        calibrated_camera_ids=CAMERAS,
        acquisition_metadata_for_request=_provider,
        timeout_s=2.0, image_write_timeout_s=.001,
        request_id_factory=lambda: 48, pose_only=True)
    assert result.images_bgr == {}
    assert not (tmp_path / "key_pose_only_request_48").exists()
    assert result.frame_timestamps_s == TIMES
    assert result.frame_evidence["cam_b"]["frame_id"] == FRAME_IDS["cam_b"]


def test_inline_profile_keeps_normal_key_capture_pose_only(tmp_path):
    class InlineKeyFoundPose(FoundPoseStub):
        obj_name = "key_model"
        inline_frames = True

        def collect_payloads(self, **kwargs):
            assert kwargs["save_capture_dir"] is None
            assert "run_info_extra" not in kwargs
            kwargs["prompt"] = "white socket"
            return super().collect_payloads(**kwargs)

        def take_source_frames(self, *_args, **_kwargs):
            pytest.fail("pose-only trial must not transfer source PNGs")

    capture = collect_key_capture(
        init_orchestrator=InlineKeyFoundPose(write_images=False),
        key_object="key_model", capture_id="inline_pose_only",
        key_prompt="white key on tabletop", capture_root=tmp_path,
        calibrated_camera_ids=CAMERAS,
        acquisition_metadata_for_request=_provider,
        timeout_s=2.0, request_id_factory=lambda: 49, pose_only=True)
    assert capture.images_bgr == {}
    assert not (tmp_path / "inline_pose_only_request_49").exists()
