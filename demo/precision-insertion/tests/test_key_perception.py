"""Fresh key pose must use bound frames and agreeing AutoDex views."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion.config import select_mode  # noqa: E402
from precision_insertion.calibration import SessionCalibration  # noqa: E402
from precision_insertion.frame_provenance import image_sha256  # noqa: E402
from precision_insertion.key_perception import (  # noqa: E402
    admit_held_key_capture, admit_key_capture, admit_postlift_key_capture,
    verify_key_capture_artifacts, write_key_capture_artifacts,
    write_key_pose_artifacts,
)
from precision_insertion.initial_visual import (  # noqa: E402
    initial_visual_source, write_initial_visual_capture,
)
from precision_insertion.live_capture import KeyCaptureInput  # noqa: E402
from precision_insertion.raw_camera_capture import RawCameraCapture  # noqa: E402
from precision_insertion.perception_evidence import SocketViewLimits  # noqa: E402
from precision_insertion.world import add_fixed_mesh_fixtures  # noqa: E402
from autodex.utils.conversion import se32cart  # noqa: E402


CAMERAS = ("cam_a", "cam_b")


class SelectorStub:
    intrinsics_undist = {
        camera: np.array([[100, 0, 16], [0, 100, 12], [0, 0, 1]], dtype=float)
        for camera in CAMERAS}
    extrinsics = {}
    for _camera in CAMERAS:
        _extrinsic = np.eye(4)
        _extrinsic[2, 3] = 1.0
        extrinsics[_camera] = _extrinsic

    def __init__(self, object_name):
        self.obj_name = object_name
        self.calls = 0

    def refine_from_payloads(self, masks, poses, **kwargs):
        self.calls += 1
        assert kwargs["selection_mode"] == "iou"
        assert set(kwargs["subset_serials"]) == set(CAMERAS)
        return poses["cam_a"]["pose_world"], {
            "best_serial": "cam_a", "best_iou": 0.8,
            "sil_loss": 0.001, "sil_skipped": False,
        }


def _capture(poses, tmp_path):
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    mask = np.zeros((24, 32), dtype=bool)
    mask[6:15, 8:20] = True
    times = {"cam_a": 100.0, "cam_b": 100.005}
    frame_ids = {"cam_a": 21, "cam_b": 22}
    return KeyCaptureInput(
        "key_001", 51, "white cylindrical key",
        {serial: image.copy() for serial in CAMERAS},
        {serial: {"mask": mask.copy(), "frame_id": frame_ids[serial]}
         for serial in CAMERAS},
        {serial: {"ok": True, "pose_world": poses[serial],
                  "quality": 0.8, "inliers": 20, "mask_pixels": 108,
                  "frame_id": frame_ids[serial]}
         for serial in CAMERAS},
        times, "camera_acquisition",
        {serial: {"frame_id": frame_ids[serial],
                  "image_sha256": image_sha256(image),
                  "timestamp_s": times[serial], "max_error_s": 0.001,
                  "timestamp_method": "hardware_exposure",
                  "clock_domain": "unix_utc"}
         for serial in CAMERAS},
        tmp_path / "key_001_request_51")


def _session(root, mode, *, socket_x=0.4):
    mesh = (root / "object_processing" / mode.socket_object /
            "processed_data" / "mesh" / "static_collision.obj")
    mesh.parent.mkdir(parents=True, exist_ok=True)
    vertices = [
        (socket_x + dx, dy, dz)
        for dx in (-0.02, 0.02)
        for dy in (-0.02, 0.02)
        for dz in (-0.02, 0.02)
    ]
    mesh.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in vertices),
                    encoding="utf-8")
    if mode.family == "cylinder":
        info = (root / "object_processing" / mode.key_object /
                "processed_data" / "info")
        tabletop = info / "tabletop"
        tabletop.mkdir(parents=True, exist_ok=True)
        (info / "symmetry.json").write_text(json.dumps({
            "type": "Dinf", "center": [0, 0, 0.04],
            "axes": [{"axis": [0, 0, 1], "fold": "inf"},
                     {"axis": [1, 0, 0], "fold": 2}],
        }), encoding="utf-8")
        end_down = np.diag([1., -1., -1., 1.])
        end_down[2, 3] = 0.08
        side_down = np.array([[0., 0., 1., 0.], [0., 1., 0., 0.],
                              [-1., 0., 0., 0.015], [0., 0., 0., 1.]])
        np.save(tabletop / "000.npy", end_down)
        np.save(tabletop / "001.npy", side_down)
        key_mesh = (root / "object_processing" / mode.key_object /
                    "raw_mesh" / f"{mode.key_object}.obj")
        key_mesh.parent.mkdir(parents=True, exist_ok=True)
        angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        key_mesh.write_text("".join(
            f"v {0.015 * np.cos(a)} {0.015 * np.sin(a)} {z}\n"
            for z in (0., 0.08) for a in angles), encoding="utf-8")
    pose = np.eye(4)
    world = add_fixed_mesh_fixtures(
        {"mesh": {}, "cuboid": {}},
        {"fixture_socket": {"pose_robot": pose,
                            "collision_mesh": mesh}})
    record = {
        "mode": {"family": mode.family, "gap_mm": mode.gap_mm,
                 "key_object": mode.key_object,
                 "socket_object": mode.socket_object},
        "c2r": np.eye(4).tolist(),
        "socket_pose_robot": pose.tolist(),
        "socket_collision_mesh": str(mesh.resolve()),
        "socket_collision_mesh_sha256": hashlib.sha256(
            mesh.read_bytes()).hexdigest(),
    }
    camera_snapshot = {
        "intrinsics_full": {
            serial: {"K_undist": SelectorStub.intrinsics_undist[serial].tolist()}
            for serial in CAMERAS},
        "extrinsics_full": {
            serial: SelectorStub.extrinsics[serial].tolist()
            for serial in CAMERAS},
    }
    record["camera_calibration"] = camera_snapshot
    record["camera_calibration_sha256"] = hashlib.sha256(json.dumps(
        camera_snapshot, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()
    assert world["mesh"]["fixture_socket"]["pose"] == se32cart(pose).tolist()
    support = {"source": "configured_table_surface", "table_surface_z_m": 0.0}
    return SessionCalibration(support, pose, {}, world, record)


def _admit(capture, mode, root, selector, *, socket_x=0.4):
    return admit_key_capture(
        capture=capture, init_orchestrator=selector,
        mode=mode, shared_root=root,
        calibration=_session(root, mode, socket_x=socket_x),
        calibrated_camera_ids=set(CAMERAS),
        view_limits=SocketViewLimits(50, 0.5, 10, 2, 0.02),
        maximum_multiview_center_error_mm=2.0,
        maximum_multiview_angle_error_deg=5.0,
        maximum_socket_mask_overlap_fraction=0.1,
        socket_projection_dilation_px=0,
        minimum_refinement_iou=0.5)


def test_cylinder_tabletop_uses_support_constrained_mesh_fit(
        tmp_path, monkeypatch):
    monkeypatch.setenv("PRECISION_KEY_POSE_MODE", "support_constrained_body")
    mode = select_mode("cylinder", 10)
    raw_pose = np.eye(4)
    raw_pose[2, 3] = 0.25
    capture = _capture({camera: raw_pose for camera in CAMERAS}, tmp_path)
    selector = SelectorStub(mode.key_object)
    session = _session(tmp_path, mode)
    observation = admit_key_capture(
        capture=capture, init_orchestrator=selector, mode=mode,
        shared_root=tmp_path, calibration=session,
        calibrated_camera_ids=set(CAMERAS),
        view_limits=SocketViewLimits(50, 0.5, 10, 2, 0.02),
        maximum_multiview_center_error_mm=2.0,
        maximum_multiview_angle_error_deg=5.0,
        maximum_socket_mask_overlap_fraction=0.1,
        socket_projection_dilation_px=0,
        minimum_refinement_iou=0.5)
    assert observation.selection["method"] == "support_constrained_key_body"
    assert selector.calls == 1
    hypotheses = observation.selection["support_body_fit_hypotheses"]
    assert set(hypotheses) == {"upright", "side_down"}
    selected = observation.selection["tabletop_axis_layout"]
    assert hypotheses[selected]["mean_body_iou"] == max(
        row["mean_body_iou"] for row in hypotheses.values())
    assert observation.selection["support_body_fit"]["camera_ids"] == [
        "cam_a", "cam_b"]


def test_side_down_cylinder_uses_measured_board_support(tmp_path, monkeypatch):
    monkeypatch.setenv("PRECISION_KEY_POSE_MODE", "support_constrained_body")
    mode = select_mode("cylinder", 10)
    raw_pose = np.eye(4)
    raw_pose[:3, :3] = np.array([[0., 0., 1.],
                                [0., 1., 0.],
                                [-1., 0., 0.]])
    raw_pose[2, 3] = 0.01
    capture = _capture({camera: raw_pose for camera in CAMERAS}, tmp_path)
    session = _session(tmp_path, mode)
    board = np.diag([1., -1., -1., 1.])
    session = replace(session, board={"T_robot_board": board.tolist()})
    symmetry = (tmp_path / "object_processing" / mode.key_object /
                "processed_data" / "info" / "symmetry.json")
    symmetry.parent.mkdir(parents=True, exist_ok=True)
    symmetry.write_text(json.dumps({
        "type": "Dinf", "center": [0, 0, 0.04],
        "axes": [{"axis": [0, 0, 1], "fold": "inf"},
                 {"axis": [1, 0, 0], "fold": 2}]}))
    mesh = (tmp_path / "object_processing" / mode.key_object /
            "raw_mesh" / f"{mode.key_object}.obj")
    mesh.parent.mkdir(parents=True, exist_ok=True)
    mesh.write_text("".join(
        f"v {x} {y} {z}\n" for x in (-0.015, 0.015)
        for y in (-0.015, 0.015) for z in (0., 0.08)))
    observation = admit_key_capture(
        capture=capture, init_orchestrator=SelectorStub(mode.key_object),
        mode=mode, shared_root=tmp_path, calibration=session,
        calibrated_camera_ids=set(CAMERAS),
        view_limits=SocketViewLimits(50, 0.5, 10, 2, 0.02),
        maximum_multiview_center_error_mm=2.0,
        maximum_multiview_angle_error_deg=5.0,
        maximum_socket_mask_overlap_fraction=0.1,
        socket_projection_dilation_px=0,
        minimum_refinement_iou=0.5)
    assert observation.selection["method"] == "support_constrained_key_body"
    assert observation.selection["tabletop_axis_layout"] == "side_down"
    assert observation.selection["tabletop_axis_layout_source"] == (
        "multiview_support_body_fit")
    assert observation.selection["board_support_offset_m"] is not None
    assert observation.pose_world[2, 3] == pytest.approx(0.015)


def test_side_down_cylinder_uses_board_free_table_plane(tmp_path, monkeypatch):
    monkeypatch.setenv("PRECISION_KEY_POSE_MODE", "support_constrained_body")
    mode = select_mode("cylinder", 10)
    raw_pose = np.eye(4)
    raw_pose[:3, :3] = np.array([[0., 0., 1.],
                                [0., 1., 0.],
                                [-1., 0., 0.]])
    raw_pose[2, 3] = 0.01
    capture = _capture({camera: raw_pose for camera in CAMERAS}, tmp_path)
    session = replace(_session(tmp_path, mode), board={
        "source": "configured_table_surface", "table_surface_z_m": 0.02})
    symmetry = (tmp_path / "object_processing" / mode.key_object /
                "processed_data" / "info" / "symmetry.json")
    symmetry.parent.mkdir(parents=True, exist_ok=True)
    symmetry.write_text(json.dumps({
        "type": "Dinf", "center": [0, 0, 0.04],
        "axes": [{"axis": [0, 0, 1], "fold": "inf"},
                 {"axis": [1, 0, 0], "fold": 2}]}))
    mesh = (tmp_path / "object_processing" / mode.key_object /
            "raw_mesh" / f"{mode.key_object}.obj")
    mesh.parent.mkdir(parents=True, exist_ok=True)
    mesh.write_text("".join(
        f"v {x} {y} {z}\n" for x in (-0.015, 0.015)
        for y in (-0.015, 0.015) for z in (0., 0.08)))

    observation = admit_key_capture(
        capture=capture, init_orchestrator=SelectorStub(mode.key_object),
        mode=mode, shared_root=tmp_path, calibration=session,
        calibrated_camera_ids=set(CAMERAS),
        view_limits=SocketViewLimits(50, 0.5, 10, 2, 0.02),
        maximum_multiview_center_error_mm=2.0,
        maximum_multiview_angle_error_deg=5.0,
        maximum_socket_mask_overlap_fraction=0.1,
        socket_projection_dilation_px=0,
        minimum_refinement_iou=0.5)

    assert observation.selection["method"] == "support_constrained_key_body"
    assert observation.selection["tabletop_axis_layout"] == "side_down"
    assert observation.selection["board_support_offset_m"] is None
    assert observation.pose_world[2, 3] == pytest.approx(0.035)


def test_explicit_end_down_override_controls_support_fit_class(
        tmp_path, monkeypatch):
    mode = select_mode("cylinder", 10)
    raw_pose = np.eye(4)
    raw_pose[:3, :3] = np.array([[0., 0., 1.],
                                [0., 1., 0.],
                                [-1., 0., 0.]])
    capture = _capture({camera: raw_pose for camera in CAMERAS}, tmp_path)
    session = replace(_session(tmp_path, mode),
                      board={"T_robot_board": np.eye(4).tolist()})
    symmetry = (tmp_path / "object_processing" / mode.key_object /
                "processed_data" / "info" / "symmetry.json")
    symmetry.parent.mkdir(parents=True, exist_ok=True)
    symmetry.write_text(json.dumps({
        "type": "Dinf", "center": [0, 0, 0.04],
        "axes": [{"axis": [0, 0, 1], "fold": "inf"},
                 {"axis": [1, 0, 0], "fold": 2}]}))
    monkeypatch.setenv("PRECISION_KEY_TABLETOP_OVERRIDE", "end_down")
    monkeypatch.setenv("PRECISION_KEY_POSE_MODE", "support_constrained_body")
    observation = admit_key_capture(
        capture=capture, init_orchestrator=SelectorStub(mode.key_object),
        mode=mode, shared_root=tmp_path, calibration=session,
        calibrated_camera_ids=set(CAMERAS),
        view_limits=SocketViewLimits(50, 0.5, 10, 2, 0.02),
        maximum_multiview_center_error_mm=2.0,
        maximum_multiview_angle_error_deg=5.0,
        maximum_socket_mask_overlap_fraction=0.1,
        socket_projection_dilation_px=0,
        minimum_refinement_iou=0.5)
    assert observation.selection["method"] == "support_constrained_key_body"
    assert observation.selection["tabletop_axis_layout"] == "upright"
    assert observation.selection["stock_axis_layout"] == "side_down"
    assert observation.selection["tabletop_axis_layout_source"] == (
        "explicit_tabletop_override")
    assert observation.pose_world[2, 3] == pytest.approx(0.08)


def test_square_key_uses_agreeing_iou_selected_pose_and_full_capture_interval(
        tmp_path):
    mode = select_mode("square", 1.5)
    first = np.eye(4)
    second = np.eye(4)
    second[0, 3] = 0.001
    capture = _capture({"cam_a": first, "cam_b": second}, tmp_path)
    selector = SelectorStub(mode.key_object)
    result = _admit(capture, mode, tmp_path, selector)
    assert selector.calls == 1
    assert result.selected_camera_id == "cam_a"
    assert result.selection["minimum_refinement_iou"] == 0.5
    assert result.consistency["max_center_residual_mm"] == pytest.approx(1.0)
    assert result.acquisition_interval_s == pytest.approx((99.999, 100.006))
    assert result.to_record()["robot_ready"] is False
    with pytest.raises(ValueError, match="timing differs"):
        write_key_capture_artifacts(
            capture, replace(result, acquisition_interval_s=(99.0, 100.006)),
            tmp_path / "bad_key_evidence")
    bundle = write_key_capture_artifacts(
        capture, result, tmp_path / "key_evidence")
    assert verify_key_capture_artifacts(bundle)["robot_ready"] is False
    with pytest.raises(FileExistsError):
        write_key_capture_artifacts(capture, result, bundle)
    result.require_state_alignment(state_timestamp_s=100.003,
                                   maximum_skew_s=0.01)
    with pytest.raises(ValueError, match="every key view"):
        result.require_state_alignment(state_timestamp_s=100.02,
                                       maximum_skew_s=0.01)
    bounded = replace(
        result, acquisition_interval_s=(100., 112.),
        frame_evidence={camera: {**row,
                                 "timestamp_method": "bounded_request_interval"}
                        for camera, row in result.frame_evidence.items()})
    bounded.require_state_alignment(state_timestamp_s=106.,
                                    maximum_skew_s=0.01)
    with pytest.raises(ValueError, match="every key view"):
        bounded.require_state_alignment(state_timestamp_s=113.,
                                        maximum_skew_s=0.01)
    (bundle / "images" / "cam_a.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="key evidence changed"):
        verify_key_capture_artifacts(bundle)


def test_pose_only_key_plans_without_saved_foundpose_images_and_keeps_visual_ids(
        tmp_path):
    mode = select_mode("square", 1.5)
    poses = {camera: np.eye(4) for camera in CAMERAS}
    source = _capture(poses, tmp_path)
    pose_only = replace(source, images_bgr={})
    observation = _admit(
        pose_only, mode, tmp_path, SelectorStub(mode.key_object))
    bundle = write_key_pose_artifacts(
        pose_only, observation, tmp_path / "pose_only")
    assert verify_key_capture_artifacts(bundle)["schema"] == (
        "precision_insertion_key_pose_evidence_v2")
    assert not (bundle / "images").exists()

    image = np.full((24, 32, 3), 11, dtype=np.uint8)
    visual = RawCameraCapture(
        capture_id="visual_001", request_id=52,
        images_bgr={camera: image.copy() for camera in CAMERAS},
        frame_ids={"cam_a": 31, "cam_b": 32},
        acquisition_metadata={
            "request_id": 52, "source": "camera_acquisition",
            "frames": {
                camera: {
                    "frame_id": fid, "image_sha256": image_sha256(image),
                    "timestamp_s": 101.0 + index * .005,
                    "max_error_s": .001,
                    "timestamp_method": "hardware_exposure",
                    "clock_domain": "unix_utc",
                }
                for index, (camera, fid) in enumerate(
                    (("cam_a", 31), ("cam_b", 32)))}})
    write_initial_visual_capture(bundle, visual)
    visual_root, visual_record = initial_visual_source(bundle)
    assert visual_root == bundle / "initial_tabletop"
    assert visual_record["pose_frame_evidence"]["cam_a"]["frame_id"] == 21
    assert visual_record["frame_evidence"]["cam_a"]["frame_id"] == 31
    assert visual_record["frame_evidence"]["cam_a"]["timestamp_s"] == 101.0
    with pytest.raises(ValueError, match="new request"):
        write_initial_visual_capture(
            bundle, replace(visual, request_id=51))


def test_roi_pose_inputs_reuse_stock_selector_without_mixing_views(tmp_path):
    mode = select_mode("square", 1.5)
    capture = _capture({serial: np.eye(4) for serial in CAMERAS}, tmp_path)
    method = "same_session_registered_roi_sam3_foundpose"
    for serial in CAMERAS:
        capture.masks[serial]["perception_method"] = method
        capture.poses[serial]["perception_method"] = method
    selector = SelectorStub(mode.key_object)
    admitted = _admit(capture, mode, tmp_path, selector)
    assert selector.calls == 1
    assert admitted.selection["perception_input"] == method

    capture.poses["cam_b"].pop("perception_method")
    selector = SelectorStub(mode.key_object)
    with pytest.raises(ValueError, match="mix incompatible perception producers"):
        _admit(capture, mode, tmp_path, selector)
    assert selector.calls == 0


def test_tabletop_key_uses_stock_iou_ranking_and_rejects_invalid_score(tmp_path):
    mode = select_mode("square", 1.5)
    poses = {serial: np.eye(4) for serial in CAMERAS}
    capture = _capture(poses, tmp_path)
    selector = SelectorStub(mode.key_object)
    selector.refine_from_payloads = lambda *_args, **_kwargs: (
        np.eye(4), {"best_serial": "cam_a", "best_iou": 0.2,
                    "sil_loss": 0.0001})
    admitted = _admit(capture, mode, tmp_path, selector)
    assert admitted.selection["best_iou"] == 0.2
    assert admitted.selection["minimum_refinement_iou_gate_applied"] is False
    selector.refine_from_payloads = lambda *_args, **_kwargs: (
        np.eye(4), {"best_serial": "cam_a", "best_iou": None,
                    "sil_loss": 0.0001})
    with pytest.raises(ValueError, match="invalid score"):
        _admit(capture, mode, tmp_path, selector)


def test_tabletop_cylinder_uses_stock_iou_ranking_without_extra_floor(
    tmp_path, monkeypatch,
):
    mode = select_mode("cylinder", 20)
    monkeypatch.setattr("precision_insertion.key_perception._cylinder_symmetry",
                        lambda *_: (np.zeros(3), np.array([0., 0., 1.])))
    capture = _capture({serial: np.eye(4) for serial in CAMERAS}, tmp_path)
    selector = SelectorStub(mode.key_object)
    selector.refine_from_payloads = lambda *_args, **_kwargs: (
        np.eye(4), {"best_serial": "cam_a", "best_iou": 0.2,
                    "sil_loss": 0.0001})
    admitted = _admit(capture, mode, tmp_path, selector)
    assert admitted.selection["stock_initial_iou"] == 0.2
    assert 0 <= admitted.selection["best_iou"] <= 1
    assert admitted.selection["minimum_refinement_iou_gate_applied"] is False
    selector.refine_from_payloads = lambda *_args, **_kwargs: (
        np.eye(4), {"best_serial": "cam_a", "best_iou": None,
                    "sil_loss": 0.0001})
    with pytest.raises(ValueError, match="invalid score"):
        _admit(capture, mode, tmp_path, selector)


def test_rejects_mismatched_pixels_or_disagreeing_square_key_pose(tmp_path):
    mode = select_mode("square", 1.5)
    poses = {serial: np.eye(4) for serial in CAMERAS}
    capture = _capture(poses, tmp_path)
    capture.frame_evidence["cam_b"]["image_sha256"] = "0" * 64
    selector = SelectorStub(mode.key_object)
    with pytest.raises(ValueError, match="image digest mismatch"):
        _admit(capture, mode, tmp_path, selector)
    assert selector.calls == 0

    capture = _capture(poses, tmp_path)
    capture.poses["cam_b"]["pose_world"] = np.eye(4)
    capture.poses["cam_b"]["pose_world"][0, 3] = 0.005
    with pytest.raises(ValueError, match="multiview FoundPose estimates disagree"):
        _admit(capture, mode, tmp_path, selector)
    assert selector.calls == 0


def test_cylinder_identical_end_flip_is_one_physical_pose(tmp_path):
    mode = select_mode("cylinder", 20)
    info = (tmp_path / "object_processing" / mode.key_object /
            "processed_data" / "info")
    info.mkdir(parents=True)
    (info / "symmetry.json").write_text(json.dumps({
        "type": "Dinf", "center": [0, 0, 0.04],
        "axes": [{"fold": "inf", "axis": [0, 0, 1]},
                 {"fold": 2, "axis": [1, 0, 0]}],
    }), encoding="utf-8")
    first = np.eye(4)
    flipped = np.eye(4)
    flipped[:3, :3] = np.diag([1, -1, -1])
    flipped[2, 3] = 0.08
    capture = _capture({"cam_a": first, "cam_b": flipped}, tmp_path)
    result = _admit(capture, mode, tmp_path, SelectorStub(mode.key_object))
    assert result.consistency["cylinder_symmetry_quotient"] is True
    assert result.consistency["max_center_residual_mm"] == pytest.approx(0.0)
    assert result.consistency["max_angle_residual_deg"] == pytest.approx(0.0)


def test_cylinder_tabletop_uses_stock_refinement_with_disagreeing_raw_poses(
        tmp_path):
    mode = select_mode("cylinder", 20)
    info = (tmp_path / "object_processing" / mode.key_object /
            "processed_data" / "info")
    info.mkdir(parents=True)
    (info / "symmetry.json").write_text(json.dumps({
        "type": "Dinf", "center": [0, 0, 0.04],
        "axes": [{"fold": "inf", "axis": [0, 0, 1]},
                 {"fold": 2, "axis": [1, 0, 0]}],
    }), encoding="utf-8")
    first = np.eye(4)
    outlier = np.eye(4)
    outlier[0, 3] = 0.1
    selector = SelectorStub(mode.key_object)
    result = _admit(_capture({"cam_a": first, "cam_b": outlier},
                             tmp_path), mode, tmp_path, selector)
    assert selector.calls == 1
    assert result.selected_camera_id == "cam_a"
    assert result.consistency["raw_foundpose_gate_applied"] is False
    assert result.consistency["max_center_residual_mm"] > 90


def test_fixed_socket_projection_rejects_key_mask_on_socket(tmp_path):
    mode = select_mode("square", 1.5)
    poses = {serial: np.eye(4) for serial in CAMERAS}
    capture = _capture(poses, tmp_path)
    with pytest.raises(ValueError, match="fixed-socket mask exclusion"):
        _admit(capture, mode, tmp_path, SelectorStub(mode.key_object),
               socket_x=0.0)


def test_held_key_can_overlap_socket_only_with_fresh_wrist_prior_and_iou(tmp_path):
    mode = select_mode("square", 1.5)
    pose = np.eye(4)
    capture = _capture({serial: pose for serial in CAMERAS}, tmp_path)
    common = dict(
        capture=capture, init_orchestrator=SelectorStub(mode.key_object),
        mode=mode, shared_root=tmp_path,
        calibration=_session(tmp_path, mode, socket_x=0.0),
        calibrated_camera_ids=set(CAMERAS),
        view_limits=SocketViewLimits(50, 0.5, 10, 2, 0.02),
        maximum_multiview_center_error_mm=2.0,
        maximum_multiview_angle_error_deg=5.0,
        held_pose_prior_world=pose,
        held_pose_prior_timestamp_s=100.002,
        held_pose_prior_source="measured_wrist_plus_observed_held_relation",
        maximum_held_prior_center_error_mm=2.0,
        maximum_held_prior_angle_error_deg=5.0,
        maximum_held_prior_time_skew_s=0.01,
        minimum_held_refinement_iou=0.5)
    admitted = admit_held_key_capture(**common)
    assert admitted.phase == "held_preinsert"
    assert admitted.consistency["socket_exclusion"] is None
    bundle = write_key_capture_artifacts(
        capture, admitted, tmp_path / "held_evidence")
    assert verify_key_capture_artifacts(bundle)["robot_ready"] is False
    calibrated = admit_held_key_capture(**{
        **common,
        "held_pose_prior_source":
            "measured_wrist_plus_bounded_held_relation"})
    calibrated_bundle = write_key_capture_artifacts(
        capture, calibrated, tmp_path / "bounded_held_evidence")
    assert (verify_key_capture_artifacts(calibrated_bundle)["robot_ready"]
            is False)
    with pytest.raises(ValueError, match="motion prior is stale"):
        admit_held_key_capture(**{
            **common, "held_pose_prior_timestamp_s": 99.0})
    with pytest.raises(ValueError, match="wrist pose-prior gate"):
        far_pose = pose.copy()
        far_pose[0, 3] = 0.01
        admit_held_key_capture(**{
            **common, "held_pose_prior_world": far_pose})
    with pytest.raises(ValueError, match="IoU is below"):
        admit_held_key_capture(**{
            **common, "minimum_held_refinement_iou": 0.9})


def test_first_postlift_prior_is_distinct_from_observed_preinsert_prior(tmp_path):
    mode = select_mode("square", 1.5)
    pose = np.eye(4)
    capture = _capture({serial: pose for serial in CAMERAS}, tmp_path)
    common = dict(
        capture=capture, init_orchestrator=SelectorStub(mode.key_object),
        mode=mode, shared_root=tmp_path,
        calibration=_session(tmp_path, mode, socket_x=0.0),
        calibrated_camera_ids=set(CAMERAS),
        view_limits=SocketViewLimits(50, 0.5, 10, 2, 0.02),
        maximum_multiview_center_error_mm=2.0,
        maximum_multiview_angle_error_deg=5.0,
        candidate_pose_prior_world=pose,
        measured_wrist_timestamp_s=100.002,
        maximum_candidate_prior_center_error_mm=20.0,
        maximum_candidate_prior_angle_error_deg=30.0,
        maximum_prior_time_skew_s=0.01,
        minimum_refinement_iou=0.5)
    admitted = admit_postlift_key_capture(**common)
    assert admitted.phase == "held_postlift"
    assert admitted.consistency["held_pose_prior"]["source"] == (
        "measured_wrist_plus_candidate_grasp")
    bundle = write_key_capture_artifacts(
        capture, admitted, tmp_path / "postlift_evidence")
    assert verify_key_capture_artifacts(bundle)["robot_ready"] is False
    with pytest.raises(ValueError, match="held relation"):
        admit_held_key_capture(
            capture=capture, init_orchestrator=SelectorStub(mode.key_object),
            mode=mode, shared_root=tmp_path,
            calibration=_session(tmp_path, mode, socket_x=0.0),
            calibrated_camera_ids=set(CAMERAS),
            view_limits=SocketViewLimits(50, 0.5, 10, 2, 0.02),
            maximum_multiview_center_error_mm=2.0,
            maximum_multiview_angle_error_deg=5.0,
            held_pose_prior_world=pose,
            held_pose_prior_timestamp_s=100.002,
            held_pose_prior_source="measured_wrist_plus_candidate_grasp",
            maximum_held_prior_center_error_mm=20.0,
            maximum_held_prior_angle_error_deg=30.0,
            maximum_held_prior_time_skew_s=0.01,
            minimum_held_refinement_iou=0.5)


def test_key_rejects_camera_recalibration_after_socket_freeze(tmp_path):
    mode = select_mode("square", 1.5)
    capture = _capture({serial: np.eye(4) for serial in CAMERAS}, tmp_path)
    session = _session(tmp_path, mode)
    selector = SelectorStub(mode.key_object)
    selector.intrinsics_undist = dict(selector.intrinsics_undist)
    selector.intrinsics_undist["cam_a"] = (
        selector.intrinsics_undist["cam_a"].copy())
    selector.intrinsics_undist["cam_a"][0, 0] += 1.0
    with pytest.raises(ValueError, match="live camera calibration changed"):
        admit_key_capture(
            capture=capture, init_orchestrator=selector, mode=mode,
            shared_root=tmp_path, calibration=session,
            calibrated_camera_ids=set(CAMERAS),
            view_limits=SocketViewLimits(50, 0.5, 10, 2, 0.02),
            maximum_multiview_center_error_mm=2.0,
            maximum_multiview_angle_error_deg=5.0,
            maximum_socket_mask_overlap_fraction=0.1,
            socket_projection_dilation_px=0,
            minimum_refinement_iou=0.5)
