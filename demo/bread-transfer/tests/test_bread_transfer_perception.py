from pathlib import Path
from types import SimpleNamespace

import numpy as np

import bread_transfer.perception as perception


class _Orchestrator:
    def __init__(self):
        self.obj_name = "other"
        self.calls = []

    def init_object(self, **kwargs):
        self.calls.append(kwargs)
        self.obj_name = kwargs["obj_name"]


def test_rigid_object_capture_switches_matching_foundpose_identity(
        monkeypatch, tmp_path: Path):
    mesh = tmp_path / "bread.obj"
    mesh.write_text("v 0 0 0\n")
    assets = tmp_path / "foundpose"
    repre = assets / "object_repre/v1/bread/1/repre.pth"
    repre.parent.mkdir(parents=True)
    repre.write_bytes(b"repre")
    orch = _Orchestrator()
    prepared = []
    monkeypatch.setattr(
        "precision_insertion.silhouette_compat.prepare_precision_silhouette",
        lambda **kwargs: prepared.append(kwargs))
    monkeypatch.setattr(perception, "collect_socket_capture", lambda **kwargs:
        SimpleNamespace(
            capture_id=kwargs["capture_id"], request_id=7,
            masks={"cam": np.ones((2, 2), bool)}, poses={"cam": np.eye(4)},
            frame_timestamps_s={"cam": 1.0},
            frame_timestamp_source="camera", capture_dir=tmp_path / "capture"))
    monkeypatch.setattr(perception, "admit_socket_capture", lambda **_kwargs:
                        SimpleNamespace())
    refinement_calls = []

    def refine(**kwargs):
        refinement_calls.append(kwargs)
        return SimpleNamespace(
            pose_world=np.eye(4), selected_camera_id="cam",
            accepted_camera_ids=("cam",), per_view_iou={"cam": .9})

    monkeypatch.setattr(perception, "refine_socket_capture", refine)
    out = perception.collect_and_refine_rigid_object(
        role="bread", object_name="bread", prompt="rigid bread",
        raw_mesh=mesh, foundpose_assets_root=assets,
        init_orchestrator=orch,
        intrinsics_full={"cam": {}}, extrinsics_full={"cam": np.eye(4)},
        image_hw=(2, 2), robot_from_world=np.eye(4),
        capture_id="bread_000", capture_root=tmp_path,
        calibrated_camera_ids={"cam"},
        acquisition_metadata_for_request=lambda _request: {},
        view_limits=SimpleNamespace(), timeout_s=1,
        image_write_timeout_s=1, minimum_refined_iou=.5)
    assert prepared[0]["object_name"] == "bread"
    assert orch.calls[0]["assets_root"] == str(assets.resolve())
    assert orch.calls[0]["load_silhouette"] is False
    assert out.object_name == "bread"
    assert out.pose_world.shape == (4, 4)
    np.testing.assert_allclose(out.pose_robot, out.pose_world)
    assert out.source_capture_dir == tmp_path / "bread_000_request_7"
    assert refinement_calls[0]["perception_mode"] == "ignore_sil_loss"
    assert refinement_calls[0]["minimum_refined_iou"] == 0.5
