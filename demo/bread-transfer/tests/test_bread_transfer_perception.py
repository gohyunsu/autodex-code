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


def test_mask_centroid_translation_reanchors_foundpose_candidates(tmp_path: Path):
    import trimesh

    mesh = trimesh.creation.box(extents=[0.1, 0.02, 0.13])
    mesh_path = tmp_path / "bread.obj"
    mesh.export(mesh_path)
    K = np.asarray([[100.0, 0.0, 50.0],
                    [0.0, 100.0, 50.0],
                    [0.0, 0.0, 1.0]])
    center = np.asarray([0.0, 0.0, 1.0])
    camera_origins = {
        "a": np.asarray([0.0, 0.0, 0.0]),
        "b": np.asarray([0.1, 0.0, 0.0]),
        "c": np.asarray([0.0, 0.1, 0.0]),
    }
    masks, poses, extrinsics = {}, {}, {}
    for serial, origin in camera_origins.items():
        camera_from_world = np.eye(4)
        camera_from_world[:3, 3] = -origin
        point_camera = camera_from_world @ np.r_[center, 1.0]
        pixel = K @ point_camera[:3]
        pixel = np.rint(pixel[:2] / pixel[2]).astype(int)
        mask = np.zeros((101, 101), dtype=bool)
        mask[pixel[1], pixel[0]] = True
        masks[serial] = {"mask": mask}
        candidate = np.eye(4)
        candidate[:3, 3] = [9.0, 8.0, 7.0]
        poses[serial] = {"ok": True, "pose_world": candidate}
        extrinsics[serial] = camera_from_world
    from precision_insertion.session_bootstrap import SocketCaptureInput
    capture = SocketCaptureInput(
        capture_id="test", request_id=1, prompt="bread", images_bgr={},
        masks=masks, poses=poses, frame_timestamps_s={},
        frame_timestamp_source="test", frame_evidence={})
    admission = SimpleNamespace(observations=tuple(
        SimpleNamespace(camera_id=serial) for serial in camera_origins))
    corrected, record = perception.reanchor_candidates_from_mask_centroids(
        capture=capture, admission=admission,
        intrinsics_undist={serial: K for serial in camera_origins},
        extrinsics_camera_world=extrinsics, raw_mesh=mesh_path)
    for payload in corrected.poses.values():
        np.testing.assert_allclose(payload["pose_world"][:3, 3], center, atol=1e-8)
    assert record["method"] == "robust_multiview_mask_centroid_translation"
    assert record["table_or_support_constraint"] is False
    assert record["ray_residual_rms_m"] < 1e-10


def test_mask_centroid_translation_softly_suppresses_wrong_instance_view(
        tmp_path: Path):
    import trimesh

    mesh = trimesh.creation.box(extents=[0.05, 0.08, 0.035])
    mesh_path = tmp_path / "holder.obj"
    mesh.export(mesh_path)
    K = np.asarray([[200.0, 0.0, 100.0],
                    [0.0, 200.0, 100.0],
                    [0.0, 0.0, 1.0]])
    target = np.asarray([0.0, 0.0, 1.0])
    wrong = np.asarray([0.20, 0.0, 1.0])
    camera_origins = {
        "a": np.asarray([-0.15, 0.0, 0.0]),
        "b": np.asarray([0.15, 0.0, 0.0]),
        "c": np.asarray([0.0, -0.15, 0.0]),
        "wrong": np.asarray([0.0, 0.15, 0.0]),
    }
    masks, poses, extrinsics = {}, {}, {}
    for serial, origin in camera_origins.items():
        camera_from_world = np.eye(4)
        camera_from_world[:3, 3] = -origin
        point = wrong if serial == "wrong" else target
        point_camera = camera_from_world @ np.r_[point, 1.0]
        pixel = K @ point_camera[:3]
        pixel = np.rint(pixel[:2] / pixel[2]).astype(int)
        mask = np.zeros((201, 201), dtype=bool)
        mask[pixel[1], pixel[0]] = True
        masks[serial] = {"mask": mask}
        poses[serial] = {"ok": True, "pose_world": np.eye(4)}
        extrinsics[serial] = camera_from_world
    from precision_insertion.session_bootstrap import SocketCaptureInput
    capture = SocketCaptureInput(
        capture_id="test", request_id=1, prompt="empty holder",
        images_bgr={}, masks=masks, poses=poses, frame_timestamps_s={},
        frame_timestamp_source="test", frame_evidence={})
    admission = SimpleNamespace(observations=tuple(
        SimpleNamespace(camera_id=serial) for serial in camera_origins))
    corrected, record = perception.reanchor_candidates_from_mask_centroids(
        capture=capture, admission=admission,
        intrinsics_undist={serial: K for serial in camera_origins},
        extrinsics_camera_world=extrinsics, raw_mesh=mesh_path)
    centroid = np.asarray(mesh.centroid)
    recovered = corrected.poses["a"]["pose_world"][:3, 3] + centroid
    np.testing.assert_allclose(recovered, target, atol=2e-3)
    assert record["ray_weight"]["wrong"] < 0.01
    assert record["failure_gate"] is False
