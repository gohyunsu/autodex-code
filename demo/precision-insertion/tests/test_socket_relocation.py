import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


_PATH = Path(__file__).parents[1] / "plan_socket_relocation.py"
_SPEC = importlib.util.spec_from_file_location("plan_socket_relocation", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _pose(xyz, rotvec=(0.0, 0.0, 0.0)):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    pose[:3, 3] = xyz
    return pose


def test_placement_wrist_preserves_socket_to_wrist_relation():
    current = _pose([0.57, 0.05, 0.06], [0.01, -0.02, 0.3])
    target = _pose([0.55, -0.08, 0.06], [-0.01, 0.01, -0.2])
    wrist = _pose([0.68, 0.05, 0.10], [0.5, -0.3, 0.1])
    placed_wrist = _MODULE._placement_wrist(current, target, wrist)
    np.testing.assert_allclose(
        np.linalg.inv(placed_wrist) @ target,
        np.linalg.inv(wrist) @ current,
        atol=1e-10)


def test_socket_candidates_are_top_down_proper_frames():
    socket = _pose([0.56, 0.04, 0.063])
    normal = np.asarray([0.0, 0.0, 1.0])
    wrists, pregrasp, grasp, scene_info, openpose = (
        _MODULE._socket_grasp_candidates(socket, normal))
    assert wrists.shape == (24, 4, 4)
    assert pregrasp.shape == grasp.shape == (24, 1)
    assert len(scene_info) == len(openpose) == 24
    np.testing.assert_allclose(
        np.linalg.det(wrists[:, :3, :3]), 1.0, atol=1e-10)
    np.testing.assert_allclose(
        wrists[:, :3, 2], np.repeat((-normal)[None], 24, axis=0),
        atol=1e-10)
    for group, height_mm in enumerate((50, 52, 55)):
        center = (
            socket[:3, :3] @ np.asarray([0.0, 0.0, height_mm / 1000.0]) +
            socket[:3, 3])
        np.testing.assert_allclose(
            wrists[group * 8:(group + 1) * 8, :3, 3] - center,
            np.repeat((normal * 0.125)[None], 8, axis=0), atol=1e-10)
    np.testing.assert_allclose(pregrasp, 0.0)
    np.testing.assert_allclose(grasp, 0.32)


def test_support_alignment_places_lowest_tilted_vertex_on_table(tmp_path):
    mesh_path = tmp_path / "socket.obj"
    mesh_path.write_text(
        "v -0.06 -0.06 0.0\n"
        "v 0.06 -0.06 0.0\n"
        "v 0.06 0.06 0.0\n"
        "v -0.06 0.06 0.0\n"
        "v 0.0 0.0 0.055\n"
        "f 1 2 5\n"
        "f 2 3 5\n"
        "f 3 4 5\n"
        "f 4 1 5\n")
    pose = _pose([0.55, -0.08, 0.0629], [0.0, 0.02, 0.0])
    payload = {
        "socket_collision_mesh": str(mesh_path),
        "collision_scene": {"cuboid": {"table": {
            "dims": [2.0, 3.0, 0.2],
            "pose": [1.1, 0.0, -0.03664, 1.0, 0.0, 0.0, 0.0],
        }}},
    }
    aligned = _MODULE._support_aligned_socket_pose(pose, payload)
    vertices = np.asarray([
        [-0.06, -0.06, 0.0], [0.06, -0.06, 0.0],
        [0.06, 0.06, 0.0], [-0.06, 0.06, 0.0], [0.0, 0.0, 0.055],
    ])
    transformed = vertices @ aligned[:3, :3].T + aligned[:3, 3]
    np.testing.assert_allclose(transformed[:, 2].min(), 0.06336, atol=1e-10)
    np.testing.assert_allclose(aligned[:2, 3], pose[:2, 3], atol=0.0)
    np.testing.assert_allclose(aligned[:3, :3], pose[:3, :3], atol=0.0)


def test_release_bias_shifts_command_but_keeps_held_relation_centered():
    current = _pose([0.57, 0.05, 0.063], [0.01, -0.02, 0.3])
    target = _pose([0.55, -0.08, 0.064], [-0.01, 0.01, -0.2])
    wrist = _pose([0.57, 0.05, 0.19], [0.5, -0.3, 0.1])
    held, placement, commanded = _MODULE._release_bias_relations(
        current, target, wrist, 0.0218)
    np.testing.assert_allclose(held, current, atol=0.0)
    np.testing.assert_allclose(
        commanded, placement @ np.linalg.inv(wrist) @ current, atol=1e-10)
    np.testing.assert_allclose(
        commanded[:3, 3] - target[:3, 3], placement[:3, 0] * 0.0218,
        atol=1e-10)
    simulated_actual = commanded.copy()
    simulated_actual[:3, 3] -= placement[:3, 0] * 0.0218
    np.testing.assert_allclose(simulated_actual, target, atol=1e-10)


def test_select_grasp_candidate_binds_release_bias_to_one_axis():
    candidates = _MODULE._socket_grasp_candidates(
        _pose([0.56, 0.04, 0.063]), np.asarray([0.0, 0.0, 1.0]))
    selected = _MODULE._select_grasp_candidate(
        candidates, height_mm=55, variant=7)
    wrists, pregrasp, grasp, scene_info, openpose = selected
    assert wrists.shape == (1, 4, 4)
    assert pregrasp.shape == grasp.shape == (1, 1)
    assert scene_info == [("socket_relocation", "top_h55mm", "007")]
    assert len(openpose) == 1
    np.testing.assert_allclose(wrists[0], candidates[0][23])


def test_select_grasp_candidate_requires_complete_identity():
    candidates = _MODULE._socket_grasp_candidates(
        _pose([0.56, 0.04, 0.063]), np.asarray([0.0, 0.0, 1.0]))
    import pytest
    with pytest.raises(ValueError, match="specified together"):
        _MODULE._select_grasp_candidate(
            candidates, height_mm=55, variant=None)


def test_load_held_recovery_plan_round_trip(tmp_path):
    path = tmp_path / "plan.npz"
    wrist = _pose([0.5, 0.1, 0.2])
    np.savez(
        path, wrist_se3=wrist,
        pregrasp=np.asarray([0.0]), grasp=np.asarray([0.32]))
    plan = _MODULE._load_held_recovery_plan(path)
    assert plan.success
    np.testing.assert_allclose(plan.wrist_se3, wrist)
    np.testing.assert_allclose(plan.pregrasp_pose, [0.0])
    np.testing.assert_allclose(plan.grasp_pose, [0.32])


def test_raised_release_target_uses_table_normal_and_20mm_default():
    target = _pose([0.55, -0.08, 0.064])
    normal = np.asarray([0.01, -0.02, 0.999])
    raised = _MODULE._raised_release_target(
        target, normal, _MODULE.DEFAULT_RELEASE_HEIGHT_M)
    np.testing.assert_allclose(
        raised[:3, 3] - target[:3, 3],
        normal / np.linalg.norm(normal) * 0.020,
        atol=1e-12)
    np.testing.assert_allclose(raised[:3, :3], target[:3, :3])
