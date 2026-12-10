"""Offline tests for fixture and v8 axial-symmetry contracts."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion.geometry import freeze_fixture_pose, validate_se3  # noqa: E402
from precision_insertion.calibration import SessionCalibration  # noqa: E402
from precision_insertion.config import select_mode  # noqa: E402
from precision_insertion.symmetry import (  # noqa: E402
    load_axial_symmetry, snap_axisymmetric_tabletop_pose,
)
from precision_insertion.world import (  # noqa: E402
    add_fixed_mesh_fixtures, build_trial_scene_from_session,
)
from autodex.utils.conversion import se32cart  # noqa: E402
from autodex.utils.tabletop_geometry import table_cuboid  # noqa: E402


def _pose(*, x_mm=0.0, yaw_deg=0.0, tilt_deg=0.0):
    yaw = np.radians(yaw_deg)
    tilt = np.radians(tilt_deg)
    cy, sy, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    result = np.eye(4)
    result[:3, :3] = (
        np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        @ np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    )
    result[0, 3] = x_mm / 1000.0
    return result


def _object(tmp_path, *, name="key", kind="Dinf", tabletop=None):
    info = tmp_path / name / "processed_data" / "info"
    poses = info / "tabletop"
    poses.mkdir(parents=True)
    data = {"type": kind, "center": [0, 0, .04],
            "axes": [{"axis": [0, 0, 1], "fold": "inf"}]}
    if kind == "Dinf":
        data["axes"].append({"axis": [1, 0, 0], "fold": 2})
    (info / "symmetry.json").write_text(json.dumps(data), encoding="utf-8")
    np.save(poses / "000.npy", np.eye(4) if tabletop is None else tabletop)
    return name


def test_fixture_medoid_is_observed_and_repeatable():
    poses = [_pose(x_mm=0.0), _pose(x_mm=0.4), _pose(x_mm=0.8)]
    selected, report = freeze_fixture_pose(
        poses, translation_limit_mm=1.0, angle_limit_deg=1.0)
    np.testing.assert_allclose(selected, poses[1])
    assert report["selected_index"] == 1
    assert report["accepted"] is True


def test_single_fixture_pose_is_selected_without_claiming_repeatability():
    observed = _pose(x_mm=12.0, tilt_deg=3.0)
    selected, report = freeze_fixture_pose(
        [observed], continuous_axis_local=[0, 0, 1],
        translation_limit_mm=1.0, angle_limit_deg=1.0)
    np.testing.assert_allclose(selected, observed)
    assert report["method"] == "observed_axisymmetric_se3_single"
    assert report["sample_count"] == 1
    assert report["repeatability_checked"] is False
    with pytest.raises(ValueError, match="at least one"):
        freeze_fixture_pose([], translation_limit_mm=1.0, angle_limit_deg=1.0)


def test_fixture_rejects_outlier_and_invalid_transform():
    with pytest.raises(ValueError, match="not repeatable"):
        freeze_fixture_pose(
            [_pose(), _pose(x_mm=0.2), _pose(x_mm=4.0)],
            translation_limit_mm=1.0, angle_limit_deg=1.0)
    invalid = np.eye(4)
    invalid[0, 0] = 2.0
    with pytest.raises(ValueError, match="orthonormal"):
        validate_se3(invalid)


def test_round_socket_ignores_yaw_but_rejects_axis_tilt():
    selected, report = freeze_fixture_pose(
        [_pose(yaw_deg=0), _pose(x_mm=0.2, yaw_deg=93),
         _pose(x_mm=0.4, yaw_deg=-151)],
        continuous_axis_local=[0, 0, 1],
        translation_limit_mm=1.0, angle_limit_deg=1.0)
    assert report["method"] == "observed_axisymmetric_se3_medoid"
    assert report["max_angle_residual_deg"] == pytest.approx(0.0)
    assert selected.shape == (4, 4)
    with pytest.raises(ValueError, match="not repeatable"):
        freeze_fixture_pose(
            [_pose(), _pose(tilt_deg=0.2), _pose(tilt_deg=4.0)],
            continuous_axis_local=[0, 0, 1],
            translation_limit_mm=1.0, angle_limit_deg=1.0)


def test_dinf_key_can_exchange_identical_ends(tmp_path):
    end_down = np.eye(4)
    end_down[:3, :3] = np.diag([1.0, -1.0, -1.0])
    end_down[2, 3] = .08
    name = _object(tmp_path, tabletop=end_down)
    result = snap_axisymmetric_tabletop_pose(
        np.eye(4), object_root=tmp_path, object_name=name)
    np.testing.assert_allclose(result[:3, 2], [0, 0, -1])
    np.testing.assert_allclose(result[:3, 3], [0, 0, .08])
    np.testing.assert_allclose(result @ [0, 0, .04, 1],
                               [0, 0, .04, 1])
    assert load_axial_symmetry(tmp_path, name).end_exchange is True


@pytest.mark.parametrize("stem,tabletop", [
    ("000", np.array([[1., 0., 0., 0.], [0., -1., 0., 0.],
                      [0., 0., -1., .08], [0., 0., 0., 1.]])),
    ("001", np.array([[0., 0., 1., 0.], [0., 1., 0., 0.],
                      [-1., 0., 0., .015], [0., 0., 0., 1.]])),
])
def test_dinf_v8_pose_is_invariant_to_yaw_and_end_exchange(
        tmp_path, stem, tabletop):
    name = _object(tmp_path, tabletop=tabletop)
    center = np.array([0., 0., .04])
    physical_center = tabletop[:3, :3] @ center + tabletop[:3, 3]
    for degrees in (0., 57., 173.):
        yaw = np.radians(degrees)
        c, s = np.cos(yaw), np.sin(yaw)
        axial = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        for flip in (np.eye(3), np.diag([1., -1., -1.])):
            equivalent = tabletop.copy()
            equivalent[:3, :3] = tabletop[:3, :3] @ axial @ flip
            equivalent[:3, 3] = physical_center - equivalent[:3, :3] @ center
            result = snap_axisymmetric_tabletop_pose(
                equivalent, object_root=tmp_path, object_name=name)
            np.testing.assert_allclose(
                result[:3, :3] @ center + result[:3, 3], physical_center,
                atol=1e-9)
            np.testing.assert_allclose(
                result[:3, :3] @ [0., 0., 1.],
                tabletop[:3, :3] @ [0., 0., 1.], atol=1e-9)


@pytest.mark.parametrize("kind,flip", [
    ("Cinf", np.eye(3)),
    ("Dinf", np.diag([1., -1., -1.])),
])
def test_tabletop_axis_snap_preserves_observed_cad_center_with_tilt(
        tmp_path, kind, flip):
    tabletop = _pose(tilt_deg=90.)
    name = _object(tmp_path, kind=kind, tabletop=tabletop)
    center = np.array([0., 0., .04])
    observed = tabletop.copy()
    observed[:3, :3] = _pose(yaw_deg=25., tilt_deg=7.)[:3, :3] @ (
        tabletop[:3, :3] @ flip)
    observed[:3, 3] = [.35, -.12, .057]
    physical_center = observed[:3, :3] @ center + observed[:3, 3]
    snapped = snap_axisymmetric_tabletop_pose(
        observed, object_root=tmp_path, object_name=name,
        max_axis_error_deg=20.)
    np.testing.assert_allclose(
        snapped[:3, :3] @ center + snapped[:3, 3],
        physical_center, atol=1e-12)
    assert np.linalg.norm(snapped[:3, 3] - observed[:3, 3]) > .001


def test_cinf_socket_cannot_flip_open_and_closed_ends(tmp_path):
    name = _object(tmp_path, kind="Cinf")
    upside_down = _pose()
    upside_down[:3, :3] = np.diag([1.0, -1.0, -1.0])
    with pytest.raises(ValueError, match="does not match"):
        snap_axisymmetric_tabletop_pose(
            upside_down, object_root=tmp_path, object_name=name)


def test_fixed_fixture_addition_is_copy_and_rejects_shadowing(tmp_path):
    mesh = tmp_path / "socket.obj"
    mesh.write_text("v 0 0 0\n", encoding="utf-8")
    original = {"mesh": {"target": {"pose": [0] * 7,
                                       "file_path": "key.obj"}}}
    added = add_fixed_mesh_fixtures(original, {
        "fixture_socket": {"pose_robot": _pose(), "collision_mesh": mesh}
    })
    assert "fixture_socket" not in original["mesh"]
    assert added["mesh"]["fixture_socket"]["file_path"] == str(mesh)
    with pytest.raises(ValueError, match="invalid fixed fixture"):
        add_fixed_mesh_fixtures(original, {
            "target": {"pose_robot": _pose(), "collision_mesh": mesh}
        })


def _session(tmp_path, mode):
    mesh = (tmp_path / "object_processing" / mode.socket_object /
            "processed_data" / "mesh" / "static_collision.obj")
    mesh.parent.mkdir(parents=True)
    mesh.write_text("v 0 0 0\n", encoding="utf-8")
    frozen = _pose(x_mm=12)
    board = {
        "source": "configured_table_surface",
        "table_surface_z_m": 0.043,
        "plane_point_robot_m": [0.0, 0.0, 0.043],
        "normal_robot": [0.0, 0.0, 1.0],
    }
    fixed = add_fixed_mesh_fixtures(
        {"mesh": {}, "cuboid": {"table": table_cuboid(board)}},
        {"fixture_socket": {"pose_robot": frozen, "collision_mesh": mesh}})
    record = {
        "mode": {"family": mode.family, "gap_mm": mode.gap_mm,
                 "key_object": mode.key_object,
                 "socket_object": mode.socket_object},
        "c2r": np.eye(4).tolist(),
        "socket_pose_robot": frozen.tolist(),
        "socket_collision_mesh": str(mesh),
        "socket_collision_mesh_sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(),
    }
    return SessionCalibration(board, frozen, {}, fixed, record), mesh


def test_trial_scene_reuses_frozen_table_and_socket_but_refreshes_key(
    tmp_path, monkeypatch,
):
    mode = select_mode("square", 1.5)
    session, _ = _session(tmp_path, mode)
    original = json.loads(json.dumps(session.collision_scene))
    seen = []

    def make_scene(pose_world, c2r, obj_name, *, obj_root, tabletop_geometry):
        seen.append((pose_world.copy(), obj_name, obj_root, tabletop_geometry))
        return {"mesh": {"target": {"pose": se32cart(pose_world).tolist(),
                                    "file_path": "fresh_key.obj"}},
                "cuboid": {"table": table_cuboid(tabletop_geometry)}}

    monkeypatch.setattr("src.execution.scene_cfg.pose_world_to_scene_cfg", make_scene)
    first = build_trial_scene_from_session(
        mode=mode, shared_root=tmp_path, calibration=session,
        key_pose_world=_pose(x_mm=100))
    second = build_trial_scene_from_session(
        mode=mode, shared_root=tmp_path, calibration=session,
        key_pose_world=_pose(x_mm=200))
    assert first["mesh"]["target"]["pose"][0] == pytest.approx(0.1)
    assert second["mesh"]["target"]["pose"][0] == pytest.approx(0.2)
    assert first["mesh"]["fixture_socket"] == second["mesh"]["fixture_socket"]
    assert first["cuboid"]["table"] == session.collision_scene["cuboid"]["table"]
    assert session.collision_scene == original
    assert all(row[1] == mode.key_object and
               row[2] == str(tmp_path / "object_processing") and
               row[3] is session.board for row in seen)


def test_cylinder_scene_preserves_observed_center_through_camera_to_robot_snap(
        tmp_path, monkeypatch):
    mode = select_mode("cylinder", 20)
    session, _ = _session(tmp_path, mode)
    _object(tmp_path / "object_processing", name=mode.key_object)
    c2r = np.eye(4)
    c2r[:3, 3] = [.2, -.1, .04]
    session.record["c2r"] = c2r.tolist()
    observed_robot = _pose(tilt_deg=7.)
    observed_robot[:3, 3] = [.4, .1, .05]

    def make_scene(pose_world, transform, _name, *, obj_root,
                   tabletop_geometry):
        assert obj_root == str(tmp_path / "object_processing")
        return {
            "mesh": {"target": {
                "pose": se32cart(np.linalg.inv(transform) @ pose_world).tolist(),
                "file_path": "key.obj"}},
            "cuboid": {"table": table_cuboid(tabletop_geometry)},
        }

    monkeypatch.setattr("src.execution.scene_cfg.pose_world_to_scene_cfg",
                        make_scene)
    scene = build_trial_scene_from_session(
        mode=mode, shared_root=tmp_path, calibration=session,
        key_pose_world=c2r @ observed_robot)
    from autodex.utils.conversion import cart2se3
    snapped = cart2se3(np.asarray(scene["mesh"]["target"]["pose"]))
    center = np.array([0., 0., .04])
    np.testing.assert_allclose(
        snapped[:3, :3] @ center + snapped[:3, 3],
        observed_robot[:3, :3] @ center + observed_robot[:3, 3],
        atol=1e-12)


def test_forced_cylinder_tabletop_class_preserves_physical_center(
        tmp_path, monkeypatch):
    mode = select_mode("cylinder", 20)
    session, _ = _session(tmp_path, mode)
    _object(tmp_path / "object_processing", name=mode.key_object)
    observed = _pose(tilt_deg=90.)
    observed[:3, 3] = [.31, -.08, .09]
    center = np.array([0., 0., .04])
    physical_center = observed[:3, :3] @ center + observed[:3, 3]
    captured = {}

    def make_scene(pose_world, transform, _name, *, obj_root,
                   tabletop_geometry):
        captured["pose_robot"] = np.linalg.inv(transform) @ pose_world
        return {
            "mesh": {"target": {
                "pose": se32cart(captured["pose_robot"]).tolist(),
                "file_path": "key.obj"}},
            "cuboid": {"table": table_cuboid(tabletop_geometry)},
        }

    monkeypatch.setattr("src.execution.scene_cfg.pose_world_to_scene_cfg",
                        make_scene)
    monkeypatch.setenv("PRECISION_KEY_TABLETOP_OVERRIDE", "end_down")
    build_trial_scene_from_session(
        mode=mode, shared_root=tmp_path, calibration=session,
        key_pose_world=observed)
    result = captured["pose_robot"]
    np.testing.assert_allclose(
        result[:3, :3] @ center + result[:3, 3], physical_center,
        atol=1e-12)


def test_cylinder_scene_uses_support_height_when_axis_class_is_wrong(
        tmp_path, monkeypatch):
    """An upright centre must not enter the lying-key reorientation branch."""
    mode = select_mode("cylinder", 20)
    session, _ = _session(tmp_path, mode)
    object_root = tmp_path / "object_processing"
    name = _object(object_root, name=mode.key_object)
    tabletop = (object_root / name / "processed_data" / "info" /
                "tabletop")
    upright = np.eye(4)
    upright[:3, :3] = np.diag([1.0, -1.0, -1.0])
    upright[2, 3] = .08
    lying = np.asarray([[0., 0., 1., 0.], [0., 1., 0., 0.],
                        [-1., 0., 0., .015], [0., 0., 0., 1.]])
    np.save(tabletop / "000.npy", upright)
    np.save(tabletop / "001.npy", lying)

    # FoundPose supplied a horizontal axis, but its physical CAD centre is at
    # the upright support height above the measured table.
    observed = lying.copy()
    center = np.asarray([0., 0., .04])
    expected_center = np.asarray([.52, -.01, .043 + .04])
    observed[:3, 3] = expected_center - observed[:3, :3] @ center
    captured = {}

    def make_scene(pose_world, transform, _name, *, obj_root,
                   tabletop_geometry):
        captured["pose_robot"] = np.linalg.inv(transform) @ pose_world
        return {
            "mesh": {"target": {
                "pose": se32cart(captured["pose_robot"]).tolist(),
                "file_path": "key.obj"}},
            "cuboid": {"table": table_cuboid(tabletop_geometry)},
        }

    monkeypatch.setattr("src.execution.scene_cfg.pose_world_to_scene_cfg",
                        make_scene)
    build_trial_scene_from_session(
        mode=mode, shared_root=tmp_path, calibration=session,
        key_pose_world=observed)
    result = captured["pose_robot"]
    np.testing.assert_allclose(result[:3, :3] @ center + result[:3, 3],
                               expected_center, atol=1e-12)
    np.testing.assert_allclose(abs(result[:3, 2] @ np.asarray([0., 0., 1.])),
                               1.0, atol=1e-12)


def test_side_down_support_class_preserves_observed_long_axis(
        tmp_path, monkeypatch):
    """Dinf must not erase the observable in-plane cylinder direction."""
    mode = select_mode("cylinder", 20)
    session, _ = _session(tmp_path, mode)
    object_root = tmp_path / "object_processing"
    name = _object(object_root, name=mode.key_object)
    tabletop = (object_root / name / "processed_data" / "info" /
                "tabletop")
    upright = np.eye(4)
    upright[:3, :3] = np.diag([1.0, -1.0, -1.0])
    upright[2, 3] = .08
    lying = np.asarray([[0., 0., 1., 0.], [0., 1., 0., 0.],
                        [-1., 0., 0., .015], [0., 0., 0., 1.]])
    np.save(tabletop / "000.npy", upright)
    np.save(tabletop / "001.npy", lying)

    yaw = np.radians(52.7)
    yaw_rotation = np.asarray([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    observed = lying.copy()
    observed[:3, :3] = yaw_rotation @ observed[:3, :3]
    center = np.asarray([0., 0., .04])
    expected_center = np.asarray([.51, -.07, .043 + .015])
    observed[:3, 3] = expected_center - observed[:3, :3] @ center
    captured = {}

    def make_scene(pose_world, transform, _name, *, obj_root,
                   tabletop_geometry):
        captured["pose_robot"] = np.linalg.inv(transform) @ pose_world
        return {
            "mesh": {"target": {
                "pose": se32cart(captured["pose_robot"]).tolist(),
                "file_path": "key.obj"}},
            "cuboid": {"table": table_cuboid(tabletop_geometry)},
        }

    monkeypatch.setattr("src.execution.scene_cfg.pose_world_to_scene_cfg",
                        make_scene)
    build_trial_scene_from_session(
        mode=mode, shared_root=tmp_path, calibration=session,
        key_pose_world=observed)
    result = captured["pose_robot"]
    observed_axis = observed[:3, 2]
    result_axis = result[:3, 2]
    assert abs(float(observed_axis @ result_axis)) == pytest.approx(
        1.0, abs=1e-12)
    np.testing.assert_allclose(
        result[:3, :3] @ center + result[:3, 3], expected_center,
        atol=1e-12)


def test_side_down_normalization_uses_measured_tilted_support_plane(
        tmp_path, monkeypatch):
    """Planning removes only normal-axis tilt, not observed tangent yaw."""
    mode = select_mode("cylinder", 20)
    session, _ = _session(tmp_path, mode)
    object_root = tmp_path / "object_processing"
    name = _object(object_root, name=mode.key_object)
    tabletop = (object_root / name / "processed_data" / "info" /
                "tabletop")
    upright = np.eye(4)
    upright[:3, :3] = np.diag([1.0, -1.0, -1.0])
    upright[2, 3] = .08
    lying = np.asarray([[0., 0., 1., 0.], [0., 1., 0., 0.],
                        [-1., 0., 0., .015], [0., 0., 0., 1.]])
    np.save(tabletop / "000.npy", upright)
    np.save(tabletop / "001.npy", lying)

    normal = np.asarray([0.08, -0.04, 0.996], dtype=float)
    normal /= np.linalg.norm(normal)
    point = np.asarray([0.0, 0.0, 0.043])
    session.board.update({
        "plane_point_robot_m": point.tolist(),
        "normal_robot": normal.tolist(),
    })
    tangent = np.asarray([0.62, 0.78, 0.0], dtype=float)
    tangent -= normal * float(tangent @ normal)
    tangent /= np.linalg.norm(tangent)
    observed_axis = tangent + 0.03 * normal
    observed_axis /= np.linalg.norm(observed_axis)
    reference = np.asarray([0.0, 0.0, 1.0])
    local_x = np.cross(reference, observed_axis)
    local_x /= np.linalg.norm(local_x)
    local_y = np.cross(observed_axis, local_x)
    observed = np.eye(4)
    observed[:3, :3] = np.column_stack((local_x, local_y, observed_axis))
    center = np.asarray([0., 0., .04])
    support_y = np.cross(normal, tangent)
    expected_center = point + normal * .015 + .51 * tangent - .07 * support_y
    observed[:3, 3] = expected_center - observed[:3, :3] @ center
    captured = {}

    def make_scene(pose_world, transform, _name, *, obj_root,
                   tabletop_geometry):
        captured["pose_robot"] = np.linalg.inv(transform) @ pose_world
        return {
            "mesh": {"target": {
                "pose": se32cart(captured["pose_robot"]).tolist(),
                "file_path": "key.obj"}},
            "cuboid": {"table": table_cuboid(tabletop_geometry)},
        }

    monkeypatch.setattr("src.execution.scene_cfg.pose_world_to_scene_cfg",
                        make_scene)
    build_trial_scene_from_session(
        mode=mode, shared_root=tmp_path, calibration=session,
        key_pose_world=observed)
    result = captured["pose_robot"]
    result_axis = result[:3, :3] @ np.asarray([0., 0., 1.])
    assert abs(float(result_axis @ normal)) < 1e-12
    assert abs(float(result_axis @ tangent)) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(
        result[:3, :3] @ center + result[:3, 3], expected_center,
        atol=1e-12)


def test_trial_scene_rejects_wrong_socket_mode_or_changed_mesh(tmp_path, monkeypatch):
    mode = select_mode("square", 1.5)
    session, mesh = _session(tmp_path, mode)
    with pytest.raises(ValueError, match="does not match trial"):
        build_trial_scene_from_session(
            mode=select_mode("square", 1.0), shared_root=tmp_path,
            calibration=session, key_pose_world=np.eye(4))
    mesh.write_text("v 1 0 0\n", encoding="utf-8")
    # Live trials assume immutable NAS assets; the explicit offline audit
    # retains the byte-level stale-asset check.
    from precision_insertion.world import validated_frozen_socket_pose
    with pytest.raises(ValueError, match="differs from frozen session asset"):
        validated_frozen_socket_pose(
            mode=mode, shared_root=tmp_path, calibration=session,
            verify_source_hash=True)


def test_trial_scene_rejects_inconsistent_frozen_socket_record(tmp_path):
    mode = select_mode("square", 1.5)
    session, _ = _session(tmp_path, mode)
    session.record["socket_pose_robot"] = np.eye(4).tolist()
    with pytest.raises(ValueError, match="record socket pose differs"):
        build_trial_scene_from_session(
            mode=mode, shared_root=tmp_path, calibration=session,
            key_pose_world=np.eye(4))


def test_trial_scene_uses_original_v8_scene_converter_with_measured_table(tmp_path):
    mode = select_mode("square", 1.5)
    session, _ = _session(tmp_path, mode)
    planning_mesh = (tmp_path / "object_processing" / mode.key_object /
                     "processed_data" / "mesh" / "simplified.obj")
    planning_mesh.parent.mkdir(parents=True)
    planning_mesh.write_text(
        "v 0 0 0\nv 0.01 0 0\nv 0 0.01 0\n"
        "v 0 0 0.01\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n",
        encoding="utf-8")
    key_pose = np.eye(4)
    key_pose[:3, 3] = [0.1, 0.2, 0.05]
    scene = build_trial_scene_from_session(
        mode=mode, shared_root=tmp_path, calibration=session,
        key_pose_world=key_pose)
    assert scene["mesh"]["target"]["file_path"] == str(planning_mesh)
    assert scene["mesh"]["target"]["pose"][:3] == pytest.approx([0.1, 0.2, 0.05])
    assert scene["cuboid"]["table"] == table_cuboid(session.board)
    assert scene["mesh"]["fixture_socket"] == session.collision_scene[
        "mesh"]["fixture_socket"]


def test_trial_scene_snaps_cylinder_with_local_z_v8_symmetry(tmp_path, monkeypatch):
    mode = select_mode("cylinder", 1)
    session, _ = _session(tmp_path, mode)
    info = (tmp_path / "object_processing" / mode.key_object /
            "processed_data" / "info")
    tabletop = info / "tabletop"
    tabletop.mkdir(parents=True)
    (info / "symmetry.json").write_text(json.dumps({
        "type": "Dinf", "center": [0, 0, .04], "axes": [
            {"axis": [0, 0, 1], "fold": "inf"},
            {"axis": [1, 0, 0], "fold": 2}],
    }), encoding="utf-8")
    end_down = np.diag([1.0, -1.0, -1.0, 1.0])
    np.save(tabletop / "000.npy", end_down)
    seen = []

    def make_scene(pose_world, c2r, obj_name, *, obj_root, tabletop_geometry):
        seen.append(pose_world.copy())
        return {"mesh": {"target": {"pose": se32cart(pose_world).tolist()}},
                "cuboid": {"table": table_cuboid(tabletop_geometry)}}

    monkeypatch.setattr("src.execution.scene_cfg.pose_world_to_scene_cfg", make_scene)
    source = end_down.copy()
    source[:3, 3] = [0.1, 0.2, 0.08]
    scene = build_trial_scene_from_session(
        mode=mode, shared_root=tmp_path, calibration=session,
        key_pose_world=source)
    assert scene["mesh"]["target"]["pose"] is not None
    np.testing.assert_allclose(seen[0][:3, 2], [0, 0, -1])
    assert "fixture_socket" in scene["mesh"]
