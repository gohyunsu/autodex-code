import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion.table_surface import (  # noqa: E402
    load_table_surface, load_table_surface_z,
    mesh_translation_z_on_support_plane, session_support_plane_robot, snap_mesh_pose_to_support_plane,
    support_frame_from_plane,
)


def test_load_measured_table_surface(tmp_path):
    path = tmp_path / "table_plane.json"
    path.write_text(json.dumps({
        "schema": "precision_insertion_table_plane_v1",
        "table_surface_z_m": 0.0412,
    }), encoding="utf-8")
    assert load_table_surface_z(path) == pytest.approx(0.0412)


def test_load_measured_table_plane_retains_tilt(tmp_path):
    path = tmp_path / "table_plane.json"
    path.write_text(json.dumps({
        "schema": "precision_insertion_table_plane_v1",
        "table_surface_z_m": 0.0412,
        "plane_point_robot_m": [0.5, 0.1, 0.0412],
        "normal_robot": [-0.01, 0.02, 0.999],
    }), encoding="utf-8")
    surface = load_table_surface(path)
    assert surface["plane_point_robot_m"].tolist() == [0.5, 0.1, 0.0412]
    assert surface["normal_robot"][2] > .999
    assert surface["T_robot_support"][:3, 3].tolist() == [0.5, 0.1, 0.0412]
    assert surface["T_robot_support"][:3, 2] == pytest.approx(
        surface["normal_robot"])


def test_table_surface_rejects_unrelated_json(tmp_path):
    path = tmp_path / "table_plane.json"
    path.write_text('{"table_surface_z_m": 0.04}', encoding="utf-8")
    with pytest.raises(ValueError, match="table-plane"):
        load_table_surface_z(path)


def test_session_board_free_support_plane_retains_measured_tilt():
    calibration = SimpleNamespace(board={
        "source": "configured_table_surface",
        "table_surface_z_m": 0.0412,
        "plane_point_robot_m": [0.5, 0.1, 0.0412],
        "normal_robot": [-0.01, 0.02, 0.999],
    })
    normal, offset = session_support_plane_robot(calibration)
    expected = support_frame_from_plane(
        calibration.board["plane_point_robot_m"],
        calibration.board["normal_robot"])
    assert normal == pytest.approx(expected[:3, 2])
    assert offset == pytest.approx(
        expected[:3, 3] @ expected[:3, 2])


def test_session_board_free_legacy_height_remains_horizontal():
    calibration = SimpleNamespace(board={
        "source": "configured_table_surface",
        "table_surface_z_m": 0.0412,
    })
    normal, offset = session_support_plane_robot(calibration)
    assert normal == pytest.approx([0.0, 0.0, 1.0])
    assert offset == pytest.approx(0.0412)


def test_mesh_translation_places_mesh_on_tilted_support_plane():
    calibration = SimpleNamespace(board={
        "source": "configured_table_surface",
        "table_surface_z_m": 0.0412,
        "plane_point_robot_m": [0.5, 0.1, 0.0412],
        "normal_robot": [-0.01, 0.02, 0.999],
    })
    rotated = np.asarray([
        [-.01, -.02, 0.], [.01, -.02, .001],
        [-.01, .02, .002], [.01, .02, .003],
    ])
    xy = np.asarray([.45, -.12])
    z = mesh_translation_z_on_support_plane(
        rotated_vertices_robot=rotated, translation_xy_robot=xy,
        calibration=calibration)
    normal, offset = session_support_plane_robot(calibration)
    translated = rotated + np.asarray([xy[0], xy[1], z])
    assert np.min(translated @ normal) == pytest.approx(offset)


def test_snap_mesh_pose_preserves_rotation_xy_and_contacts_support_plane():
    calibration = SimpleNamespace(board={
        "source": "configured_table_surface",
        "table_surface_z_m": 0.0412,
        "plane_point_robot_m": [0.5, 0.1, 0.0412],
        "normal_robot": [-0.01, 0.02, 0.999],
    })
    vertices = np.asarray([
        [-.01, -.02, 0.], [.01, -.02, .08],
        [-.01, .02, 0.], [.01, .02, .08],
    ])
    observed = np.eye(4)
    observed[:3, 3] = [.45, -.12, .025]
    snapped, raw_distance = snap_mesh_pose_to_support_plane(
        mesh_vertices_local=vertices, T_robot_object=observed,
        calibration=calibration)
    normal, offset = session_support_plane_robot(calibration)
    transformed = vertices @ snapped[:3, :3].T + snapped[:3, 3]
    assert raw_distance < 0
    assert snapped[:3, :3] == pytest.approx(observed[:3, :3])
    assert snapped[:2, 3] == pytest.approx(observed[:2, 3])
    assert np.min(transformed @ normal) == pytest.approx(offset)
