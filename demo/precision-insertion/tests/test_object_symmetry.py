import json

import numpy as np
import pytest

from precision_insertion.symmetry import (
    load_object_symmetry,
    symmetry_aware_pose_residual,
)


def _rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def _rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _write_symmetry(root, name, record):
    info = root / name / "processed_data" / "info"
    info.mkdir(parents=True)
    (info / "symmetry.json").write_text(json.dumps(record))
    return load_object_symmetry(root, name)


def test_pose_residual_without_symmetry_uses_full_se3(tmp_path):
    first = np.eye(4)
    second = np.eye(4)
    second[:3, :3] = _rot_z(np.pi / 2.)
    second[0, 3] = 0.003
    distance, angle = symmetry_aware_pose_residual(first, second, None)
    assert distance == pytest.approx(3.)
    assert angle == pytest.approx(90.)


def test_cinf_ignores_axial_yaw_but_not_axis_flip(tmp_path):
    symmetry = _write_symmetry(tmp_path, "open_socket", {
        "type": "Cinf", "center": [0., 0., 0.],
        "axes": [{"axis": [0., 0., 1.], "fold": "inf"}],
    })
    first = np.eye(4)
    yawed = np.eye(4)
    yawed[:3, :3] = _rot_z(1.234)
    _, yaw_error = symmetry_aware_pose_residual(first, yawed, symmetry)
    assert yaw_error == pytest.approx(0.)
    flipped = np.eye(4)
    flipped[:3, :3] = _rot_x(np.pi)
    _, flip_error = symmetry_aware_pose_residual(first, flipped, symmetry)
    assert flip_error == pytest.approx(180.)


def test_dinf_folds_end_exchange_about_physical_center(tmp_path):
    symmetry = _write_symmetry(tmp_path, "key", {
        "type": "Dinf", "center": [0., 0., 0.04],
        "axes": [
            {"axis": [0., 0., 1.], "fold": "inf"},
            {"axis": [1., 0., 0.], "fold": 2},
        ],
    })
    first = np.eye(4)
    flipped = np.eye(4)
    flipped[:3, :3] = _rot_x(np.pi)
    center = symmetry.center_local
    flipped[:3, 3] = center - flipped[:3, :3] @ center
    distance, angle = symmetry_aware_pose_residual(first, flipped, symmetry)
    assert distance == pytest.approx(0.)
    assert angle == pytest.approx(0.)


def test_discrete_fold_is_enumerated_exactly(tmp_path):
    symmetry = _write_symmetry(tmp_path, "square_peg", {
        "type": "C4", "axes": [
            {"axis": [0., 0., 1.], "fold": 4},
        ],
    })
    first = np.eye(4)
    quarter_turn = np.eye(4)
    quarter_turn[:3, :3] = _rot_z(np.pi / 2.)
    _, angle = symmetry_aware_pose_residual(first, quarter_turn, symmetry)
    assert angle == pytest.approx(0.)


def test_fixture_comparison_uses_declared_discrete_symmetry(tmp_path):
    from precision_insertion.geometry import freeze_fixture_pose

    symmetry = _write_symmetry(tmp_path, "square_socket", {
        "type": "C4", "axes": [
            {"axis": [0., 0., 1.], "fold": 4},
        ],
    })
    first = np.eye(4)
    quarter_turn = np.eye(4)
    quarter_turn[:3, :3] = _rot_z(np.pi / 2.)
    selected, diagnostics = freeze_fixture_pose(
        [first, quarter_turn],
        translation_limit_mm=1., angle_limit_deg=1.,
        pose_residual_fn=lambda a, b: symmetry_aware_pose_residual(
            a, b, symmetry),
    )
    assert selected.shape == (4, 4)
    assert diagnostics["max_angle_residual_deg"] == pytest.approx(0.)
