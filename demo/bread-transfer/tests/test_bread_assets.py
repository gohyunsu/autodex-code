from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from build_assets import _bread_prism
from estimate_stereo_thickness import _proper_stereo_order


ROOT = Path(__file__).resolve().parents[1]


def test_bread_prism_is_metric_watertight_and_has_requested_thickness():
    contour = np.asarray([
        [-0.05, 0.0], [0.05, 0.0], [0.045, 0.10],
        [0.02, 0.13], [-0.02, 0.13], [-0.045, 0.10],
    ])
    mesh = _bread_prism(contour, 0.020)
    assert mesh.is_watertight
    assert mesh.volume > 0.0
    assert np.isclose(mesh.extents[1], 0.020)


def test_stereo_order_is_corrected_when_requested_pair_is_reversed():
    K = np.asarray([[1000.0, 0.0, 1024.0],
                    [0.0, 1000.0, 768.0],
                    [0.0, 0.0, 1.0]])
    intrinsic = {
        "camera_on_right": {"intrinsics_undistort": K.copy()},
        "camera_on_left": {"intrinsics_undistort": K.copy()},
    }
    right_w2c = np.c_[np.eye(3), [-0.05, 0.0, 0.0]]
    left_w2c = np.c_[np.eye(3), [0.05, 0.0, 0.0]]
    extrinsic = {
        "camera_on_right": right_w2c,
        "camera_on_left": left_w2c,
    }
    assert _proper_stereo_order(
        intrinsic, extrinsic, "camera_on_right", "camera_on_left"
    ) == ("camera_on_left", "camera_on_right")


def test_stereo_measurements_are_consistent_and_fit_holder_slot():
    values = []
    for name in (
        "stereo_flat_front_20261217.json",
        "stereo_flat_back_20261217.json",
    ):
        result = json.loads(
            (ROOT / "assets" / "measurements" / name).read_text())
        values.append(result["thickness_trimmed_mean_mm"])
        assert result["table_plane_residual_median_mm"] < 1.0
    assert np.ptp(values) < 0.1
    assert np.median(values) < 24.0
