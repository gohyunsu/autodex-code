"""Ordered campaign manifest and symmetry-aware target checks."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import pytest


DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO))

from precision_insertion.campaign_key_normalization import (  # noqa: E402
    campaign_pose_error,
)


def _campaign_module():
    spec = spec_from_file_location(
        "precision_campaign_81", DEMO / "run_81_trial_campaign.py")
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_campaign_finishes_position_before_advancing():
    slots = _campaign_module().build_slots(.4, -.3, .1)
    assert len(slots) == 81
    assert [row["position_id"] for row in slots[:9]] == ["r0c0"] * 9
    assert [row["pose_name"] for row in slots[:9]] == (
        ["upright"] * 3 + ["lying_x"] * 3 + ["lying_y"] * 3)
    assert [row["repeat"] for row in slots[:9]] == [1, 2, 3] * 3
    assert slots[9]["position_id"] == "r0c1"
    assert len({(row["slot_index"], row["position_id"], row["pose_name"],
                row["repeat"]) for row in slots}) == 81


def test_cylinder_axis_error_is_end_exchange_symmetric():
    target = np.eye(4)
    target[:3, 3] = [.3, -.2, .1]
    measured = target.copy()
    measured[:3, :3] = np.diag([1., -1., -1.])
    measured[:3, 3] += np.asarray([0., 0., .08])
    result = campaign_pose_error(
        measured_pose_robot=measured, target_pose_robot=target,
        pose_name="upright")
    assert result["axis_error_deg"] == pytest.approx(0.)
    assert result["center_xy_error_m"] == pytest.approx(0.)


def test_campaign_records_distinct_lying_orientations():
    x_pose = np.eye(4)
    x_pose[:3, :3] = np.asarray([[0., 0., 1.],
                                [0., 1., 0.],
                                [-1., 0., 0.]])
    y_pose = np.eye(4)
    y_pose[:3, :3] = np.asarray([[1., 0., 0.],
                                [0., 0., 1.],
                                [0., -1., 0.]])
    result = campaign_pose_error(
        measured_pose_robot=x_pose, target_pose_robot=y_pose,
        pose_name="lying_y")
    assert result["axis_error_deg"] == pytest.approx(90.)
