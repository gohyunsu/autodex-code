"""Saved held-key paths support automatic nearest-waypoint recovery."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest


DEMO = Path(__file__).resolve().parents[1]


def _module():
    spec = spec_from_file_location(
        "recover_interrupted_pickup",
        DEMO / "recover_interrupted_pickup.py")
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_nearest_waypoint_searches_lift_transfer_and_axial(tmp_path):
    module = _module()
    lift = np.zeros((3, 8))
    lift[:, 0] = [0.0, 0.1, 0.2]
    transfer = np.zeros((4, 8))
    transfer[:, 0] = [0.2, 0.3, 0.4, 0.5]
    axial = np.zeros((3, 8))
    axial[:, 0] = [0.5, 0.55, 0.6]
    archive_path = tmp_path / "planned_trajectories.npz"
    np.savez(archive_path, held_lift=lift, transfer=transfer, axial=axial)

    with np.load(archive_path) as archive:
        segments = module._held_segments(archive)
    segment, waypoint, error = module._nearest_held_waypoint(
        np.asarray([0.41, 0, 0, 0, 0, 0, 0]), segments)

    assert [name for name, _ in segments] == [
        "held_lift", "transfer", "axial"]
    assert (segment, waypoint) == (1, 2)
    assert error == pytest.approx(0.01)


def test_held_segments_rejects_archive_without_reversible_path(tmp_path):
    module = _module()
    archive_path = tmp_path / "planned_trajectories.npz"
    np.savez(archive_path, pickup_approach=np.zeros((2, 8)))

    with np.load(archive_path) as archive:
        with pytest.raises(ValueError, match="no held-key trajectory"):
            module._held_segments(archive)
