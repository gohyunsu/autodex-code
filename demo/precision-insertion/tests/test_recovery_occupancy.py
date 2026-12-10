import numpy as np

from precision_insertion.recovery_occupancy import (
    classify_key_bore_occupancy,
)


GEOMETRY = {
    "key_frame": {"grasp_rear_z_m": 0.0, "tip_z_m": 0.08},
    "socket_bore_bottom_z_m": 0.005,
    "socket_rim_z_m": 0.055,
    "socket_bore_radius_m": 0.016,
}


def _pose(z=0.085, x=0.0):
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1., -1., -1.])
    pose[:3, 3] = [x, 0., z]
    return pose


def test_seated_key_intersects_bore_and_is_end_flip_invariant():
    socket = np.eye(4)
    direct = classify_key_bore_occupancy(
        key_pose_robot=_pose(), socket_pose_robot=socket,
        task_geometry=GEOMETRY)
    flipped = _pose()
    flipped[:3, :3] = np.eye(3)
    flipped[:3, 3] = [0., 0., .005]
    reverse = classify_key_bore_occupancy(
        key_pose_robot=flipped, socket_pose_robot=socket,
        task_geometry=GEOMETRY)
    assert direct["intersects_bore"] is True
    assert reverse["intersects_bore"] is True


def test_key_outside_or_above_bore_uses_tabletop_route():
    socket = np.eye(4)
    outside = classify_key_bore_occupancy(
        key_pose_robot=_pose(x=.03), socket_pose_robot=socket,
        task_geometry=GEOMETRY)
    above = classify_key_bore_occupancy(
        key_pose_robot=_pose(z=.20), socket_pose_robot=socket,
        task_geometry=GEOMETRY)
    assert outside["intersects_bore"] is False
    assert above["intersects_bore"] is False


def test_common_world_transform_does_not_change_occupancy():
    angle = .7
    world = np.eye(4)
    world[:3, :3] = [[np.cos(angle), -np.sin(angle), 0.],
                     [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]]
    world[:3, 3] = [.5, -.2, .1]
    result = classify_key_bore_occupancy(
        key_pose_robot=world @ _pose(), socket_pose_robot=world,
        task_geometry=GEOMETRY)
    assert result["intersects_bore"] is True
