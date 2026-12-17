from __future__ import annotations

import json

import numpy as np

from bread_transfer.targets import (
    BreadTransferGeometry,
    align_held_bread,
    build_top_grasp,
    build_transfer_targets,
)


def _rotation(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    skew = np.asarray([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return (np.eye(3) + np.sin(angle) * skew +
            (1.0 - np.cos(angle)) * (skew @ skew))


def _pose(translation, axis=(0.0, 0.0, 1.0), angle=0.0):
    result = np.eye(4)
    result[:3, :3] = _rotation(axis, angle)
    result[:3, 3] = translation
    return result


def _geometry(tmp_path):
    task = {
        "bread_object": "bread",
        "holder_object": "holder",
        "holder_from_bread_seated": np.eye(4).tolist(),
        "placement_axis_holder": [0.0, 0.0, -1.0],
        "preplacement_offset_m": 0.030,
    }
    task["holder_from_bread_seated"][2][3] = 0.005
    path = tmp_path / "task.json"
    path.write_text(json.dumps(task), encoding="utf-8")
    return BreadTransferGeometry.load(path)


def test_top_grasp_closes_across_thickness_and_approaches_from_crown():
    bread = _pose([0.4, -0.1, 0.2], axis=[1.0, 1.0, 0.0], angle=0.31)
    grasp = build_top_grasp(
        bread, contact_height_m=0.095,
        palm_to_contact_m=0.145, pregrasp_offset_m=0.040)
    assert np.allclose(
        grasp.closing_axis_robot, bread[:3, :3] @ [0.0, 1.0, 0.0])
    assert np.allclose(
        grasp.approach_axis_robot, bread[:3, :3] @ [0.0, 0.0, -1.0])
    assert np.allclose(
        grasp.T_robot_hand_pregrasp[:3, 3] - grasp.T_robot_hand[:3, 3],
        bread[:3, :3] @ [0.0, 0.0, 0.040])


def test_place_descends_along_measured_tilted_holder_axis(tmp_path):
    geometry = _geometry(tmp_path)
    source = _pose([0.45, 0.12, 0.08], axis=[1.0, 0.2, 0.0], angle=0.22)
    target = _pose([0.55, -0.16, 0.11], axis=[0.4, 1.0, 0.1], angle=0.47)
    bread = source @ geometry.T_holder_bread_seated
    grasp = build_top_grasp(
        bread, contact_height_m=0.095,
        palm_to_contact_m=0.145, pregrasp_offset_m=0.040)
    result = build_transfer_targets(
        geometry=geometry, T_robot_bread=bread,
        T_robot_source_holder=source, T_robot_target_holder=target,
        T_bread_hand=grasp.T_bread_hand, pregrasp_offset_m=0.040)

    expected_axis = target[:3, :3] @ [0.0, 0.0, -1.0]
    displacement = (result.T_robot_bread_seated[:3, 3] -
                    result.T_robot_bread_preplacement[:3, 3])
    assert np.allclose(result.target_placement_axis_robot, expected_axis)
    assert np.allclose(displacement, 0.030 * expected_axis)
    assert np.allclose(
        result.T_robot_bread_preplacement[:3, :3],
        result.T_robot_bread_seated[:3, :3])
    assert np.allclose(
        result.T_robot_hand_preplacement,
        result.T_robot_bread_preplacement @ grasp.T_bread_hand)


def test_targets_are_equivariant_under_arbitrary_world_transform(tmp_path):
    geometry = _geometry(tmp_path)
    source = _pose([0.4, 0.1, 0.07], axis=[1.0, 0.0, 0.0], angle=0.18)
    target = _pose([0.6, -0.1, 0.09], axis=[0.2, 0.9, 0.1], angle=0.36)
    bread = source @ geometry.T_holder_bread_seated
    grasp = build_top_grasp(
        bread, contact_height_m=0.095,
        palm_to_contact_m=0.145, pregrasp_offset_m=0.040)
    first = build_transfer_targets(
        geometry=geometry, T_robot_bread=bread,
        T_robot_source_holder=source, T_robot_target_holder=target,
        T_bread_hand=grasp.T_bread_hand, pregrasp_offset_m=0.040)

    world_change = _pose(
        [0.21, -0.13, 0.32], axis=[1.0, 2.0, 3.0], angle=0.73)
    second = build_transfer_targets(
        geometry=geometry, T_robot_bread=world_change @ bread,
        T_robot_source_holder=world_change @ source,
        T_robot_target_holder=world_change @ target,
        T_bread_hand=grasp.T_bread_hand, pregrasp_offset_m=0.040)
    for field in (
            "T_robot_hand_pick", "T_robot_hand_prepick",
            "T_robot_hand_extracted", "T_robot_bread_preplacement",
            "T_robot_bread_seated", "T_robot_hand_preplacement",
            "T_robot_hand_seated"):
        assert np.allclose(
            getattr(second, field), world_change @ getattr(first, field))
    assert np.allclose(
        second.target_placement_axis_robot,
        world_change[:3, :3] @ first.target_placement_axis_robot)


def test_alignment_preserves_observed_bread_to_hand_relation():
    observed = _pose(
        [0.48, 0.03, 0.31], axis=[0.2, 0.4, 1.0], angle=0.17)
    relation = _pose(
        [0.0, 0.0, 0.14], axis=[1.0, 0.0, 0.0], angle=np.pi)
    hand = observed @ relation
    target = _pose(
        [0.57, -0.08, 0.27], axis=[0.7, 0.1, 0.4], angle=0.42)
    alignment = align_held_bread(
        T_robot_bread_observed=observed,
        T_robot_hand_measured=hand,
        T_robot_bread_target=target)
    assert np.allclose(alignment.T_bread_hand_observed, relation)
    assert np.allclose(alignment.T_robot_hand_target, target @ relation)
    assert np.allclose(alignment.delta_robot @ observed, target)
