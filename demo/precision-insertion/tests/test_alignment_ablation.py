import json

import numpy as np
import pytest

from precision_insertion.alignment_ablation import (
    CONDITIONS,
    prepare_ablation_pair,
    relocate_position_catalog,
    relocate_table_plane,
    robot_base_change,
    transform_point,
)
from precision_insertion.campaign_replay import POSITION_SCHEMA


def _pose(rotation=None, translation=(0., 0., 0.)):
    result = np.eye(4)
    if rotation is not None:
        result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def _catalog():
    return {
        "schema": POSITION_SCHEMA,
        "coordinate_frame": "franka_base",
        "positions": [{
            "position_id": f"p{index}",
            "target_center_xy_robot_m": [float(index), .2],
            "pose_name": "upright",
            "candidate_id": "table/0/000",
            "replay_eligible": True,
        } for index in range(4)],
    }


def test_robot_base_change_reexpresses_same_world_point():
    angle = np.deg2rad(10.)
    rotation = np.asarray([
        [np.cos(angle), -np.sin(angle), 0.],
        [np.sin(angle), np.cos(angle), 0.],
        [0., 0., 1.],
    ])
    new = _pose(rotation, (.1, -.2, .3))
    transform = robot_base_change(np.eye(4), new)
    assert transform == pytest.approx(np.linalg.inv(new))
    old_point = np.asarray([1., 0., 0.])
    new_point = transform_point(transform, old_point)
    # Both robot-frame coordinates map to the same common world point.
    new_point_world = new[:3, :3] @ new_point + new[:3, 3]
    assert new_point_world == pytest.approx(old_point)


def test_relocation_transforms_plane_and_catalog_consistently():
    transform = _pose(translation=(.1, -.2, .3))
    plane = {
        "schema": "precision_insertion_table_plane_v1",
        "table_surface_z_m": .05,
        "plane_point_robot_m": [.4, .1, .05],
        "normal_robot": [0., 0., 1.],
    }
    provenance = {"method": "test"}
    moved_plane = relocate_table_plane(
        plane, transform, provenance=provenance)
    moved = relocate_position_catalog(
        _catalog(), transform, plane, provenance=provenance)
    assert moved_plane["plane_point_robot_m"] == pytest.approx(
        [.5, -.1, .35])
    assert moved_plane["normal_robot"] == pytest.approx([0., 0., 1.])
    assert moved["positions"][0]["target_center_xy_robot_m"] == pytest.approx(
        [.1, 0.])
    assert moved["positions"][0]["target_center_xyz_robot_m"][2] == pytest.approx(
        .35)


def test_ablation_pair_has_identical_twelve_trial_designs(tmp_path):
    catalog_path = tmp_path / "positions.json"
    catalog_path.write_text(json.dumps(_catalog()))
    relation = tmp_path / "relation.npz"
    relation.write_bytes(b"fixed top-down grasp")
    pair = prepare_ablation_pair(
        pair_root=tmp_path / "pair",
        position_catalog_path=catalog_path, gap_mm=1, repeats=3,
        grasp_relation_path=relation)
    assert tuple(pair["conditions"]) == CONDITIONS
    assert pair["trials_per_condition"] == 12
    assert pair["grasp_contract"]["upright_adaptation"] == "top_down_pad"
    assert pair["grasp_contract"]["relation_path"] == str(relation.resolve())
    manifests = []
    for condition in CONDITIONS:
        manifest = json.loads((
            tmp_path / "pair" / condition / "campaign.json").read_text())
        assert manifest["alignment_condition"] == condition
        assert manifest["expected_trials"] == 12
        assert manifest["grasp_contract"] == pair["grasp_contract"]
        manifests.append(manifest)
    assert [
        (row["position_id"], row["repeat"],
         row["target_center_xy_robot_m"], row["candidate_id"])
        for row in manifests[0]["slots"]
    ] == [
        (row["position_id"], row["repeat"],
         row["target_center_xy_robot_m"], row["candidate_id"])
        for row in manifests[1]["slots"]
    ]
