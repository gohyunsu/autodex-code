from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


DEMO = Path(__file__).resolve().parents[1]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from precision_insertion.analytic_gripper import (  # noqa: E402
    ROBOTIQ_SIDE_DOWN_GRASP_ABOVE_CENTER_M,
    ROBOTIQ_SIDE_DOWN_GRASP_REAR_OFFSET_M,
    analytic_franka_gripper_grasp,
    analytic_franka_gripper_grasp_for_candidate,
    classify_cylinder_tabletop,
    fixed_robotiq_cylinder_top_down_grasp,
    load_fixed_top_down_grasp_asset,
)


def _pose(rotation: np.ndarray, translation=(0.5, 0.1, 0.0)) -> np.ndarray:
    value = np.eye(4)
    value[:3, :3] = rotation
    value[:3, 3] = translation
    return value


def test_standing_key_uses_horizontal_side_grasp():
    key = _pose(np.eye(3))
    result = analytic_franka_gripper_grasp(
        key, table_normal_robot=np.asarray([0.0, 0.0, 1.0]))
    assert result.tabletop_class == "end_down"
    assert abs(result.T_robot_hand[2, 2]) < 1e-9
    assert np.allclose(result.T_robot_hand[:3, 0], [0.0, 0.0, 1.0])
    assert result.T_robot_hand[2, 3] == pytest.approx(0.055)
    assert np.allclose(result.pregrasp_q, [0.04, 0.04])
    assert np.allclose(result.grasp_q, [0.015, 0.015])
    assert np.allclose(key @ result.T_key_hand, result.T_robot_hand)
    # The table-supported end is the insertion tip, so the physical upper
    # grasp stays 25 mm from the rear in the task-facing insertion gauge.
    assert result.T_key_hand_insertion_gauge[2, 3] == pytest.approx(0.025)


def test_lying_key_uses_top_down_grasp_and_measured_yaw():
    # local key z points along robot +x
    rotation = np.asarray([[0.0, 0.0, 1.0],
                           [1.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0]])
    key = _pose(rotation)
    result = analytic_franka_gripper_grasp(
        key, table_normal_robot=np.asarray([0.0, 0.0, 1.0]))
    assert result.tabletop_class == "side_down"
    assert np.allclose(result.T_robot_hand[:3, 2], [0.0, 0.0, -1.0])
    assert np.allclose(np.abs(result.T_robot_hand[:3, 0]), [1.0, 0.0, 0.0])
    assert result.T_robot_pregrasp[2, 3] > result.T_robot_hand[2, 3]
    assert np.allclose(key @ result.T_key_hand, result.T_robot_hand)


def test_end_exchange_does_not_change_tabletop_class_or_physical_grasp():
    key_a = _pose(np.eye(3))
    flip = np.diag([1.0, -1.0, -1.0])
    key_b = _pose(flip)
    # End exchange is a rotation about the cylinder center, not its local
    # z=0 end-frame origin.
    key_b[:3, 3] = key_a[:3, 3] + np.asarray([0.0, 0.0, 0.080])
    normal = np.asarray([0.0, 0.0, 1.0])
    a = analytic_franka_gripper_grasp(key_a, table_normal_robot=normal)
    b = analytic_franka_gripper_grasp(key_b, table_normal_robot=normal)
    assert classify_cylinder_tabletop(
        key_b, table_normal_robot=normal) == "end_down"
    assert a.tabletop_class == b.tabletop_class
    # The D-infinity center and selected hand frame are identical even though
    # the local object origin/end label changed.
    assert np.allclose(a.T_robot_hand, b.T_robot_hand)
    assert np.allclose(
        a.T_key_hand_insertion_gauge, b.T_key_hand_insertion_gauge)
    assert a.T_key_hand_insertion_gauge[2, 3] == pytest.approx(0.025)


def test_nearest_class_assignment_has_no_unobservable_rejection_band():
    angle = np.deg2rad(50.0)
    rotation_y = np.asarray([[np.cos(angle), 0.0, np.sin(angle)],
                             [0.0, 1.0, 0.0],
                             [-np.sin(angle), 0.0, np.cos(angle)]])
    assert classify_cylinder_tabletop(
        _pose(rotation_y), table_normal_robot=[0.0, 0.0, 1.0]) == "side_down"


def test_upright_candidate_ids_sample_eight_symmetry_equivalent_sides():
    key = _pose(np.eye(3))
    grasps = [analytic_franka_gripper_grasp_for_candidate(
        key, table_normal_robot=np.asarray([0.0, 0.0, 1.0]),
        identifier=("table", "0", f"{index:03d}"))
        for index in range(8)]
    approaches = np.asarray([grasp.T_robot_hand[:3, 2] for grasp in grasps])
    assert np.allclose(approaches[:, 2], 0.0, atol=1e-9)
    assert len({tuple(np.round(row, 8)) for row in approaches}) == 8
    assert all(np.allclose(key @ grasp.T_key_hand, grasp.T_robot_hand)
               for grasp in grasps)


def test_robotiq_upright_asset_is_top_down_and_only_yaw_varies():
    key = _pose(np.eye(3))
    normal = np.asarray([0.0, 0.0, 1.0])
    zero = analytic_franka_gripper_grasp_for_candidate(
        key, table_normal_robot=normal,
        identifier=("table", "0", "000"), end_effector="robotiq_2f85")
    one = analytic_franka_gripper_grasp_for_candidate(
        key, table_normal_robot=normal,
        identifier=("table", "0", "001"), end_effector="robotiq_2f85")
    wrapped = analytic_franka_gripper_grasp_for_candidate(
        key, table_normal_robot=normal,
        identifier=("table", "0", "008"), end_effector="robotiq_2f85")
    for grasp in (zero, one, wrapped):
        np.testing.assert_allclose(grasp.T_robot_hand[:3, 2], -normal)
        assert np.dot(grasp.T_robot_hand[:3, 0], normal) == pytest.approx(0.0)
        np.testing.assert_allclose(grasp.grasp_q, [0.53])
    np.testing.assert_allclose(
        zero.T_robot_hand[:3, 3], one.T_robot_hand[:3, 3])
    assert not np.allclose(
        zero.T_robot_hand[:3, 0], one.T_robot_hand[:3, 0])
    np.testing.assert_allclose(wrapped.T_robot_hand, zero.T_robot_hand)
    asset_path, asset = load_fixed_top_down_grasp_asset(
        "upright_tabletop_pickup")
    assert asset_path.name == "upright_tabletop_top_down_v1.json"
    assert asset["role"] == "upright_tabletop_pickup"


def test_fixed_top_down_assets_ignore_axial_gauge_and_end_exchange():
    normal = np.asarray([0.0, 0.0, 1.0])
    key_a = _pose(np.eye(3))
    axial_yaw = np.eye(4)
    axial_yaw[:3, :3] = np.asarray([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    key_yaw = key_a @ axial_yaw
    key_flip = _pose(np.diag([1.0, -1.0, -1.0]))
    key_flip[:3, 3] = key_a[:3, 3] + 0.080 * normal

    results = [
        fixed_robotiq_cylinder_top_down_grasp(
            key,
            outward_axis_robot=normal,
            identifier=("table", "0", "003"),
            role="upright_tabletop_pickup",
        )
        for key in (key_a, key_yaw, key_flip)
    ]
    for result in results:
        np.testing.assert_allclose(result.T_robot_hand[:3, 2], -normal)
        assert np.dot(result.T_robot_hand[:3, 0], normal) == pytest.approx(0.0)
        np.testing.assert_allclose(result.T_robot_hand, results[0].T_robot_hand)

    extraction_path, extraction_asset = load_fixed_top_down_grasp_asset(
        "seated_socket_extraction")
    assert extraction_path.name == "seated_socket_top_down_v1.json"
    extraction = fixed_robotiq_cylinder_top_down_grasp(
        key_a,
        outward_axis_robot=normal,
        identifier=("table", "0", "003"),
        role="seated_socket_extraction",
    )
    np.testing.assert_allclose(extraction.T_robot_hand[:3, 2], -normal)
    assert np.dot(extraction.T_robot_hand[:3, 0], normal) == pytest.approx(0.0)
    assert extraction_asset["withdrawal_policy"] == "negative_insertion_axis"


def test_face_pad_candidate_is_not_available_for_stock_franka_gripper():
    with pytest.raises(ValueError, match="outside the catalog"):
        analytic_franka_gripper_grasp_for_candidate(
            _pose(np.eye(3)), table_normal_robot=[0.0, 0.0, 1.0],
            identifier=("table", "0", "008"),
            end_effector="franka_gripper")


def test_fixed_upright_asset_cannot_be_overridden_by_environment_relation(
        tmp_path, monkeypatch):
    relation = tmp_path / "physical_relation.npz"
    key_hand = np.eye(4)
    key_hand[:3, 3] = [0.04, 0.0, 0.055]
    key_pregrasp = key_hand.copy()
    key_pregrasp[0, 3] += 0.10
    np.savez_compressed(
        relation, T_key_hand=key_hand, T_key_pregrasp=key_pregrasp,
        T_key_hand_insertion_gauge=key_hand,
        pregrasp_q=np.asarray([0.0]), grasp_q=np.asarray([0.48]))
    monkeypatch.setenv("PRECISION_ANALYTIC_GRASP_RELATION", str(relation))
    monkeypatch.setenv(
        "PRECISION_SAVED_GRASP_UPRIGHT_ADAPTATION", "top_down_pad")

    key = _pose(np.eye(3))
    result = analytic_franka_gripper_grasp_for_candidate(
        key, table_normal_robot=np.asarray([0.0, 0.0, 1.0]),
        identifier=("table", "0", "000"), end_effector="robotiq_2f85")

    assert result.tabletop_class == "end_down"
    np.testing.assert_allclose(result.T_robot_hand[:3, 2], [0.0, 0.0, -1.0])
    np.testing.assert_allclose(result.T_robot_hand[:3, 0], [1.0, 0.0, 0.0])
    assert result.T_robot_hand[2, 3] == pytest.approx(0.23043002215373548)
    assert result.T_robot_pregrasp[2, 3] == pytest.approx(0.3104300221537355)
    np.testing.assert_allclose(result.pregrasp_q, [0.0])
    np.testing.assert_allclose(result.grasp_q, [0.53])
    np.testing.assert_allclose(key @ result.T_key_hand, result.T_robot_hand)


def test_saved_side_down_relation_ignores_unobservable_axial_gauge(
        tmp_path, monkeypatch):
    normal = np.asarray([0.0, 0.0, 1.0])
    rotation = np.asarray([[0.0, 0.0, 1.0],
                           [1.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0]])
    key_a = _pose(rotation)
    reference = analytic_franka_gripper_grasp(
        key_a, table_normal_robot=normal, end_effector="robotiq_2f85")
    relation = tmp_path / "side_down_physical_relation.npz"
    np.savez_compressed(
        relation,
        T_key_hand=reference.T_key_hand,
        T_key_pregrasp=reference.T_key_hand @ np.asarray([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -0.08],
            [0.0, 0.0, 0.0, 1.0],
        ]),
        T_key_hand_insertion_gauge=reference.T_key_hand_insertion_gauge,
        pregrasp_q=np.asarray([0.0]),
        grasp_q=np.asarray([0.48]),
    )
    monkeypatch.setenv("PRECISION_ANALYTIC_GRASP_RELATION", str(relation))

    axial_quarter_turn = np.eye(4)
    axial_quarter_turn[:3, :3] = np.asarray([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    key_b = key_a @ axial_quarter_turn
    result_a = analytic_franka_gripper_grasp_for_candidate(
        key_a, table_normal_robot=normal,
        identifier=("table", "1", "000"), end_effector="robotiq_2f85")
    result_b = analytic_franka_gripper_grasp_for_candidate(
        key_b, table_normal_robot=normal,
        identifier=("table", "1", "000"), end_effector="robotiq_2f85")

    np.testing.assert_allclose(result_a.T_robot_hand, result_b.T_robot_hand)
    np.testing.assert_allclose(
        result_a.T_robot_pregrasp, result_b.T_robot_pregrasp)
    np.testing.assert_allclose(result_a.T_robot_hand[:3, 2], -normal)
    np.testing.assert_allclose(result_a.pregrasp_q, [0.0])
    np.testing.assert_allclose(result_a.grasp_q, [0.48])


def test_side_down_candidate_ids_are_top_down_wrist_flips():
    rotation = np.asarray([[0.0, 0.0, 1.0],
                           [1.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0]])
    key = _pose(rotation)
    a, b = [analytic_franka_gripper_grasp_for_candidate(
        key, table_normal_robot=np.asarray([0.0, 0.0, 1.0]),
        identifier=("table", "1", f"{index:03d}"))
        for index in range(2)]
    assert np.allclose(a.T_robot_hand[:3, 2], [0.0, 0.0, -1.0])
    assert np.allclose(a.T_robot_hand[:3, 2], b.T_robot_hand[:3, 2])
    assert np.allclose(a.T_robot_hand[:3, 0], -b.T_robot_hand[:3, 0])
    assert np.allclose(a.T_robot_hand[:3, 1], -b.T_robot_hand[:3, 1])

def test_side_down_recovery_can_grasp_either_symmetric_end(monkeypatch):
    monkeypatch.delenv("PRECISION_ANALYTIC_GRASP_RELATION", raising=False)
    rotation = np.asarray([[0.0, 0.0, 1.0],
                           [1.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0]])
    key = _pose(rotation)
    normal = np.asarray([0.0, 0.0, 1.0])
    positive = analytic_franka_gripper_grasp_for_candidate(
        key, table_normal_robot=normal,
        identifier=("table", "1", "000"), end_effector="robotiq_2f85",
        side_down_grasp_end_sign=1)
    negative = analytic_franka_gripper_grasp_for_candidate(
        key, table_normal_robot=normal,
        identifier=("table", "1", "000"), end_effector="robotiq_2f85",
        side_down_grasp_end_sign=-1)

    np.testing.assert_allclose(
        positive.T_robot_hand[:3, :3], negative.T_robot_hand[:3, :3])
    displacement = positive.T_robot_hand[:3, 3] - negative.T_robot_hand[:3, 3]
    np.testing.assert_allclose(displacement, [-0.050, 0.0, 0.0])
    np.testing.assert_allclose(positive.grasp_q, negative.grasp_q)



def test_candidate_identifier_must_match_measured_tabletop_class():
    with pytest.raises(ValueError, match="tabletop class"):
        analytic_franka_gripper_grasp_for_candidate(
            _pose(np.eye(3)), table_normal_robot=[0.0, 0.0, 1.0],
            identifier=("table", "1", "000"))


def test_robotiq_grasp_uses_physical_closing_axis_and_one_joint():
    rotation = np.asarray([[0.0, 0.0, 1.0],
                           [1.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0]])
    result = analytic_franka_gripper_grasp(
        _pose(rotation), table_normal_robot=[0.0, 0.0, 1.0],
        end_effector="robotiq_2f85")
    # Robotiq closes along local x; cylinder axis is local -y; approach is z.
    np.testing.assert_allclose(
        np.cross(result.T_robot_hand[:3, 0], result.T_robot_hand[:3, 1]),
        result.T_robot_hand[:3, 2], atol=1e-9)
    np.testing.assert_allclose(
        np.abs(result.T_robot_hand[:3, 1]), [1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(result.pregrasp_q, [0.0])
    np.testing.assert_allclose(result.grasp_q, [0.53])
    assert result.T_robot_hand[2, 3] == pytest.approx(
        0.125 + ROBOTIQ_SIDE_DOWN_GRASP_ABOVE_CENTER_M)
    assert result.T_key_hand_insertion_gauge[2, 3] == pytest.approx(
        0.040 - ROBOTIQ_SIDE_DOWN_GRASP_REAR_OFFSET_M)
