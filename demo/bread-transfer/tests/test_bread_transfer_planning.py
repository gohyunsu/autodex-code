from pathlib import Path
from types import SimpleNamespace

import numpy as np

import bread_transfer.planning as planning
from bread_transfer.targets import BreadTransferGeometry


def _pose(x=0.0, y=0.0, z=0.0):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


class _Planner:
    def __init__(self):
        self.start = None

    def set_start_state(self, q):
        self.start = np.asarray(q)

    def plan(self, scene, *_args, **kwargs):
        assert kwargs["require_vertical_lift_preflight"] is False
        wrist = np.asarray(kwargs["candidate_override"][0][0])
        return SimpleNamespace(
            success=True, traj=np.zeros((2, 8), dtype=np.float32),
            wrist_se3=wrist, pregrasp_pose=np.array([0.0]),
            grasp_pose=np.array([0.6]),
            scene_info=("bread_transfer", "fixed_top_grasp", "000"),
            timing={"candidate_source": "explicit"})

    def fk_wrist(self, _q):
        return _pose(0.4, 0.1, 0.3)

    def plan_cartesian_pose(self, start, _target, **_kwargs):
        return SimpleNamespace(success=True, trajectory=np.stack([start, start]))

    def plan_js_to_init(self, _scene, arm, **_kwargs):
        return np.stack([np.r_[arm, 0.0], np.zeros(8)])


def test_plan_uses_source_then_target_holder_axes(monkeypatch, tmp_path: Path):
    bread = tmp_path / "bread.obj"
    holder = tmp_path / "holder.obj"
    bread.write_text("v 0 0 0\n")
    holder.write_text("v 0 0 0\n")
    calls = []

    def stroke(_planner, start, wrist_start, wrist_end, **kwargs):
        calls.append((kwargs["required_static_mesh_name"],
                      np.asarray(kwargs["axis_robot"])))
        assert np.allclose(
            wrist_end[:3, 3] - wrist_start[:3, 3],
            kwargs["axis_robot"] * kwargs["expected_travel_m"])
        return SimpleNamespace(success=True, trajectory=np.stack([start, start]))

    monkeypatch.setattr(planning, "plan_jacobian_axis_stroke", stroke)
    geometry = BreadTransferGeometry(
        bread_object="bread", holder_object="holder",
        T_holder_bread_seated=_pose(0, 0, .005),
        placement_axis_holder=np.array([0.0, 0.0, -1.0]),
        preplacement_offset_m=.03)
    target_holder = _pose(.55, -.1, .08)
    # A tilted target proves no world-Z assumption enters the task geometry.
    theta = np.deg2rad(30)
    target_holder[:3, :3] = np.array([
        [1, 0, 0], [0, np.cos(theta), -np.sin(theta)],
        [0, np.sin(theta), np.cos(theta)]])
    plan = planning.plan_bread_transfer(
        planner=_Planner(), start_full_qpos=np.zeros(8), geometry=geometry,
        base_cuboids={}, bread_mesh=bread, holder_mesh=holder,
        T_robot_bread=_pose(.4, .1, .1),
        T_robot_source_holder=_pose(.4, .1, .08),
        T_robot_target_holder=target_holder)
    assert [name for name, _ in calls] == [
        "source_holder", "target_holder", "target_holder"]
    np.testing.assert_allclose(
        calls[1][1], target_holder[:3, :3] @ np.array([0, 0, -1.]))
    assert plan.to_record()["post_grasp_motion"] == (
        "measured_source_holder_axis")


def test_scene_names_only_bread_as_moving_target(tmp_path: Path):
    bread = tmp_path / "bread.obj"
    holder = tmp_path / "holder.obj"
    bread.write_text("v 0 0 0\n")
    holder.write_text("v 0 0 0\n")
    scene = planning.build_bread_scene(
        base_cuboids={"table": {"dims": [1, 1, .1],
                                "pose": [0, 0, 0, 1, 0, 0, 0]}},
        bread_mesh=bread, holder_mesh=holder,
        T_robot_bread=_pose(), T_robot_source_holder=_pose(.1, 0, 0),
        T_robot_target_holder=_pose(.2, 0, 0))
    assert set(scene["mesh"]) == {"target", "source_holder", "target_holder"}


def test_preplacement_correction_preserves_measured_held_relation():
    observed = _pose(.46, .03, .31)
    target = _pose(.58, -.08, .25)
    measured_hand = _pose(.46, .03, .45)

    class CorrectionPlanner:
        def __init__(self):
            self.target = None

        def fk_wrist(self, _q):
            return measured_hand

        def plan_cartesian_pose(self, start, target_pose, **kwargs):
            self.target = np.asarray(target_pose)
            assert kwargs["include_obj_obstacle"] is False
            assert kwargs["lock_hand"] is True
            return SimpleNamespace(
                success=True, trajectory=np.stack([start, start]))

    planner = CorrectionPlanner()
    result = planning.plan_preplacement_correction(
        planner=planner, current_full_qpos=np.zeros(8),
        T_robot_bread_observed=observed,
        T_robot_bread_target=target, scene_cfg={"mesh": {}})
    relation = np.linalg.inv(observed) @ measured_hand
    np.testing.assert_allclose(planner.target, target @ relation)
    np.testing.assert_allclose(
        result.alignment.T_robot_hand_target, target @ relation)
    assert result.to_record()["frame_policy"] == (
        "full_se3_no_table_normal_constraint")
