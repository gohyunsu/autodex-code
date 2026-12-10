import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]


def _module():
    path = HERE / "prepare_mvgotrack_view_ablation.py"
    spec = importlib.util.spec_from_file_location(
        "prepare_mvgotrack_view_ablation", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_view_ablation_replays_same_positions_and_grasp(tmp_path):
    module = _module()
    positions = {
        "schema": "precision_insertion_key_position_catalog_v1",
        "positions": [{
            "position_id": f"p{index}",
            "target_center_xy_robot_m": [.5 + .1 * (index % 2),
                                          .1 * (index // 2)],
            "pose_name": "upright",
            "candidate_id": "table/0/000",
            "replay_eligible": True,
            "grid_row": index // 2,
            "grid_column": index % 2,
        } for index in range(4)],
    }
    catalog = tmp_path / "positions.json"
    catalog.write_text(json.dumps(positions), encoding="utf-8")
    grasp = {
        "end_effector": "robotiq_2f85",
        "fixed_candidate": "table/0/000",
        "upright_adaptation": "top_down_pad",
        "relation_path": "/commissioned/relation.npz",
        "relation_sha256": "abc",
    }
    source = tmp_path / "source_campaign.json"
    source.write_text(json.dumps({"grasp_contract": grasp}),
                      encoding="utf-8")

    experiment = tmp_path / "experiment"
    experiment.mkdir()
    (experiment / "service.log").write_text("runner started\n")
    result = module.prepare(experiment, catalog, source)

    assert result["ordered_conditions"] == [
        "two_view_25322642_26053248",
        "one_view_25322642",
        "four_view_capture4",
    ]
    assert result["total_trials"] == 36
    reference = None
    for name, cameras in module.CONDITIONS:
        manifest = json.loads(Path(
            result["campaigns"][name]["campaign_root"],
            "campaign.json").read_text(encoding="utf-8"))
        assert manifest["tracker_camera_ids"] == list(cameras)
        assert manifest["initial_pose_perception_camera_policy"] == (
            "all_four_capture4_views")
        assert manifest["grasp_contract"] == grasp
        design = [(row["position_id"], row["repeat"],
                   row["target_center_xy_robot_m"])
                  for row in manifest["slots"]]
        if reference is None:
            reference = design
        assert design == reference
