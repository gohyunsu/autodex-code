import json
from pathlib import Path

from finalize_runtime_assets import build_runtime_status, write_runtime_status


def _geometry(root: Path):
    (root / "object_processing/bread_slice_rigid_v1/processed_data/mesh").mkdir(parents=True)
    (root / "object_processing/bread_slice_stand_v1/processed_data/mesh").mkdir(parents=True)
    (root / "object_processing/bread_slice_rigid_v1/processed_data/mesh/coacd.obj").write_text("v 0 0 0\n")
    (root / "object_processing/bread_slice_stand_v1/processed_data/mesh/static_collision.obj").write_text("v 0 0 0\n")
    (root / "bread_transfer_task.json").write_text("{}")
    (root / "validation_report.json").write_text(json.dumps({"pass": True}))


def test_status_requires_both_foundpose_representations(tmp_path: Path):
    _geometry(tmp_path)
    assert not build_runtime_status(tmp_path)["runtime_code_ready"]
    for name in ("bread_slice_rigid_v1", "bread_slice_stand_v1"):
        path = tmp_path / f"foundpose_assets/{name}/object_repre/v1/{name}/1/repre.pth"
        path.parent.mkdir(parents=True)
        path.write_bytes(name.encode())
    status = write_runtime_status(tmp_path)
    assert status["runtime_code_ready"]
    assert json.loads((tmp_path / "asset_manifest.json").read_text())["schema_version"] == 2
    generation = json.loads((tmp_path / "GENERATION_REQUIRED.json").read_text())
    assert generation["status"] == "runtime_assets_complete_physical_validation_required"


def test_runtime_prompts_are_role_specific_object_only():
    config_path = Path(__file__).resolve().parents[1] / "config/runtime_v1.json"
    config = json.loads(config_path.read_text())
    prompts = {role: row["sam_prompt"] for role, row in config["objects"].items()}
    assert len(set(prompts.values())) == 3
    assert prompts["bread"] == "slice of bread"
    assert prompts["source_holder"] == (
        "white plastic bread holder directly touching and surrounding the "
        "bread slice; holder only, exclude the bread")
    assert prompts["target_holder"] == (
        "empty white plastic bread holder separated from the bread slice; "
        "holder only")
    assert all("board" not in prompt.lower() for prompt in prompts.values())


def test_scene_capture_measures_bread_and_both_holders_independently():
    import capture_bread_scene

    assert capture_bread_scene._MEASURED_ROLES == (
        "bread", "source_holder", "target_holder")
