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

def test_holder_role_identity_uses_direct_multiview_mask_overlap(tmp_path):
    import cv2
    import numpy as np
    import capture_bread_scene

    camera_ids = ("a", "b")
    for role in ("source_holder", "target_holder"):
        (tmp_path / role).mkdir()
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[4:16, 5:15] = 255
    for serial in camera_ids:
        cv2.imwrite(
            str(tmp_path / "source_holder" / f"{serial}_mask.png"), mask)
        cv2.imwrite(
            str(tmp_path / "target_holder" / f"{serial}_mask.png"), mask)
    same = capture_bread_scene._holder_role_identity_diagnostic(
        evidence_root=tmp_path, camera_ids=camera_ids)
    assert same["all_views_same_instance"] is True
    shifted = np.roll(mask, 8, axis=1)
    cv2.imwrite(str(tmp_path / "target_holder" / "b_mask.png"), shifted)
    distinct = capture_bread_scene._holder_role_identity_diagnostic(
        evidence_root=tmp_path, camera_ids=camera_ids)
    assert distinct["all_views_same_instance"] is False
    assert distinct["table_or_support_constraint"] is False

def test_holder_roles_follow_nearest_measured_seated_relation():
    import numpy as np
    import capture_bread_scene

    def pose(x):
        value = np.eye(4)
        value[0, 3] = x
        return value

    objects = {
        "bread": {"pose_robot": pose(0.0).tolist()},
        "source_holder": {"pose_robot": pose(0.5).tolist()},
        "target_holder": {"pose_robot": pose(0.0).tolist()},
    }
    diagnostic = capture_bread_scene._assign_holder_roles_by_bread(
        objects=objects, holder_from_bread_seated=np.eye(4))
    assert diagnostic["swapped"] is True
    assert objects["source_holder"]["assigned_from_prompt_role"] == (
        "target_holder")
    assert objects["target_holder"]["assigned_from_prompt_role"] == (
        "source_holder")
    assert diagnostic["table_or_support_constraint"] is False
