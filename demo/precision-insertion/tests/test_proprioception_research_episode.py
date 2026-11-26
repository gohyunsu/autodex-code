import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from precision_insertion.proprioception_research_episode import (
    adapt_proprioception_episode,
)


SCHEMA = json.loads((Path(__file__).resolve().parents[1] /
                     "config/research_episode.schema.json").read_text())


def _report(tmp_path: Path) -> Path:
    path = tmp_path / "seed_32001.json"
    path.write_text(json.dumps({
        "schema": "blind_assembly_stable_seated_evaluation_v1",
        "checkpoint": "/models/checkpoint_200.pt",
        "checkpoint_sha256": "b" * 64,
        "task_config_sha256": "a" * 64,
        "model_build_manifest": "/models/model_build_manifest.json",
        "criterion": {
            "minimum_insertion_depth_m": 0.02,
            "passive_hold_seconds": 0.5,
            "required_consecutive_hold_steps": 25,
            "policy_hz": 50,
        },
        "episodes": [
            {
                "seed": 32001,
                "success": True,
                "policy_success": True,
                "steps": 50,
                "initial_insertion_depth_m": -0.002,
                "initial_radial_offset_m": 0.009,
                "initial_tilt_deg": 4.0,
                "final_depth_m": 0.021,
                "final_radial_offset_m": 0.003,
                "final_tilt_deg": 3.0,
                "action_sha256": "c" * 64,
            },
            {
                "seed": 32002,
                "success": False,
                "policy_success": False,
                "steps": 250,
                "initial_insertion_depth_m": -0.001,
                "initial_radial_offset_m": 0.008,
                "initial_tilt_deg": 2.0,
                "final_depth_m": 0.001,
                "final_radial_offset_m": 0.02,
                "final_tilt_deg": 1.0,
            },
        ],
    }), encoding="utf-8")
    return path


def _adapt(path: Path, index: int) -> dict:
    return adapt_proprioception_episode(
        path,
        index,
        method_name="proprioception_ppo",
        method_version="gap5_u200",
        split="development",
        task_variant="cylinder_gap_5mm_contact_start",
        object_id="cylinder_key_r15_h80",
        target_id="cylinder_socket_gap5",
        clearance_mm=5.0,
        target_pose_id="randomized_socket_pose",
        geometry_split="fixed_cylinder_undergraduate",
        geometry_generalization_contract="seen_geometry",
        symmetry_group="D_infinity",
        attachment="randomized_grasp",
    )


def test_success_record_is_schema_valid_and_does_not_claim_pick_transfer(tmp_path):
    record = _adapt(_report(tmp_path), 0)

    Draft202012Validator(
        SCHEMA, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(record)
    assert record["episode"]["started_at"] is None
    assert [phase["status"] for phase in record["episode"]["phases"][:4]] == [
        "not_applicable", "not_applicable", "not_applicable", "not_applicable"]
    assert record["outcome"]["label_source"] == "simulation"
    assert record["outcome"]["task_success"] is True
    assert record["metrics"]["time_to_success_s"] == 1.0
    assert record["observations"]["initial_task_state"]["coordinates"][
        "radial_norm_m"] == 0.009


def test_failure_is_contact_stage_failure_not_visual_or_planning_claim(tmp_path):
    record = _adapt(_report(tmp_path), 1)

    Draft202012Validator(SCHEMA).validate(record)
    assert record["outcome"]["primary_category"] == (
        "contact_search_or_jam_failure")
    assert record["outcome"]["success_followed_by_instability"] is False
    assert record["metrics"]["time_to_success_s"] is None


def test_adapter_rejects_unknown_evaluator_schema(tmp_path):
    path = _report(tmp_path)
    payload = json.loads(path.read_text())
    payload["schema"] = "unknown"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported proprioception report"):
        _adapt(path, 0)
