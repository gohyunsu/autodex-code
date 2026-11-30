"""Ordered campaign manifest and symmetry-aware target checks."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import sys

import numpy as np
import pytest


DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO))

from precision_insertion.campaign_key_normalization import (  # noqa: E402
    campaign_pose_error,
)


def _campaign_module():
    spec = spec_from_file_location(
        "precision_campaign_81", DEMO / "run_81_trial_campaign.py")
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_campaign_finishes_position_before_advancing():
    module = _campaign_module()
    slots = module.build_slots(.4, -.3, .1)
    assert len(slots) == 81
    assert [row["position_id"] for row in slots[:9]] == ["r0c0"] * 9
    assert [row["pose_name"] for row in slots[:9]] == (
        ["upright"] * 3 + ["lying_x"] * 3 + ["lying_y"] * 3)
    assert [row["repeat"] for row in slots[:9]] == [1, 2, 3] * 3
    assert slots[9]["position_id"] == "r0c1"
    assert [row["candidate_id"] for row in slots[:9]] == (
        ["table/0/001"] * 3 + ["table/1/000"] * 6)
    assert len({(row["slot_index"], row["position_id"], row["pose_name"],
                row["repeat"]) for row in slots}) == 81


def test_candidate_policy_migration_preserves_completed_evidence(tmp_path):
    module = _campaign_module()
    manifest = module.new_manifest(
        tmp_path, center_x=.4, center_y=-.3, spacing_m=.1)
    manifest["slots"][0]["status"] = "completed"
    manifest["slots"][0]["candidate_id"] = "historical/completed"
    manifest["slots"][1]["candidate_id"] = "provisional/unreachable"
    manifest["candidate_policy"]["upright"] = "provisional/unreachable"
    assert module.reconcile_pending_candidate_policy(manifest)
    assert manifest["slots"][0]["candidate_id"] == "historical/completed"
    assert manifest["slots"][1]["candidate_id"] == "table/0/001"
    assert manifest["candidate_policy"]["upright"] == "table/0/001"


def test_cylinder_axis_error_is_end_exchange_symmetric():
    target = np.eye(4)
    target[:3, 3] = [.3, -.2, .1]
    measured = target.copy()
    measured[:3, :3] = np.diag([1., -1., -1.])
    measured[:3, 3] += np.asarray([0., 0., .08])
    result = campaign_pose_error(
        measured_pose_robot=measured, target_pose_robot=target,
        pose_name="upright")
    assert result["axis_error_deg"] == pytest.approx(0.)
    assert result["center_xy_error_m"] == pytest.approx(0.)


def test_campaign_records_distinct_lying_orientations():
    x_pose = np.eye(4)
    x_pose[:3, :3] = np.asarray([[0., 0., 1.],
                                [0., 1., 0.],
                                [-1., 0., 0.]])
    y_pose = np.eye(4)
    y_pose[:3, :3] = np.asarray([[1., 0., 0.],
                                [0., 0., 1.],
                                [0., -1., 0.]])
    result = campaign_pose_error(
        measured_pose_robot=x_pose, target_pose_robot=y_pose,
        pose_name="lying_y")
    assert result["axis_error_deg"] == pytest.approx(90.)


def test_campaign_binds_attempt_from_sibling_episode_store(tmp_path):
    module = _campaign_module()
    object_root = tmp_path / "precision_key"
    run_dir = object_root / "_pipeline_runs" / "campaign_slot"
    run_dir.mkdir(parents=True)
    attempt = object_root / "attempt_abc"
    attempt.mkdir()
    (attempt / "result.json").write_text(json.dumps({
        "session_run": str(run_dir / "session_run.json"),
        "last_event_at_s": 12.0,
    }))
    assert module._latest_attempt(run_dir) == attempt


def test_reconcile_completed_launches_credits_saved_physical_trial(tmp_path):
    module = _campaign_module()
    manifest = module.new_manifest(
        tmp_path / "campaign", center_x=.4, center_y=-.3, spacing_m=.1)
    object_root = tmp_path / "precision_key"
    run_dir = object_root / "_pipeline_runs" / "campaign_slot"
    run_dir.mkdir(parents=True)
    (run_dir / "action_loop_result.json").write_text("{}\n")
    attempt = object_root / "attempt_abc"
    attempt.mkdir()
    (attempt / "result.json").write_text(json.dumps({
        "session_run": str(run_dir / "session_run.json"),
        "last_event_at_s": 12.0,
    }))
    (attempt / "insertion_force_quality.json").write_text(json.dumps({
        "force_limit_exceeded": False,
        "smooth_insertion": True,
    }))
    receipt = tmp_path / "receipts" / "campaign_slot" / "recording_ref.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("{}\n")
    slot = manifest["slots"][0]
    slot["status"] = "running"
    slot["launch_attempts"].append({
        "completed_physical_trial": False,
        "evidence": {
            "run_dir": str(run_dir),
            "recording_receipt": str(receipt),
        },
    })
    assert module.reconcile_completed_launches(manifest)
    assert slot["status"] == "completed"
    assert slot["force_limit_exceeded"] is False
    assert slot["smooth_insertion"] is True
    assert slot["launch_attempts"][0]["completed_physical_trial"] is True
