"""Ordered campaign manifest and symmetry-aware target checks."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest


DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO))

from precision_insertion.campaign_key_normalization import (  # noqa: E402
    CampaignKeyNormalizer,
    campaign_pose_error,
    preserve_upright_source_gauge,
)


def _campaign_module():
    spec = spec_from_file_location(
        "precision_campaign_81", DEMO / "run_81_trial_campaign.py")
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _random_continuation_module():
    spec = spec_from_file_location(
        "precision_random_upright_continuation",
        DEMO / "run_random_upright_continuation.py")
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _grid_preflight_module():
    spec = spec_from_file_location(
        "precision_campaign_grid_preflight",
        DEMO / "preflight_upright_campaign_grid.py")
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_grasp_contract_binds_top_down_relation(tmp_path, monkeypatch):
    module = _campaign_module()
    relation = tmp_path / "relation.npz"
    relation.write_bytes(b"commissioned top-down relation")
    manifest = {"grasp_contract": {
        "end_effector": "robotiq_2f85",
        "fixed_candidate": "table/0/000",
        "upright_adaptation": "top_down_pad",
        "relation_path": str(relation.resolve()),
        "relation_sha256": module._sha256(relation),
    }}
    monkeypatch.setenv("PRECISION_ANALYTIC_GRASP_RELATION", str(relation))
    monkeypatch.setenv(
        "PRECISION_SAVED_GRASP_UPRIGHT_ADAPTATION", "top_down_pad")
    module.validate_grasp_contract(manifest)
    manifest["grasp_contract"]["relation_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="relation hash"):
        module.validate_grasp_contract(manifest)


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
        ["table/0/000"] * 3 + ["table/1/000"] * 6)
    assert len({(row["slot_index"], row["position_id"], row["pose_name"],
                row["repeat"]) for row in slots}) == 81


def test_upright_campaign_has_27_position_major_slots():
    module = _campaign_module()
    slots = module.build_slots(
        .4, -.3, .1, poses=module.UPRIGHT_POSES,
        campaign_tag="campaign27")
    assert len(slots) == 27
    assert [row["position_id"] for row in slots[:3]] == ["r0c0"] * 3
    assert [row["pose_name"] for row in slots] == ["upright"] * 27
    assert [row["repeat"] for row in slots[:6]] == [1, 2, 3, 1, 2, 3]
    assert slots[3]["position_id"] == "r0c1"
    assert all(row["candidate_id"] == "table/0/000" for row in slots)
    assert all(row["campaign_tag"] == "campaign27" for row in slots)


def test_upright_campaign_reuses_exact_matching_completed_slots(tmp_path):
    module = _campaign_module()
    source = module.new_manifest(
        tmp_path / "source", center_x=.4, center_y=-.3, spacing_m=.1)
    for index in range(3):
        source["slots"][index].update({
            "status": "completed",
            "force_limit_exceeded": index == 1,
            "smooth_insertion": index != 1,
            "evidence": {"attempt_dir": f"attempt_{index}"},
            "launch_attempts": [{"completed_physical_trial": True}],
        })
    # A completed lying slot must not enter an upright-only campaign.
    source["slots"][3]["status"] = "completed"
    manifest = module.new_manifest(
        tmp_path / "target", center_x=.4, center_y=-.3, spacing_m=.1,
        poses=module.UPRIGHT_POSES, campaign_tag="campaign27")
    source_path = tmp_path / "source" / "campaign.json"
    assert module.import_completed_slots(
        manifest, source, source_path=source_path) == 3
    assert [row["status"] for row in manifest["slots"][:4]] == (
        ["completed", "completed", "completed", "pending"])
    assert manifest["slots"][1]["force_limit_exceeded"] is True
    assert manifest["slots"][0]["imported_from"] == {
        "campaign_manifest": str(source_path), "source_slot_index": 0,
        "source_position_id": "r0c0"}


def test_upright_campaign_reuses_same_metric_target_after_grid_translation(
        tmp_path):
    module = _campaign_module()
    source = module.new_manifest(
        tmp_path / "source", center_x=.386, center_y=-.34, spacing_m=.1)
    # Provisional r0c0 is (.286, -.44).
    for index in range(3):
        source["slots"][index].update({
            "status": "completed",
            "evidence": {"attempt_dir": f"attempt_{index}"},
        })
    # After translating the grid left, the same metric target is final r0c2.
    target = module.new_manifest(
        tmp_path / "target", center_x=.186, center_y=-.34, spacing_m=.1,
        poses=module.UPRIGHT_POSES, campaign_tag="campaign27")
    source_path = tmp_path / "source" / "campaign.json"
    assert module.import_completed_slots(
        target, source, source_path=source_path) == 3
    imported = target["slots"][6:9]
    assert all(row["status"] == "completed" for row in imported)
    assert all(row["position_id"] == "r0c2" for row in imported)
    assert all(row["imported_from"]["source_position_id"] == "r0c0"
               for row in imported)


def test_upright_grid_preflight_deduplicates_repeats(tmp_path):
    campaign = _campaign_module()
    preflight = _grid_preflight_module()
    manifest = campaign.new_manifest(
        tmp_path, center_x=.4, center_y=-.3, spacing_m=.1,
        poses=campaign.UPRIGHT_POSES, campaign_tag="campaign27")
    rows = preflight._grid_positions(manifest)
    assert len(rows) == 9
    assert [row["position_id"] for row in rows] == [
        "r0c0", "r0c1", "r0c2", "r1c0", "r1c1", "r1c2",
        "r2c0", "r2c1", "r2c2"]


def test_upright_grid_preflight_accepts_four_position_ablation():
    preflight = _grid_preflight_module()
    slots = []
    for row in range(2):
        for column in range(2):
            for repeat in range(3):
                slots.append({
                    "position_id": f"r{row}c{column}",
                    "grid_row": row, "grid_column": column,
                    "target_center_xy_robot_m": [
                        .5 + .1 * column, -.05 + .1 * row],
                    "pose_name": "upright", "repeat": repeat + 1,
                })
    rows = preflight._grid_positions({"poses": ["upright"], "slots": slots})
    assert len(rows) == 4
    assert [row["position_id"] for row in rows] == [
        "r0c0", "r0c1", "r1c0", "r1c1"]


def test_upright_grid_preflight_excludes_every_other_candidate():
    module = _grid_preflight_module()
    catalog = {"candidates": [
        {"key": ["table", "0", "000"], "eligible": True},
        {"key": ["table", "0", "008"], "eligible": True},
        {"key": ["table", "1", "000"], "eligible": False},
    ]}
    assert module._fixed_candidate_attempted(catalog, "table/0/000") == (
        ("table", "0", "008"),)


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
    assert manifest["slots"][1]["candidate_id"] == "table/0/000"
    assert manifest["candidate_policy"]["upright"] == "table/0/000"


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


def test_upright_relocation_preserves_source_gauge_and_target_center():
    yaw = np.deg2rad(37.0)
    measured = np.eye(4)
    measured[:3, :3] = np.asarray([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    measured[:3, 3] = [.55, -.02, .04]
    target = np.eye(4)
    target[:3, :3] = np.diag([1.0, -1.0, -1.0])
    target[:3, 3] = [.48, .08, .08]

    gauged = preserve_upright_source_gauge(
        measured_pose_robot=measured,
        target_pose_robot=target,
        table_normal_robot=np.asarray([0.0, 0.0, 1.0]))

    expected_rotation = measured[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    target_center = target[:3, :3] @ np.asarray([0.0, 0.0, .04]) + target[:3, 3]
    gauged_center = gauged[:3, :3] @ np.asarray([0.0, 0.0, .04]) + gauged[:3, 3]
    assert np.allclose(gauged[:3, :3], expected_rotation)
    assert np.allclose(gauged_center, target_center)
    assert np.allclose(gauged[:3, :3][:, 2], target[:3, :3][:, 2])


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


def test_campaign_normalizer_reuses_tracking_support_release(
        tmp_path, monkeypatch):
    module = sys.modules[CampaignKeyNormalizer.__module__]
    target = np.eye(4)
    target[0, 3] = .1
    captured = {}

    monkeypatch.setattr(
        module, "campaign_target_pose",
        lambda **_kwargs: ("000", target.copy()))
    monkeypatch.setattr(
        module, "plan_original_pose_restoration",
        lambda **kwargs: (
            captured.update(kwargs) or SimpleNamespace(status="unavailable"),
            {}))
    monkeypatch.setattr(
        module, "session_support_plane_robot",
        lambda _calibration: (np.asarray([0.0, 0.0, 1.0]), 0.0))
    report = tmp_path / "report"
    report.mkdir()
    monkeypatch.setattr(
        module, "write_repose_preflight_artifacts",
        lambda **_kwargs: report)

    runner = SimpleNamespace(
        shared_root=tmp_path, mode=object(), calibration=object(),
        catalog={}, output_dir=tmp_path)
    normalizer = CampaignKeyNormalizer(
        live=SimpleNamespace(opened=SimpleNamespace(runner=runner)),
        planner=object(), executor=object(), clear_view=object(),
        read_state=object(), limits=SimpleNamespace(),
        motion_interlock=lambda: True,
        capture_parameters={"max_key_state_skew_s": .1},
        return_parameters={
            "release_height_m": 0.0,
            "minimum_release_key_clearance_m": .005,
        },
        landing_parameters={
            "max_pose_error_deg": 10.,
            "minimum_rest_socket_clearance_m": .005,
            "minimum_board_edge_clearance_m": 0.,
        },
        pose_name="upright", center_xy_robot_m=(.1, 0.),
        preferred_transfer_goal_arm_q=np.linspace(-0.3, 0.3, 7))
    monkeypatch.setattr(
        normalizer, "_measured_pose", lambda *_args: np.eye(4))
    observed = SimpleNamespace(
        observation=SimpleNamespace(
            pose_world=np.eye(4), capture_id="key_001"),
        state=SimpleNamespace(
            full_q=np.zeros(13), sample_timestamp_s=1.))

    with pytest.raises(RuntimeError, match="campaign key placement unavailable"):
        normalizer(observed)

    assert captured["release_height_m"] == 0.0
    assert captured["release_height_candidates_m"] == (0.0,)
    assert np.array_equal(
        captured["preferred_transfer_goal_arm_q"],
        np.linspace(-0.3, 0.3, 7))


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
    (run_dir / "action_loop_result.json").write_text(json.dumps({
        "status": "success",
    }) + "\n")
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
    (attempt / "socket_release_execution.json").write_text("{}\n")
    (attempt / "unlabeled_terminal_reset.json").write_text("{}\n")
    binding = {"key_capture_id": "key_capture"}
    (attempt / "preflight_binding.json").write_text(json.dumps(binding))
    for folder in ("lift_assessments/000", "preinsert_assessments/000",
                   "released_insertion_assessments/000"):
        report = attempt / folder / "report.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({
            "model": "motion_only_no_label",
            "evidence": "image inference skipped",
        }))
    for phase in ("after_lift", "preinsert", "final_clear_view"):
        images = attempt / phase / "images"
        images.mkdir(parents=True)
        for camera in range(4):
            (images / f"{camera}.png").write_bytes(b"image")
    initial = run_dir / "key_captures/key_capture/initial_tabletop/images"
    initial.mkdir(parents=True)
    for camera in range(4):
        (initial / f"{camera}.png").write_bytes(b"image")
    (run_dir / "frozen_session_calibration.json").write_text("{}\n")
    normalization = run_dir / "campaign_key_normalization"
    normalization.mkdir()
    (normalization / "check_000.json").write_text(json.dumps({
        "accepted": True,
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


def test_historical_launch_failures_do_not_exhaust_new_resume(tmp_path,
                                                               monkeypatch):
    module = _campaign_module()
    root = tmp_path / "campaign"
    root.mkdir()
    manifest = module.new_manifest(
        root, center_x=.4, center_y=-.3, spacing_m=.1)
    manifest["slots"][0]["launch_attempts"] = [
        {"completed_physical_trial": False, "evidence": {}}
        for _ in range(19)]
    module._atomic_json(root / "campaign.json", manifest)
    calls = []
    cleanups = []

    def fake_run(slot, campaign_root, *, system_profile,
                     endpoint_catalog=None, record_video=True,
                     alignment_condition="mvgotrack"):
        calls.append(slot["slot_index"])
        return {"completed_physical_trial": False,
                "evidence": {"recording_receipt": str(
                    tmp_path / f"receipt_{len(calls)}.json")},
                "exit_code": 1}

    monkeypatch.setattr(module, "run_slot", fake_run)
    monkeypatch.setattr(
        module, "discard_incomplete_attempt_recording",
        lambda receipt: cleanups.append(receipt) or {"status": "deleted"})
    assert module.main([
        "resume", "--campaign-root", str(root),
        "--max-launch-retries", "2", "--no-archive-between-trials"]) == 2
    assert calls == [0, 0]
    assert cleanups == [tmp_path / "receipt_1.json",
                        tmp_path / "receipt_2.json"]
    saved = json.loads((root / "campaign.json").read_text())
    assert len(saved["slots"][0]["launch_attempts"]) == 21


def test_incomplete_recording_cleanup_deletes_only_managed_run(tmp_path,
                                                               monkeypatch):
    module = _campaign_module()
    receipt = tmp_path / "recording_ref.json"
    receipt.write_text(json.dumps({
        "run_id": "campaign81_failed_attempt",
        "remote_host": "capture4@camera-host",
        "remote_directory": (
            "/home/capture4/precision_insertion_capture4_20261027/recordings/"
            "20261130/campaign81_failed_attempt"),
    }))
    commands = []
    monkeypatch.setattr(
        module.subprocess, "run",
        lambda command, **kwargs: commands.append(command))
    result = module.discard_incomplete_attempt_recording(receipt)
    assert result["status"] == (
        "incomplete_recording_deleted_without_nas_upload")
    assert commands == [[
        "ssh", "-p", "77", "-o", "BatchMode=yes",
        "capture4@camera-host", "rm", "-rf", "--",
        "/home/capture4/precision_insertion_capture4_20261027/recordings/"
        "20261130/campaign81_failed_attempt",
    ]]


def test_reconcile_refreshes_legacy_completed_slot_from_disk(tmp_path):
    module = _campaign_module()
    manifest = module.new_manifest(
        tmp_path / "campaign", center_x=.4, center_y=-.3, spacing_m=.1)
    slot = manifest["slots"][0]
    slot["status"] = "completed"
    slot["evidence"] = {"legacy": True}
    slot["launch_attempts"] = [{
        "completed_physical_trial": True,
        "evidence": {"run_dir": str(tmp_path / "missing"),
                     "recording_receipt": str(tmp_path / "receipt.json")},
    }]
    assert module.reconcile_completed_launches(manifest)
    assert slot["status"] == "pending"
    assert "evidence" not in slot


def test_local_only_campaign_does_not_need_archive_reconciliation(tmp_path):
    module = _campaign_module()
    manifest = module.new_manifest(
        tmp_path, center_x=.4, center_y=-.3, spacing_m=.1)
    assert module.has_pending_required_archives(manifest) is False
    slot = manifest["slots"][0]
    slot["status"] = "completed"
    slot["launch_attempts"] = [{
        "completed_physical_trial": True,
        "execution_contract": {"post_trial_archive_required": False},
    }]
    assert module.has_pending_required_archives(manifest) is False


def test_completed_trial_archive_is_retried_before_new_motion(tmp_path,
                                                              monkeypatch):
    module = _campaign_module()
    manifest = module.new_manifest(
        tmp_path, center_x=.4, center_y=-.3, spacing_m=.1)
    slot = manifest["slots"][0]
    slot["status"] = "completed"
    slot["launch_attempts"] = [{
        "completed_physical_trial": True,
        "execution_contract": {"post_trial_archive_required": True},
        "evidence": {"recording_receipt": str(tmp_path / "receipt.json")},
        "post_trial_archive": {"status": "archive_error_source_preserved"},
    }]
    assert module.has_pending_required_archives(manifest) is True
    monkeypatch.setattr(module, "archive_recording_after_trial", lambda *_: {
        "status": module.ARCHIVE_SUCCESS,
    })
    changed, failures = module.reconcile_required_archives(
        manifest, tmp_path / "nas")
    assert changed and not failures
    assert slot["launch_attempts"][0]["post_trial_archive"]["status"] == (
        module.ARCHIVE_SUCCESS)


def test_random_continuation_repeats_one_ik_position_three_times(tmp_path):
    module = _random_continuation_module()
    xy = module.sample_xy(20261201, 3, [.3, .5, -.25, -.05])
    assert xy == module.sample_xy(20261201, 3, [.3, .5, -.25, -.05])
    assert .3 <= xy[0] <= .5
    assert -.25 <= xy[1] <= -.05
    record = module.manifest(
        tmp_path, position_index=4, sample_index=3, xy=xy)
    assert record["expected_trials"] == 3
    assert [slot["repeat"] for slot in record["slots"]] == [1, 2, 3]
    assert len({tuple(slot["target_center_xy_robot_m"])
                for slot in record["slots"]}) == 1
    assert all(slot["candidate_id"] == "table/0/000"
               for slot in record["slots"])
    assert record["socket_policy"].startswith("fresh_pretrial_measurement")
    assert record["video_recording_policy"].startswith("disabled_for_additional")
