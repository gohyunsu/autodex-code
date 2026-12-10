#!/usr/bin/env python3
"""Run/resume the ordered 9-position × 3-pose × 3-repeat campaign.

Each slot launches one independent live session.  This intentionally measures
the socket at session startup, writes only to local SSD during execution,
uses the pose-specific fixed Robotiq grasp, skips VLM labels, records force
quality independently, and requests successful seated-key extraction.  The
campaign target hook in the live pipeline freshly perceives and, when needed,
repositions the key before tracking and insertion planning.
"""

from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LEGACY_SCHEMA = "precision_insertion_zerodex_81_campaign_v1"
SCHEMA = "precision_insertion_zerodex_campaign_v2"
POSES = (("upright", "table/0/000"),
         ("lying_x", "table/1/000"),
         ("lying_y", "table/1/000"))
UPRIGHT_POSES = (("upright", "table/0/000"),)
POSE_CANDIDATES = dict(POSES)
ARCHIVE_SUCCESS = "archived_verified_source_deleted"
ALIGNMENT_CONDITIONS = {
    "mvgotrack": {
        "experiment_profile": "mvgotrack_axis_alignment_capture4.env.sh",
        "xy_estimator": "mvgotrack",
        "held_key_tracking": "mvgotrack_continuous_6d",
        "preinsertion_correction": "mvgotrack_socket_axis_xy_and_tilt",
    },
    "nominal_direct": {
        "experiment_profile":
            "alignment_ablation_nominal_direct_capture4.env.sh",
        "xy_estimator": "none",
        "held_key_tracking": "disabled",
        "preinsertion_correction": "disabled_direct_nominal_insertion",
    },
    "sam_half_ellipse": {
        "experiment_profile":
            "alignment_ablation_sam_half_ellipse_capture4.env.sh",
        "xy_estimator": "sam_half_ellipse",
        "held_key_tracking": "disabled",
        "preinsertion_correction":
            "saved_preinsert_multiview_sam_half_ellipse_xy_and_tilt",
    },
}


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(
        payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)


def build_slots(center_x: float, center_y: float, spacing_m: float, *,
                poses=POSES, campaign_tag: str = "campaign81") -> list[dict]:
    slots = []
    index = 0
    # Finish all 3 poses × 3 repeats at one location before advancing.
    for row, dy in enumerate((-spacing_m, 0., spacing_m)):
        for column, dx in enumerate((-spacing_m, 0., spacing_m)):
            position_id = f"r{row}c{column}"
            for pose_name, candidate in poses:
                for repeat in range(1, 4):
                    slots.append({
                        "slot_index": index,
                        "position_id": position_id,
                        "grid_row": row, "grid_column": column,
                        "target_center_xy_robot_m": [
                            center_x + dx, center_y + dy],
                        "pose_name": pose_name,
                        "repeat": repeat,
                        "candidate_id": candidate,
                        "campaign_tag": campaign_tag,
                        "status": "pending",
                        "launch_attempts": [],
                    })
                    index += 1
    expected = 9 * len(poses) * 3
    if len(slots) != expected:
        raise AssertionError(f"campaign must contain exactly {expected} slots")
    return slots


def new_manifest(root: Path, *, center_x: float, center_y: float,
                 spacing_m: float, poses=POSES,
                 campaign_tag: str = "campaign81") -> dict:
    poses = tuple(poses)
    if not poses or len({name for name, _ in poses}) != len(poses):
        raise ValueError("campaign poses must be nonempty and unique")
    expected_trials = 9 * len(poses) * 3
    return {
        "schema": (LEGACY_SCHEMA if poses == POSES and
                   campaign_tag == "campaign81" else SCHEMA),
        "campaign_tag": campaign_tag,
        "expected_trials": expected_trials,
        "campaign_root": str(root),
        "created_at_s": time.time(),
        "updated_at_s": time.time(),
        "order": "position_then_pose_then_repeat",
        "grid": {"shape": [3, 3], "spacing_m": spacing_m,
                 "center_xy_robot_m": [center_x, center_y]},
        "poses": [name for name, _ in poses],
        "repeats_per_pose": 3,
        "label_policy": "no_vlm_or_manual_labels_during_execution",
        "force_policy": (
            "force_limit_exceeded_recorded_separately_release_and_continue"),
        "socket_policy": "fresh_session_measurement_every_slot",
        "candidate_policy": {
            **dict(poses), "fixed_within_pose": True,
        },
        "slots": build_slots(
            center_x, center_y, spacing_m, poses=poses,
            campaign_tag=campaign_tag),
    }


def reconcile_pending_candidate_policy(manifest: dict) -> bool:
    """Apply the configured fixed candidates only to unfinished slots.

    This permits a commissioned fixed candidate to replace an unreachable
    provisional candidate without rewriting evidence from completed trials.
    """
    changed = False
    policy = manifest.setdefault("candidate_policy", {})
    configured_poses = tuple(manifest.get("poses", ()))
    for pose_name in configured_poses:
        candidate_id = POSE_CANDIDATES[pose_name]
        if policy.get(pose_name) != candidate_id:
            policy[pose_name] = candidate_id
            changed = True
    if policy.get("fixed_within_pose") is not True:
        policy["fixed_within_pose"] = True
        changed = True
    for slot in manifest["slots"]:
        if slot["status"] == "completed":
            continue
        candidate_id = POSE_CANDIDATES[slot["pose_name"]]
        if slot.get("candidate_id") != candidate_id:
            slot["candidate_id"] = candidate_id
            changed = True
    return changed


def validate_grasp_contract(manifest: dict) -> None:
    """Bind a replay campaign to its commissioned physical upright grasp."""
    contract = manifest.get("grasp_contract")
    if contract is None:
        return
    if (contract.get("end_effector") != "robotiq_2f85" or
            contract.get("fixed_candidate") != "table/0/000" or
            contract.get("upright_adaptation") != "top_down_pad"):
        raise ValueError(
            "campaign grasp contract is not the commissioned top-down grasp")
    relation = Path(os.environ.get(
        "PRECISION_ANALYTIC_GRASP_RELATION", "")).expanduser()
    if not relation.is_file():
        raise FileNotFoundError("campaign grasp relation is not configured")
    if str(relation.resolve()) != contract.get("relation_path"):
        raise ValueError(
            "configured grasp relation differs from campaign contract")
    if _sha256(relation) != contract.get("relation_sha256"):
        raise ValueError(
            "configured grasp relation hash differs from campaign contract")
    if (os.environ.get("PRECISION_SAVED_GRASP_UPRIGHT_ADAPTATION") !=
            "top_down_pad"):
        raise ValueError("campaign requires top_down_pad upright adaptation")


def import_completed_slots(manifest: dict, source: dict, *,
                           source_path: Path) -> int:
    """Reuse matching completed physical trials without copying artifacts.

    The source manifest remains immutable.  A slot is reusable only when its
    grid identity, pose, repeat, metric target and fixed candidate are exactly
    the same as the new campaign contract.
    """
    # A grid can be translated after an IK audit.  In that case a physical
    # target which was r0c0 in the provisional grid may be r0c2 in the final
    # grid.  The cell label is only ordering metadata; the metric target,
    # pose, repeat and commissioned grasp define whether evidence is reusable.
    def evidence_key(row: dict):
        xy = row.get("target_center_xy_robot_m")
        if not isinstance(xy, list) or len(xy) != 2:
            return None
        return (row.get("pose_name"), row.get("repeat"),
                row.get("candidate_id"), tuple(xy))

    source_slots = {}
    for row in source.get("slots", ()):
        if row.get("status") != "completed":
            continue
        key = evidence_key(row)
        if key is not None:
            source_slots[key] = row
    imported = 0
    for slot in manifest["slots"]:
        key = evidence_key(slot)
        old = source_slots.get(key)
        if old is None:
            continue
        for name in ("launch_attempts", "force_limit_exceeded",
                     "smooth_insertion", "evidence"):
            if name in old:
                slot[name] = copy.deepcopy(old[name])
        slot["status"] = "completed"
        slot["imported_from"] = {
            "campaign_manifest": str(source_path),
            "source_slot_index": old.get("slot_index"),
            "source_position_id": old.get("position_id"),
        }
        imported += 1
    if imported:
        manifest.setdefault("imports", []).append({
            "campaign_manifest": str(source_path),
            "completed_slots_reused": imported,
            "imported_at_s": time.time(),
        })
    return imported


def _latest_attempt(run_dir: Path) -> Path | None:
    # Session artifacts live below ``_pipeline_runs/<tag>``, while AutoDex's
    # episode store places ``attempt_<uuid>`` beside ``_pipeline_runs``.  The
    # first campaign implementation searched inside the session directory,
    # so a physically completed run was not credited and the same slot was
    # launched again.  Bind an attempt by its immutable ``session_run`` path.
    direct = sorted(
        path for path in run_dir.glob("attempt_*") if path.is_dir())
    if direct:
        return direct[-1]
    object_root = run_dir.parent.parent
    matches = []
    expected = run_dir.resolve()
    for result_path in object_root.glob("attempt_*/result.json"):
        result = _read_json(result_path)
        if not result or not result.get("session_run"):
            continue
        session = Path(result["session_run"]).expanduser()
        session_dir = session.parent if session.name == "session_run.json" else session
        try:
            same_run = session_dir.resolve() == expected
        except OSError:
            same_run = False
        if same_run:
            matches.append((float(result.get("last_event_at_s", 0.)),
                            result_path.parent))
    return max(matches)[1] if matches else None


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _socket_pose(path: Path) -> np.ndarray:
    record = json.loads(path.read_text(encoding="utf-8"))
    pose = np.asarray(record["socket_pose_robot"], dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"invalid socket pose: {path}")
    return pose


def prepare_socket_for_slot(
    slot: dict, campaign_root: Path, *, system_profile: Path,
    endpoint_catalog: Path | None, nominal_calibration: Path,
    relocation_target_calibration: Path, relocation_threshold_mm: float,
    relocation_robot_config: Path, relocation_shared_root: Path,
) -> dict:
    """Measure and, when needed, return the socket to nominal XY.

    This is an experiment-layout operation, not a task-success label. The
    ordinary live slot still performs its own fresh socket measurement after
    this hook. A key may remain on the table during this socket-only capture.
    """
    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = campaign_root / "socket_positioning" / (
        f"s{slot['slot_index']:03d}_{slot['position_id']}_{stamp}")
    capture = root / "measurement"
    root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env.update({
        "PRECISION_SYSTEM_PROFILE": str(system_profile),
        "PRECISION_END_EFFECTOR": "robotiq_2f85",
        "PRECISION_ATTACH_CAMERAS":
            os.environ.get("PRECISION_ATTACH_CAMERAS", "0"),
        # Every slot uses the same capture basename ("measurement"). Keep
        # its crash-persistent local trace under this slot's unique root so a
        # prior attempt cannot collide with a later unattended retry.
        "PRECISION_TIMING_LOCAL_ROOT": str(root / "local_timing"),
    })
    if endpoint_catalog is not None:
        env["PRECISION_ENDPOINT_CATALOG"] = str(
            endpoint_catalog.expanduser().resolve())
    command = [
        "bash", str(HERE / "run_zerodex_capture4.sh"), "--camera-only",
        "--output-dir", str(capture), "--key-already-placed",
        "--socket-only",
    ]
    measured_log = root / "measurement.log"
    with measured_log.open("x", encoding="utf-8") as stream:
        measured = subprocess.run(
            command, cwd=REPO, env=env, stdout=stream,
            stderr=subprocess.STDOUT, text=True)
    calibration = capture / "ledger" / "frozen_session_calibration.json"
    if measured.returncode != 0 or not calibration.is_file():
        raise RuntimeError(
            f"socket position measurement failed; see {measured_log}")
    current = _socket_pose(calibration)
    nominal = _socket_pose(nominal_calibration)
    xy_error_mm = float(np.linalg.norm(
        current[:2, 3] - nominal[:2, 3]) * 1000.0)
    record = {
        "schema": "precision_insertion_campaign_socket_positioning_v1",
        "slot_index": slot["slot_index"],
        "position_id": slot["position_id"],
        "measured_calibration": str(calibration),
        "nominal_calibration": str(nominal_calibration),
        "relocation_target_calibration": str(relocation_target_calibration),
        "measured_socket_xyz_robot_m": current[:3, 3].tolist(),
        "nominal_socket_xyz_robot_m": nominal[:3, 3].tolist(),
        "xy_error_mm": xy_error_mm,
        "relocation_threshold_mm": relocation_threshold_mm,
        "relocation_required": xy_error_mm > relocation_threshold_mm,
        "status": "within_layout_tolerance",
    }
    if record["relocation_required"]:
        relocation_output = root / "relocation.json"
        relocation_log = root / "relocation.log"
        relocation_env = dict(env)
        # The socket relocation helper resolves nvcc from the system CUDA
        # toolkit, while the ordinary live trial resolves the conda toolkit.
        # Sharing Torch's default extension directory makes those two
        # processes overwrite each other's build metadata and recompiles all
        # cuRobo kernels at every slot. Keep a stable, local cache dedicated
        # to relocation; it is runtime state and never touches the NAS.
        relocation_env["TORCH_EXTENSIONS_DIR"] = os.environ.get(
            "PRECISION_SOCKET_RELOCATION_TORCH_EXTENSIONS_DIR",
            str(Path.home() / ".cache" / "torch_extensions" /
                "precision_socket_relocation"),
        )
        relocation_command = [
            sys.executable, str(HERE / "plan_socket_relocation.py"),
            "--current-calibration", str(calibration),
            "--target-calibration", str(relocation_target_calibration),
            "--shared-root", str(relocation_shared_root),
            "--robot-config", str(relocation_robot_config),
            "--output", str(relocation_output), "--execute",
            "--release-height-mm", "20", "--grasp-height-mm", "55",
            "--grasp-variant", "7", "--motion-confirmation",
            "RELOCATE_SOCKET",
        ]
        with relocation_log.open("x", encoding="utf-8") as stream:
            relocated = subprocess.run(
                relocation_command, cwd=REPO, env=relocation_env, stdout=stream,
                stderr=subprocess.STDOUT, text=True)
        record.update({
            "relocation_output": str(relocation_output),
            "relocation_log": str(relocation_log),
            "relocation_exit_code": relocated.returncode,
            "status": ("relocated_to_nominal_target"
                       if relocated.returncode == 0 else "relocation_failed"),
        })
        _atomic_json(root / "record.json", record)
        if relocated.returncode != 0:
            raise RuntimeError(
                f"socket relocation failed; see {relocation_log}")
    else:
        _atomic_json(root / "record.json", record)
    return record


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _files(paths) -> list[str]:
    return [str(path) for path in paths if path.is_file()]


def _initial_tabletop_images(run_dir: Path, attempt: Path | None) -> list[str]:
    """Resolve the exact initial capture bound to this physical attempt."""
    if attempt is None:
        return []
    binding = _read_json(attempt / "preflight_binding.json")
    capture_id = None if binding is None else binding.get("key_capture_id")
    if not isinstance(capture_id, str) or not capture_id.startswith("key_"):
        return []
    return _files(sorted(
        (run_dir / "key_captures" / capture_id / "initial_tabletop" /
         "images").glob("*")))


def _no_label_evidence(attempt: Path | None) -> list[str]:
    """Find saved checkpoint reports proving image inference was skipped."""
    if attempt is None:
        return []
    rows = []
    for path in sorted(attempt.glob("*_assessments/*/report.json")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if ("motion_only_no_label" in text and
                "image inference skipped" in text):
            rows.append(str(path))
    return rows


def _campaign_target_evidence(run_dir: Path) -> dict:
    checks = []
    for path in sorted((run_dir / "campaign_key_normalization").glob(
            "check_*.json")):
        record = _read_json(path)
        if record is not None:
            checks.append({"path": str(path), "record": record})
    placements = _files(sorted(
        (run_dir / "campaign_key_normalization").glob(
            "placement_*/execution.json")))
    accepted = [row for row in checks if row["record"].get("accepted") is True]
    return {
        "checks": [row["path"] for row in checks],
        "accepted_check": None if not accepted else accepted[-1]["path"],
        "placement_executions": placements,
    }


def collect_slot_evidence(run_dir: Path, receipt_dir: Path) -> dict:
    attempt = _latest_attempt(run_dir)
    force_path = None if attempt is None else attempt / "insertion_force_quality.json"
    force = _read_json(force_path) if force_path is not None else None
    extraction_paths = ([] if attempt is None else (
        sorted(attempt.glob(
            "successful_key_extraction_upright_plan_*/execution.json")) +
        ([attempt / "unlabeled_terminal_reset.json"]
         if (attempt / "unlabeled_terminal_reset.json").is_file() else [])))
    checkpoints = {"initial_tabletop": _initial_tabletop_images(
        run_dir, attempt)}
    if attempt is not None:
        for phase in ("after_lift", "preinsert", "final_clear_view"):
            found = sorted(path for path in attempt.rglob("*")
                           if path.is_file() and phase in str(path) and
                           path.suffix.lower() in {".png", ".jpg", ".jpeg"})
            checkpoints[phase] = [str(path) for path in found]
    calibration_path = run_dir / "frozen_session_calibration.json"
    release_path = None if attempt is None else (
        attempt / "socket_release_execution.json")
    target = _campaign_target_evidence(run_dir)
    result = {
        "run_dir": str(run_dir),
        "attempt_dir": None if attempt is None else str(attempt),
        "action_loop_result": _read_json(run_dir / "action_loop_result.json"),
        "force_quality_path": (
            None if force_path is None or not force_path.is_file()
            else str(force_path)),
        "force_limit_exceeded": (
            None if force is None else force.get("force_limit_exceeded")),
        "smooth_insertion": (
            None if force is None else force.get("smooth_insertion")),
        "extraction_records": [str(path) for path in extraction_paths],
        "release_record": (
            None if release_path is None or not release_path.is_file()
            else str(release_path)),
        "session_calibration": (
            None if not calibration_path.is_file() else {
                "path": str(calibration_path),
                "sha256": _sha256(calibration_path),
            }),
        "recording_receipt": str(receipt_dir / "recording_ref.json"),
        "checkpoint_images": checkpoints,
        "no_label_reports": _no_label_evidence(attempt),
        "campaign_target": target,
        "manual_task_labels": None,
    }
    result["local_only_live_paths"] = all(
        not str(value).startswith("/mnt/")
        for value in (run_dir, attempt) if value is not None)
    return result


def completed_physical_trial(evidence: dict) -> bool:
    """Credit one trial only when all requested physical evidence exists.

    These are artifact-completeness checks after motion, not additional robot
    safety or task-success labels.  Force crossing remains an independent
    recorded outcome and does not make a trial incomplete.
    """
    action = evidence.get("action_loop_result")
    checkpoints = evidence.get("checkpoint_images", {})
    return bool(
        isinstance(action, dict) and action.get("status") == "success" and
        evidence.get("force_quality_path") is not None and
        evidence.get("release_record") is not None and
        evidence.get("extraction_records") and
        evidence.get("session_calibration") is not None and
        evidence.get("no_label_reports") and
        evidence.get("campaign_target", {}).get("accepted_check") is not None and
        evidence.get("local_only_live_paths") is True and
        all(len(checkpoints.get(phase, ())) >= 4 for phase in (
            "initial_tabletop", "after_lift", "preinsert",
            "final_clear_view")))


def reconcile_completed_launches(manifest: dict) -> bool:
    """Credit completed physical trials after an interrupted runner.

    Evidence is recalculated from disk rather than trusting the orchestration
    row cached before the corrected attempt lookup existed.  This changes only
    campaign bookkeeping; it never relabels task success and never commands a
    robot.
    """
    changed = False
    for slot in manifest["slots"]:
        found_complete = False
        for launch in reversed(slot.get("launch_attempts", ())):
            previous = launch.get("evidence", {})
            run_dir_value = previous.get("run_dir")
            receipt_value = previous.get("recording_receipt")
            if not run_dir_value or not receipt_value:
                continue
            evidence = collect_slot_evidence(
                Path(run_dir_value), Path(receipt_value).parent)
            if launch.get("evidence") != evidence:
                launch["evidence"] = evidence
                changed = True
            completed = completed_physical_trial(evidence)
            if launch.get("completed_physical_trial") is not completed:
                launch["completed_physical_trial"] = completed
                changed = True
            if not completed:
                continue
            found_complete = True
            if slot.get("status") != "completed":
                changed = True
            slot["status"] = "completed"
            for key, value in (
                    ("force_limit_exceeded",
                     evidence["force_limit_exceeded"]),
                    ("smooth_insertion", evidence["smooth_insertion"]),
                    ("evidence", evidence)):
                if slot.get(key) != value:
                    slot[key] = value
                    changed = True
            break
        if not found_complete and slot.get("status") == "completed":
            # A formerly credited row that lacks the complete requested
            # evidence is an unfinished campaign slot, not a successful task
            # label.  Preserve all launch history and retry it on resume.
            slot["status"] = "pending"
            slot.pop("force_limit_exceeded", None)
            slot.pop("smooth_insertion", None)
            slot.pop("evidence", None)
            changed = True
    return changed


def run_slot(
    slot: dict, campaign_root: Path, *, system_profile: Path,
    endpoint_catalog: Path | None = None,
    record_video: bool = True,
    alignment_condition: str = "mvgotrack",
) -> dict:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    campaign_tag = slot.get("campaign_tag", "campaign81")
    tag = (f"{campaign_tag}_s{slot['slot_index']:03d}_{slot['position_id']}_"
           f"{slot['pose_name']}_n{slot['repeat']}_{stamp}")
    condition = ALIGNMENT_CONDITIONS.get(alignment_condition)
    if condition is None:
        raise ValueError(
            f"unknown alignment condition: {alignment_condition}")
    env = dict(os.environ)
    env.update({
        "PRECISION_SYSTEM_PROFILE": str(system_profile),
        "PRECISION_EXPERIMENT_PROFILE":
            condition["experiment_profile"],
        "PRECISION_END_EFFECTOR": "robotiq_2f85",
        "PRECISION_SKIP_LABELING": "1",
        # Preserve an explicit deployment choice.  The ordinary campaign owns
        # and arms capture4, while a workstation with a commissioned persistent
        # stream can attach read-only without stealing its controller lease.
        "PRECISION_ATTACH_CAMERAS":
            os.environ.get("PRECISION_ATTACH_CAMERAS", "0"),
        # Grasp identity stays fixed; MV-GoTrack owns only the continuously
        # measured held-key pose and pre-insertion axis/XY correction.
        "PRECISION_XY_ESTIMATOR": condition["xy_estimator"],
        "PRECISION_FORCE_LIMIT_ACTION": "release_and_continue",
        "PRECISION_KEY_ALREADY_PLACED": "1",
        "PRECISION_EXTRACT_AFTER_SUCCESS": "1",
        # Release at the commissioned 20 mm bottom clearance. This preserves
        # the upright reset while avoiding the near-table lateral transfer
        # collision observed with the former 2 mm setting.
        "PRECISION_EXTRACTION_DROP_CLEARANCE_M": ".020",
        "PRECISION_INITIAL_CANDIDATE": slot["candidate_id"],
        "PRECISION_FIXED_CANDIDATE": "1",
        "PRECISION_CAMPAIGN_TARGET_POSE": slot["pose_name"],
        "PRECISION_CAMPAIGN_TARGET_X_M": str(
            slot["target_center_xy_robot_m"][0]),
        "PRECISION_CAMPAIGN_TARGET_Y_M": str(
            slot["target_center_xy_robot_m"][1]),
        "PRECISION_CAMPAIGN_POSITION_TOLERANCE_M": ".04",
        "PRECISION_CAMPAIGN_ORIENTATION_TOLERANCE_DEG": "30",
        "PRECISION_RUN_TAG": tag,
    })
    if endpoint_catalog is not None:
        env["PRECISION_ENDPOINT_CATALOG"] = str(
            endpoint_catalog.expanduser().resolve())
    env["PRECISION_DISABLE_VIDEO_RECORDING"] = (
        "0" if record_video else "1")
    log_dir = campaign_root / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{tag}.log"
    started = time.time()
    with log_path.open("x", encoding="utf-8") as stream:
        process = subprocess.run(
            ["bash", str(HERE / "run_zerodex_capture4.sh"), "--run"],
            cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT,
            text=True)
    run_root = Path(env.get(
        "PRECISION_RUN_OUTPUT_ROOT",
        "/home/hyunsu/precision_insertion_project/runs/zerodex_capture4"))
    run_dir = (run_root / "precision-insertion" / "robotiq_2f85" /
               "precision_key_cylinder_r15_h80" / "_pipeline_runs" / tag)
    receipt_dir = run_root / "_recording_receipts" / tag
    result = {
        "run_tag": tag, "started_at_s": started,
        "completed_at_s": time.time(), "exit_code": process.returncode,
        "log_path": str(log_path),
        "evidence": collect_slot_evidence(run_dir, receipt_dir),
        "execution_contract": {
            "alignment_condition": alignment_condition,
            "tracker_camera_ids": [
                value.strip() for value in env.get(
                    "PRECISION_MVGOTRACK_CAMERA_IDS", "").split(",")
                if value.strip()],
            "vlm_labeling": "disabled",
            "held_key_tracking": condition["held_key_tracking"],
            "preinsertion_correction": condition["preinsertion_correction"],
            "force_limit_action": "release_and_continue",
            "fresh_socket_session": True,
            "camera_stream_ownership": "per_trial_controller",
            "fixed_candidate": slot["candidate_id"],
            "campaign_target_pose": slot["pose_name"],
            "campaign_target_center_xy_robot_m":
                slot["target_center_xy_robot_m"],
            "live_write_root": str(run_root),
            "video_recording": (
                "enabled" if record_video else
                "disabled_for_additional_random_positions"),
        },
    }
    result["completed_physical_trial"] = completed_physical_trial(
        result["evidence"])
    result["retry_allowed"] = True
    if process.returncode != 0:
        archives = sorted(run_dir.glob(
            "trial_preflights/*/planned_trajectories.npz"))
        if archives:
            recovery_log = log_dir / f"{tag}.held_recovery.log"
            recovery_started = time.time()
            with recovery_log.open("x", encoding="utf-8") as stream:
                recovered = subprocess.run([
                    sys.executable, str(HERE / "recover_interrupted_pickup.py"),
                    str(archives[-1]), "--auto-from-path",
                ], cwd=REPO, env=env, stdout=stream,
                   stderr=subprocess.STDOUT, text=True)
            result["automatic_held_key_recovery"] = {
                "attempted": True,
                "completed": recovered.returncode == 0,
                "exit_code": recovered.returncode,
                "trajectory_archive": str(archives[-1]),
                "log_path": str(recovery_log),
                "started_at_s": recovery_started,
                "completed_at_s": time.time(),
            }
            result["retry_allowed"] = recovered.returncode == 0
        else:
            # The complete path archive is written before physical pickup.
            # A failure without it therefore has no held-key motion to undo.
            result["automatic_held_key_recovery"] = {
                "attempted": False,
                "completed": True,
                "reason": "no_physical_pickup_archive",
            }
    return result


def archive_recording_after_trial(receipt_path: Path, nas_root: Path) -> dict:
    """Archive only after live execution exits, then reclaim capture4 space."""
    started = time.time()
    try:
        receipt = _read_json(receipt_path)
        if receipt is None:
            raise FileNotFoundError(receipt_path)
        remote = str(receipt.get("remote_directory", ""))
        relative = Path(remote).relative_to(
            "/home/capture4/precision_insertion_capture4_20261027/recordings")
        if len(relative.parts) != 2:
            raise ValueError("capture4 receipt path must be YYYYMMDD/run_id")
        day, run_id = relative.parts
        destination = (nas_root / "runs/zerodex_capture4" /
                       day[:4] / day[4:6] / day[6:8] / run_id)
        cleanup = _read_json(destination / "source_cleanup.json")
        if (cleanup is not None and cleanup.get("source_deleted") is True and
                cleanup.get("remote_source") == remote):
            return {
                "status": ARCHIVE_SUCCESS,
                "destination": str(destination),
                "receipt": str(receipt_path),
                "started_at_s": started,
                "completed_at_s": time.time(),
                "recovered_existing_audit": True,
            }
        command = [
            sys.executable, str(HERE / "upload_zerodex_recording.py"),
            "--receipt", str(receipt_path),
            "--nas-root", str(nas_root),
            "--delete-source-after-verify",
        ]
        completed = subprocess.run(
            command, cwd=REPO, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        if completed.returncode != 0:
            raise RuntimeError(
                f"post-trial archive exited {completed.returncode}: "
                f"{completed.stdout[-4000:]}")
        cleanup = _read_json(destination / "source_cleanup.json")
        if (cleanup is None or cleanup.get("source_deleted") is not True):
            raise RuntimeError("post-trial archive lacks verified cleanup audit")
        return {
            "status": ARCHIVE_SUCCESS,
            "destination": str(destination),
            "receipt": str(receipt_path),
            "started_at_s": started,
            "completed_at_s": time.time(),
            "uploader_output": completed.stdout.strip(),
        }
    except Exception as exc:
        return {
            "status": "archive_error_source_preserved",
            "receipt": str(receipt_path),
            "started_at_s": started,
            "completed_at_s": time.time(),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def discard_incomplete_attempt_recording(receipt_path: Path,
                                         *, ssh_port: int = 77) -> dict:
    """Delete one non-trial recording instead of uploading it to NAS.

    The caller has already established that the launch did not produce the
    complete physical-trial evidence contract.  Keep the small local receipt
    and orchestration log, but reclaim the exact managed Capture4 directory so
    repeated launch failures cannot fill the capture SSD.
    """
    started = time.time()
    try:
        receipt = _read_json(receipt_path)
        if receipt is None:
            raise FileNotFoundError(receipt_path)
        remote_root = Path(
            "/home/capture4/precision_insertion_capture4_20261027/recordings")
        remote = Path(str(receipt.get("remote_directory", "")))
        relative = remote.relative_to(remote_root)
        if (len(relative.parts) != 2 or
                relative.parts[1] != str(receipt.get("run_id", ""))):
            raise ValueError("incomplete recording is outside managed root")
        remote_host = str(receipt["remote_host"])
        subprocess.run([
            "ssh", "-p", str(ssh_port), "-o", "BatchMode=yes", remote_host,
            "rm", "-rf", "--", str(remote),
        ], check=True)
        return {
            "status": "incomplete_recording_deleted_without_nas_upload",
            "receipt": str(receipt_path),
            "remote_source": str(remote),
            "started_at_s": started,
            "completed_at_s": time.time(),
        }
    except Exception as exc:
        # Recording cleanup is bookkeeping, not a new campaign admission gate.
        return {
            "status": "incomplete_recording_cleanup_failed_source_preserved",
            "receipt": str(receipt_path),
            "started_at_s": started,
            "completed_at_s": time.time(),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def has_pending_required_archives(manifest: dict) -> bool:
    """Return whether resume actually needs the explicit post-run NAS step."""
    for slot in manifest["slots"]:
        if slot.get("status") != "completed":
            continue
        launch = next((row for row in reversed(slot.get("launch_attempts", ()))
                       if row.get("completed_physical_trial") is True), None)
        if launch is None:
            continue
        if (launch.get("execution_contract", {}).get(
                "post_trial_archive_required") is True and
                launch.get("post_trial_archive", {}).get("status") !=
                ARCHIVE_SUCCESS):
            return True
    return False


def reconcile_required_archives(manifest: dict, nas_root: Path) -> tuple[bool, list]:
    """Retry interrupted post-trial archives before the next physical slot."""
    changed = False
    failures = []
    for slot in manifest["slots"]:
        if slot.get("status") != "completed":
            continue
        launch = next((row for row in reversed(slot.get("launch_attempts", ()))
                       if row.get("completed_physical_trial") is True), None)
        if launch is None:
            continue
        contract = launch.get("execution_contract", {})
        if contract.get("post_trial_archive_required") is not True:
            continue
        if launch.get("post_trial_archive", {}).get("status") == ARCHIVE_SUCCESS:
            continue
        receipt = launch.get("evidence", {}).get("recording_receipt")
        outcome = archive_recording_after_trial(Path(receipt or ""), nas_root)
        launch["post_trial_archive"] = outcome
        changed = True
        if outcome["status"] != ARCHIVE_SUCCESS:
            failures.append({"slot_index": slot["slot_index"], **outcome})
    return changed, failures


def summarize(manifest: dict) -> dict:
    slots = manifest["slots"]
    completed = [slot for slot in slots if slot["status"] == "completed"]
    force = [slot.get("force_limit_exceeded") for slot in completed]
    smooth = [slot.get("smooth_insertion") for slot in completed]
    return {
        "total": len(slots), "completed": len(completed),
        "pending": sum(slot["status"] == "pending" for slot in slots),
        "running": sum(slot["status"] == "running" for slot in slots),
        "force_limit_exceeded": sum(value is True for value in force),
        "smooth_insertion": sum(value is True for value in smooth),
        "manual_task_labels_recorded": 0,
    }


def _slot_verification(slot: dict) -> dict:
    evidence = slot.get("evidence", {})
    checkpoints = evidence.get("checkpoint_images", {})
    launch = next((row for row in reversed(slot.get("launch_attempts", ()))
                   if row.get("completed_physical_trial") is True), None)
    contract = {} if launch is None else launch.get("execution_contract", {})
    checks = {
        "physical_trial_complete": completed_physical_trial(evidence),
        "candidate_fixed_for_pose": (
            evidence.get("action_loop_result", {}).get("decision", {}).get(
                "candidate_id") == slot.get("candidate_id")),
        "vlm_labeling_disabled": bool(evidence.get("no_label_reports")),
        "fresh_socket_measurement": evidence.get("session_calibration") is not None,
        "force_outcome_recorded": evidence.get("force_quality_path") is not None,
        "release_clear_view_recorded": evidence.get("release_record") is not None,
        "extraction_recorded": bool(evidence.get("extraction_records")),
        "target_pose_reached": (
            evidence.get("campaign_target", {}).get("accepted_check") is not None),
        "local_only_live_writes": evidence.get("local_only_live_paths") is True,
        "four_view_checkpoints": all(
            len(checkpoints.get(phase, ())) >= 4 for phase in (
                "initial_tabletop", "after_lift", "preinsert",
                "final_clear_view")),
    }
    # New launches carry an explicit environment contract. Historical rows
    # are verified from saved no-label/release/calibration artifacts above.
    if contract:
        checks["launch_contract_matches"] = (
            contract.get("vlm_labeling") == "disabled" and
            contract.get("force_limit_action") == "release_and_continue" and
            contract.get("fresh_socket_session") is True and
            contract.get("fixed_candidate") == slot.get("candidate_id") and
            not str(contract.get("live_write_root", "")).startswith("/mnt/"))
        if contract.get("post_trial_archive_required") is True:
            checks["post_trial_archive_verified"] = (
                launch.get("post_trial_archive", {}).get("status") ==
                ARCHIVE_SUCCESS)
    return {
        "slot_index": slot["slot_index"],
        "position_id": slot["position_id"],
        "pose_name": slot["pose_name"],
        "repeat": slot["repeat"],
        "candidate_id": slot["candidate_id"],
        "status": slot["status"],
        "checks": checks,
        "verified": slot["status"] == "completed" and all(checks.values()),
        "force_limit_exceeded": slot.get("force_limit_exceeded"),
        "smooth_insertion": slot.get("smooth_insertion"),
        "evidence": evidence,
    }


def write_aggregate_report(manifest: dict, root: Path) -> dict:
    rows = [_slot_verification(slot) for slot in manifest["slots"]]
    completed_indices = [row["slot_index"] for row in rows
                         if row["status"] == "completed"]
    prefix_order = completed_indices == list(range(len(completed_indices)))
    calibration_paths = [
        row["evidence"].get("session_calibration", {}).get("path")
        for row in rows if row["status"] == "completed"]
    calibration_paths = [value for value in calibration_paths if value]
    expected_trials = int(manifest.get("expected_trials", len(rows)))
    candidate_policy = manifest.get("candidate_policy", {})
    global_checks = {
        "expected_trial_count": len(rows) == expected_trials,
        "ordered_position_pose_repeat": all(
            row["slot_index"] == index for index, row in enumerate(rows)),
        "completed_slots_are_ordered_prefix": prefix_order,
        "pose_conditioned_fixed_candidates": all(
            slot["candidate_id"] == candidate_policy[slot["pose_name"]]
            for slot in manifest["slots"]),
        # A fresh measurement is proven by one frozen calibration artifact in
        # each independent session directory.  Requiring different numeric
        # hashes would be an artificial condition: two valid measurements may
        # quantize to exactly the same pose.
        "fresh_socket_session_per_completed_trial": (
            len(calibration_paths) == len(completed_indices) and
            len(set(calibration_paths)) == len(calibration_paths)),
        "all_trials_verified": (
            len(completed_indices) == expected_trials and
            all(row["verified"] for row in rows)),
    }
    report = {
        "schema": "precision_insertion_zerodex_campaign_aggregate_v2",
        "generated_at_s": time.time(),
        "campaign_manifest": str(root / "campaign.json"),
        "summary": summarize(manifest),
        "candidate_interpretation": (
            "one deterministic fixed candidate per physical tabletop class; "
            "no candidate cycling within a class"),
        "global_checks": global_checks,
        "verified_complete": all(global_checks.values()),
        "trials": rows,
    }
    _atomic_json(root / "aggregate_report.json", report)
    with (root / "aggregate_trials.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "slot_index", "position_id", "pose_name", "repeat",
            "candidate_id", "status", "verified",
            "force_limit_exceeded", "smooth_insertion", "attempt_dir",
            "session_calibration_sha256"))
        writer.writeheader()
        for row in rows:
            calibration = row["evidence"].get("session_calibration") or {}
            writer.writerow({
                **{key: row.get(key) for key in (
                    "slot_index", "position_id", "pose_name", "repeat",
                    "candidate_id", "status", "verified",
                    "force_limit_exceeded", "smooth_insertion")},
                "attempt_dir": row["evidence"].get("attempt_dir"),
                "session_calibration_sha256": calibration.get("sha256"),
            })
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "resume", "status"))
    parser.add_argument("--campaign-root", type=Path, default=Path(
        "/home/hyunsu/precision_insertion_project/campaigns/"
        "zerodex_capture4_81"))
    parser.add_argument("--center-x", type=float, default=.386)
    parser.add_argument("--center-y", type=float, default=-.340)
    parser.add_argument("--spacing-m", type=float, default=.10)
    parser.add_argument(
        "--upright-only", action="store_true",
        help="prepare a 9-position x 3-repeat upright-only campaign")
    parser.add_argument(
        "--campaign-tag", default=None,
        help="path-safe run tag prefix; defaults to campaign27 or campaign81")
    parser.add_argument(
        "--import-completed-from", type=Path,
        help="during prepare, reuse exactly matching completed source slots")
    parser.add_argument("--system-profile", type=Path, default=Path(
        "/home/hyunsu/precision_insertion_project/runtime/"
        "gap5_robotiq_rtx3090.env.sh"))
    parser.add_argument(
        "--endpoint-catalog", type=Path,
        help="explicit screened catalog used by every campaign slot")
    parser.add_argument(
        "--alignment-condition", choices=tuple(ALIGNMENT_CONDITIONS),
        help=("alignment implementation required by this campaign; when "
              "omitted, use its manifest contract or legacy mvgotrack"))
    parser.add_argument(
        "--max-launch-retries", type=int, default=3,
        help=("maximum launch failures for one slot in this invocation; "
              "historical failures never prevent resume"))
    parser.add_argument(
        "--archive-between-trials", action=argparse.BooleanOptionalAction,
        default=True,
        help=("after each live trial exits, archive/checksum its capture4 "
              "recording and reclaim only that verified source"))
    parser.add_argument(
        "--video-recording", action=argparse.BooleanOptionalAction,
        default=True,
        help=("record all capture4 views for fixed campaign positions; use "
              "--no-video-recording for additional random positions"))
    parser.add_argument(
        "--nas-root", type=Path,
        default=Path("/mnt/paradex2/hyunsu/precision_insertion"))
    parser.add_argument(
        "--stop-after-completed", type=int,
        help="commissioning/resume aid: return after this many new slots")
    parser.add_argument("--socket-nominal-calibration", type=Path)
    parser.add_argument("--socket-relocation-target-calibration", type=Path)
    parser.add_argument("--socket-relocation-threshold-mm", type=float,
                        default=10.0)
    parser.add_argument("--socket-relocation-robot-config", type=Path)
    parser.add_argument("--socket-relocation-shared-root", type=Path)
    args = parser.parse_args(argv)
    if (args.stop_after_completed is not None and
            args.stop_after_completed < 1):
        parser.error("--stop-after-completed must be positive")
    socket_options = (
        args.socket_nominal_calibration,
        args.socket_relocation_target_calibration,
        args.socket_relocation_robot_config,
        args.socket_relocation_shared_root,
    )
    if any(value is not None for value in socket_options) and not all(
            value is not None for value in socket_options):
        parser.error("socket relocation needs all four socket path arguments")
    if args.socket_relocation_threshold_mm < 0:
        parser.error("--socket-relocation-threshold-mm must be nonnegative")
    root = args.campaign_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "campaign.json"
    lock_path = root / "campaign.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.mode == "prepare":
            if manifest_path.exists():
                raise FileExistsError(f"campaign already exists: {manifest_path}")
            poses = UPRIGHT_POSES if args.upright_only else POSES
            campaign_tag = args.campaign_tag or (
                "campaign27" if args.upright_only else "campaign81")
            if not campaign_tag.replace("_", "").replace("-", "").isalnum():
                raise ValueError("campaign tag must be path-safe")
            manifest = new_manifest(
                root, center_x=args.center_x, center_y=args.center_y,
                spacing_m=args.spacing_m, poses=poses,
                campaign_tag=campaign_tag)
            if args.alignment_condition is not None:
                manifest["alignment_condition"] = args.alignment_condition
            if args.import_completed_from is not None:
                source_path = args.import_completed_from.expanduser().resolve()
                source = json.loads(source_path.read_text(encoding="utf-8"))
                import_completed_slots(
                    manifest, source, source_path=source_path)
            _atomic_json(manifest_path, manifest)
            write_aggregate_report(manifest, root)
            print(json.dumps(summarize(manifest), indent=2))
            return 0
        if not manifest_path.is_file():
            raise FileNotFoundError("run prepare before the campaign")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_trials = int(manifest.get(
            "expected_trials", 81 if manifest.get("schema") == LEGACY_SCHEMA
            else -1))
        if (manifest.get("schema") not in {SCHEMA, LEGACY_SCHEMA} or
                len(manifest.get("slots", ())) != expected_trials):
            raise ValueError("invalid precision-insertion campaign manifest")
        manifest_alignment = manifest.get(
            "alignment_condition", "mvgotrack")
        if manifest_alignment not in ALIGNMENT_CONDITIONS:
            raise ValueError(
                f"unknown manifest alignment condition: {manifest_alignment}")
        if (args.alignment_condition is not None and
                args.alignment_condition != manifest_alignment):
            raise ValueError(
                "CLI alignment condition differs from campaign manifest")
        alignment_condition = (
            args.alignment_condition or manifest_alignment)
        if args.mode != "status":
            validate_grasp_contract(manifest)
        if reconcile_pending_candidate_policy(manifest):
            manifest["updated_at_s"] = time.time()
            _atomic_json(manifest_path, manifest)
        if reconcile_completed_launches(manifest):
            manifest["updated_at_s"] = time.time()
            _atomic_json(manifest_path, manifest)
        if args.mode == "status":
            write_aggregate_report(manifest, root)
            print(json.dumps(summarize(manifest), indent=2))
            return 0
        # No Path.resolve(), stat or uploader call touches NAS in a normal
        # local-only campaign.  Reconciliation is entered only for a previous
        # video trial whose manifest explicitly requires post-run archival.
        if has_pending_required_archives(manifest):
            archive_changed, archive_failures = reconcile_required_archives(
                manifest, args.nas_root.expanduser().resolve())
        else:
            archive_changed, archive_failures = False, []
        if archive_changed:
            manifest["updated_at_s"] = time.time()
            _atomic_json(manifest_path, manifest)
            write_aggregate_report(manifest, root)
        if archive_failures:
            manifest["status"] = "needs_attention"
            manifest["archive_failures"] = archive_failures
            manifest["updated_at_s"] = time.time()
            _atomic_json(manifest_path, manifest)
            return 3
        # A killed runner leaves only orchestration state; its next launch
        # freshly observes/normalizes the key and remeasures the socket.
        newly_completed = 0
        for slot in manifest["slots"]:
            if slot["status"] == "running":
                slot["status"] = "pending"
        manifest["updated_at_s"] = time.time()
        _atomic_json(manifest_path, manifest)
        for slot in manifest["slots"]:
            if slot["status"] == "completed":
                continue
            if all(value is not None for value in socket_options):
                positioning = prepare_socket_for_slot(
                    slot, root, system_profile=args.system_profile,
                    endpoint_catalog=args.endpoint_catalog,
                    nominal_calibration=(
                        args.socket_nominal_calibration.expanduser().resolve()),
                    relocation_target_calibration=(
                        args.socket_relocation_target_calibration.expanduser().resolve()),
                    relocation_threshold_mm=args.socket_relocation_threshold_mm,
                    relocation_robot_config=(
                        args.socket_relocation_robot_config.expanduser().resolve()),
                    relocation_shared_root=(
                        args.socket_relocation_shared_root.expanduser().resolve()),
                )
                slot.setdefault("socket_positioning", []).append(positioning)
                manifest["updated_at_s"] = time.time()
                _atomic_json(manifest_path, manifest)
            launches_this_invocation = 0
            while launches_this_invocation < args.max_launch_retries:
                slot["status"] = "running"
                manifest["updated_at_s"] = time.time()
                _atomic_json(manifest_path, manifest)
                result = run_slot(
                    slot, root, system_profile=args.system_profile,
                    endpoint_catalog=args.endpoint_catalog,
                    record_video=args.video_recording,
                    alignment_condition=alignment_condition)
                launches_this_invocation += 1
                archive_required = (
                    args.archive_between_trials and args.video_recording)
                result.setdefault("execution_contract", {})[
                    "post_trial_archive_required"] = archive_required
                if result["completed_physical_trial"] and archive_required:
                    result["post_trial_archive"] = archive_recording_after_trial(
                        Path(result["evidence"]["recording_receipt"]),
                        args.nas_root.expanduser().resolve())
                elif (not result["completed_physical_trial"] and
                      args.video_recording):
                    receipt = result.get("evidence", {}).get(
                        "recording_receipt")
                    if receipt:
                        result["incomplete_recording_cleanup"] = (
                            discard_incomplete_attempt_recording(Path(receipt)))
                slot["launch_attempts"].append(result)
                if result["completed_physical_trial"]:
                    slot["status"] = "completed"
                    force = result["evidence"]
                    slot["force_limit_exceeded"] = force[
                        "force_limit_exceeded"]
                    slot["smooth_insertion"] = force["smooth_insertion"]
                    slot["evidence"] = force
                    if (archive_required and
                            result.get("post_trial_archive", {}).get("status") !=
                            ARCHIVE_SUCCESS):
                        slot["status"] = "completed"
                        manifest["status"] = "needs_attention"
                        manifest["archive_failures"] = [{
                            "slot_index": slot["slot_index"],
                            **result.get("post_trial_archive", {}),
                        }]
                        manifest["updated_at_s"] = time.time()
                        _atomic_json(manifest_path, manifest)
                        write_aggregate_report(manifest, root)
                        return 3
                    break
                if not result.get("retry_allowed", True):
                    slot["status"] = "needs_attention"
                    manifest["status"] = "needs_attention"
                    manifest["recovery_failure"] = {
                        "slot_index": slot["slot_index"],
                        **result.get("automatic_held_key_recovery", {}),
                    }
                    manifest["updated_at_s"] = time.time()
                    _atomic_json(manifest_path, manifest)
                    write_aggregate_report(manifest, root)
                    return 3
                slot["status"] = "pending"
                manifest["updated_at_s"] = time.time()
                _atomic_json(manifest_path, manifest)
                write_aggregate_report(manifest, root)
            if slot["status"] != "completed":
                manifest["status"] = "needs_attention"
                manifest["updated_at_s"] = time.time()
                _atomic_json(manifest_path, manifest)
                print(json.dumps(summarize(manifest), indent=2))
                return 2
            manifest["updated_at_s"] = time.time()
            _atomic_json(manifest_path, manifest)
            write_aggregate_report(manifest, root)
            print(json.dumps(summarize(manifest), sort_keys=True), flush=True)
            newly_completed += 1
            if (args.stop_after_completed is not None and
                    newly_completed >= args.stop_after_completed):
                return 0
        manifest["status"] = "complete"
        manifest["completed_at_s"] = time.time()
        manifest["summary"] = summarize(manifest)
        _atomic_json(manifest_path, manifest)
        report = write_aggregate_report(manifest, root)
        if not report["verified_complete"]:
            raise RuntimeError("campaign manifest completed without verified evidence")
        print(json.dumps(manifest["summary"], indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
