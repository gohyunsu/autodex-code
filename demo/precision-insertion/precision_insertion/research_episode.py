"""Convert one finalized precision-insertion attempt to the common schema.

The adapter preserves the source labels and evidence paths.  It does not
re-run a VLM, reinterpret an unknown label as failure, or alter live runtime
behavior.  Method identity and experimental split are explicit inputs so a
legacy heuristic episode cannot be silently presented as MV-GoTrack evidence.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Iterable, Mapping


_FAILURE_CATEGORY = {
    "perception_unreliable": "initial_localization_failure",
    "grasp_miss": "free_space_planning_or_control_failure",
    "slip": "free_space_planning_or_control_failure",
    "pickup_execution_failed": "free_space_planning_or_control_failure",
    "post_squeeze_preflight_failed": "free_space_planning_or_control_failure",
    "lift_execution_failed": "free_space_planning_or_control_failure",
    "transfer_unreachable": "free_space_planning_or_control_failure",
    "transfer_collision": "free_space_planning_or_control_failure",
    "preinsert_misaligned": "precontact_alignment_failure",
    "preinsert_path_unavailable": "precontact_alignment_failure",
    "rim_jam": "contact_search_or_jam_failure",
    "force_abort": "contact_search_or_jam_failure",
    "depth_shortfall": "partial_insertion_or_placement",
    "reset_failed": "partial_insertion_or_placement",
}


def _json(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _finite(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _iso(value: object) -> str | None:
    timestamp = _finite(value)
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _execution_interval(payload: Mapping[str, object] | None) -> tuple[str | None, str | None]:
    if not payload:
        return None, None
    start = payload.get("started_at_s")
    if start is None and isinstance(payload.get("pre_state"), dict):
        start = payload["pre_state"].get("sample_timestamp_s")
    return _iso(start), _iso(payload.get("completed_at_s"))


def _phase(name: str, status: str, start: object = None,
           end: object = None, detail: str | None = None) -> dict:
    return {
        "name": name,
        "status": status,
        "started_at": start if isinstance(start, str) else _iso(start),
        "ended_at": end if isinstance(end, str) else _iso(end),
        "detail": detail,
    }


def _load_optional(directory: Path, name: str) -> dict | None:
    path = directory / name
    return _json(path) if path.is_file() else None


def _stage_event(attempt: Mapping[str, object], stage: str) -> dict | None:
    events = attempt.get("events")
    if not isinstance(events, list):
        return None
    matches = [event for event in events
               if isinstance(event, dict) and event.get("stage") == stage]
    return matches[-1] if matches else None


def _run_id(result: Mapping[str, object]) -> str:
    session = result.get("session_run")
    if not isinstance(session, str) or not session:
        raise ValueError("episode result lacks its session_run path")
    path = Path(session)
    if path.name != "session_run.json" or not path.parent.name:
        raise ValueError("session_run path does not identify a run")
    return path.parent.name


def _outcome(attempt: Mapping[str, object]) -> dict:
    success = attempt.get("insertion_success")
    if type(success) is not bool:
        raise ValueError("only attempts with an observed insertion label can be exported")
    event = _stage_event(attempt, "insertion_success")
    detail = event.get("detail") if isinstance(event, dict) else None
    detail = detail if isinstance(detail, dict) else {}
    outcome = detail.get("outcome")
    outcome = outcome if isinstance(outcome, dict) else {}
    manual = detail.get("manual_annotation")
    manual = manual if isinstance(manual, dict) else None
    vlm = outcome.get("vlm_label")
    vlm = vlm if isinstance(vlm, dict) else None
    label_mode = detail.get("label_mode")
    label_source = (
        "combined" if manual is not None and vlm is not None else
        "human" if manual is not None else
        "vlm" if vlm is not None or label_mode == "vlm_only" else
        "combined")
    failure_code = attempt.get("failure_code")
    if success:
        category = "task_success"
    elif isinstance(failure_code, str) and failure_code in _FAILURE_CATEGORY:
        category = _FAILURE_CATEGORY[failure_code]
    elif attempt.get("grasp_success") is False:
        category = "free_space_planning_or_control_failure"
    elif attempt.get("preinsert_reached") is False:
        category = "precontact_alignment_failure"
    else:
        category = "partial_insertion_or_placement"
    notes = outcome.get("scope")
    return {
        "task_success": success,
        "primary_category": category,
        "success_followed_by_instability": None,
        "label_source": label_source,
        "human_label": (manual.get("value") if manual is not None and
                        type(manual.get("value")) is bool else None),
        "vlm_label": (vlm.get("value") if vlm is not None and
                      type(vlm.get("value")) is bool else None),
        "notes": str(notes) if isinstance(notes, str) else None,
    }


def _evidence(attempt: Mapping[str, object], state_path: Path,
              videos: Iterable[Path]) -> dict:
    references: set[str] = set()
    for event in attempt.get("events", []):
        if not isinstance(event, dict) or not isinstance(event.get("evidence_refs"), dict):
            continue
        for key, value in event["evidence_refs"].items():
            if (isinstance(value, str) and value and
                    "sha256" not in str(key).lower()):
                references.add(value)
    images = sorted(reference for reference in references if any(
        token in reference.lower() for token in (
            "image", "visual", "raw_capture", "final_clear_view",
            "after_lift", "preinsert")))
    sensor = sorted(reference for reference in references if any(
        token in reference.lower() for token in (
            "force", "execution", "trajectory", "grasp_state")))
    inference = sorted(reference for reference in references
                       if reference.endswith("report.json") or
                       "assessment" in reference.lower())
    return {
        "episode_log": str(state_path),
        "videos": [str(Path(path)) for path in videos],
        "images": images,
        "sensor_logs": sensor,
        "inference_logs": inference,
    }


def adapt_visual_attempt(
    attempt_dir: Path,
    *,
    method_family: str,
    method_name: str,
    method_version: str,
    split: str,
    target_pose_id: str,
    visibility: str,
    attachment: str,
    robot: str,
    end_effector: str,
    videos: Iterable[Path] = (),
    code_revision: str | None = None,
) -> dict:
    """Return one schema-ready record from a finalized visual attempt."""

    directory = Path(attempt_dir).expanduser().resolve()
    result = _json(directory / "result.json")
    if result.get("schema") != "precision_insertion_episode_result_v1":
        raise ValueError("unsupported episode result schema")
    state_name = result.get("latest_state")
    if not isinstance(state_name, str):
        raise ValueError("episode result lacks latest_state")
    state_path = directory / state_name
    attempt = _json(state_path)
    if attempt.get("schema") != "precision_insertion_attempt_v1":
        raise ValueError("unsupported attempt state schema")
    if result.get("episode_id") != attempt.get("attempt_id"):
        raise ValueError("result and attempt IDs differ")

    pickup = _load_optional(directory, "pickup_execution.json")
    lift = _load_optional(directory, "lift_execution.json")
    transfer = _load_optional(directory, "transfer_execution.json")
    insertion = _load_optional(directory, "guarded_insertion_execution.json")
    release = _load_optional(directory, "socket_release_execution.json")
    pickup_start, pickup_end = _execution_interval(pickup)
    lift_start, lift_end = _execution_interval(lift)
    transfer_start, transfer_end = _execution_interval(transfer)
    insertion_start, insertion_end = _execution_interval(insertion)
    release_start, release_end = _execution_interval(release)
    preinsert = _stage_event(attempt, "preinsert_reached")
    final = _stage_event(attempt, "insertion_success")
    preinsert_value = preinsert.get("value") if preinsert else None

    phases = [
        _phase("initial_localization", "completed", detail=(
            "Accepted before attempt creation; source reference is retained "
            "by the attempt evidence.")),
        _phase("grasp_or_attachment", (
            "completed" if pickup is not None else "not_run"),
            pickup_start, pickup_end, "tabletop pickup and gripper closure"),
        _phase("lift", "completed" if lift is not None else "not_run",
               lift_start, lift_end, "held-key lift"),
        _phase("transfer", "completed" if transfer is not None else "not_run",
               transfer_start, transfer_end, "held transfer to pre-contact"),
        _phase("precontact_alignment", (
            "completed" if preinsert_value is True else
            "failed" if preinsert_value is False else "not_run"),
            transfer_end,
            preinsert.get("timestamp_s") if preinsert else None,
            "source checkpoint label preserved"),
        _phase("contact_control", (
            "completed" if insertion is not None else "not_run"),
            insertion_start, insertion_end, "guarded axial insertion"),
        _phase("verification", (
            "completed" if final is not None else "not_run"),
            release_start or insertion_end,
            final.get("timestamp_s") if final else release_end,
            "released clear-view outcome label"),
        _phase("recovery", (
            "completed" if attempt.get("reset_success") is True else
            "failed" if attempt.get("reset_success") is False else
            "not_applicable" if attempt.get("insertion_success") is True else
            "not_run"),
            detail="post-failure restore/repose when present"),
    ]
    started = _iso(result.get("started_at_s"))
    ended = _iso(result.get("last_event_at_s"))
    if started is None or ended is None:
        raise ValueError("finalized episode lacks wall-clock timestamps")
    gap = _finite(attempt.get("gap_mm"))
    candidate = attempt.get("candidate_id")
    final_record = {
        "schema": "precision_research_episode_v1",
        "run_id": _run_id(result),
        "episode_id": str(attempt["attempt_id"]),
        "method": {
            "family": method_family,
            "name": method_name,
            "version": method_version,
            "checkpoint": None,
            "training_data": None,
        },
        "task": {
            "family": "insertion",
            "variant": f"cylinder_gap_{gap:g}mm" if gap is not None else "cylinder",
            "object_id": str(attempt["key_object"]),
            "target_id": str(attempt["socket_object"]),
            "clearance_mm": gap,
            "geometry_descriptor_id": None,
            "geometry_generalization_contract": "seen_geometry",
            "symmetry_group": "D_infinity",
            "success_definition": (
                "released clear-view label reports the key inside the socket; "
                "20 mm physical depth is not independently claimed"),
        },
        "condition": {
            "split": split,
            "target_pose_id": target_pose_id,
            "geometry_split": "fixed_cylinder_undergraduate",
            "visibility": visibility,
            "attachment": attachment,
            "grasp_transform_id": str(candidate) if candidate is not None else None,
            "randomization_seed": None,
        },
        "provenance": {
            "code_revision": code_revision,
            "config_sha256": str(attempt["session_calibration_sha256"]),
            "calibration_id": str(attempt["session_calibration_sha256"]),
            "model_sha256": None,
            "robot": robot,
            "end_effector": end_effector,
        },
        "episode": {"started_at": started, "ended_at": ended,
                    "phases": phases},
        "outcome": _outcome(attempt),
        "metrics": {
            "precontact_reached": attempt.get("preinsert_reached"),
            "time_to_success_s": (
                _finite(result.get("last_event_at_s")) -
                _finite(result.get("started_at_s"))
                if attempt.get("insertion_success") is True else None),
            "path_length_m": None,
            "retry_count": sum(
                isinstance(event, dict) and "retry" in str(event.get("stage", ""))
                for event in attempt.get("events", [])),
            "contact_search_action_count": 0,
            "peak_interaction_signal": None,
            "terminal_residual_norm": None,
            "true_pose_rank": None,
            "pose_negative_log_likelihood": None,
            "posterior_coverage": None,
            "posterior_entropy": None,
            "contact_mode_brier_score": None,
        },
        "evidence": _evidence(attempt, state_path, videos),
    }
    return final_record
