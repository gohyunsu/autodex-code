"""Transfer one evidence-bound contact hold to a learned insertion policy.

The ZeroDex pipeline remains responsible for perception, grasp selection,
pickup, lift, transfer and same-trial alignment.  This boundary reuses its
audited axial path only until the existing incremental-force event.  It then
holds position, records fresh measured state and stops the Cartesian stream;
it never retreats or labels insertion success.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .action_loop import ActionLoopStop
from .guarded_axial_handoff import verify_guarded_axial_handoff
from .live_robot_state import LiveRobotState


_BINDING_SCHEMA = "precision_insertion_contact_policy_binding_v1"
_RECEIPT_SCHEMA = "precision_insertion_contact_policy_handoff_v1"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


@dataclass(frozen=True)
class ContactPolicyBinding:
    source: Path
    checkpoint: Path
    task_config: Path
    model_dir: Path
    model_manifest: Path
    policy_end_effector: str

    def to_record(self) -> dict:
        return {
            "schema": _BINDING_SCHEMA,
            "binding": {"path": str(self.source), "sha256": _sha(self.source)},
            "checkpoint": {
                "path": str(self.checkpoint), "sha256": _sha(self.checkpoint)},
            "task_config": {
                "path": str(self.task_config), "sha256": _sha(self.task_config)},
            "model_dir": str(self.model_dir),
            "model_manifest": {
                "path": str(self.model_manifest),
                "sha256": _sha(self.model_manifest),
            },
            "policy_end_effector": self.policy_end_effector,
        }


def load_contact_policy_binding(path: str | Path) -> ContactPolicyBinding:
    source = Path(path).expanduser().resolve()
    record = json.loads(source.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("schema") != _BINDING_SCHEMA or
            set(record) != {"schema", "checkpoint", "task_config",
                            "model_dir", "policy_end_effector"}):
        raise ValueError("contact-policy binding has the wrong schema or fields")
    checkpoint = Path(record["checkpoint"]).expanduser().resolve()
    task_config = Path(record["task_config"]).expanduser().resolve()
    model_dir = Path(record["model_dir"]).expanduser().resolve()
    end_effector = record["policy_end_effector"]
    model_manifest = model_dir / "model_build_manifest.json"
    if (not checkpoint.is_file() or not task_config.is_file() or
            not model_dir.is_dir() or not model_manifest.is_file() or
            not isinstance(end_effector, str) or not end_effector.strip()):
        raise ValueError("contact-policy binding references missing artifacts")
    return ContactPolicyBinding(
        source, checkpoint, task_config, model_dir, model_manifest,
        end_effector.strip())


class ContactPolicyHandoff:
    """Callable installed as ``LiveTaskHandlers.contact_policy_handoff``."""

    def __init__(self, binding_path: str | Path) -> None:
        self.binding = load_contact_policy_binding(binding_path)

    def __call__(self, task, runner, decision, handoff_path: Path) -> ActionLoopStop:
        attempt = runner.active_attempt
        if (runner.current_decision() != decision or
                decision.action != "await_guarded_insertion_and_observation" or
                attempt is None or attempt.attempt_id is None or
                attempt.candidate_id != decision.candidate_id or
                attempt.labels.get("grasp_success") is not True or
                attempt.labels.get("preinsert_reached") is not True or
                attempt.failure_code is not None):
            raise ValueError("contact-policy handoff needs the active observed hold")
        if task.enable_robot_motion is not True or task.motion_interlock() is not True:
            raise PermissionError("contact-policy handoff needs the live motion interlock")
        adapter = task.insertion_adapter
        if (not callable(getattr(adapter, "follow_contact_start", None)) or
                not callable(getattr(adapter, "stop_and_acknowledge", None))):
            raise TypeError("insertion adapter has no stop-and-hold contact boundary")

        handoff_source = Path(handoff_path).expanduser().resolve()
        handoff = verify_guarded_axial_handoff(handoff_source)
        if (handoff["attempt_id"] != attempt.attempt_id or
                handoff["candidate_id"] != attempt.candidate_id or
                handoff["session_calibration_sha256"] != runner.session_sha256 or
                handoff["preinsert_report_path"] !=
                str(Path(runner._preinsert_report_path).resolve())):
            raise ValueError("axial handoff belongs to another observed attempt")
        archive = Path(handoff["trajectory_archive_path"]).resolve()
        if _sha(archive) != handoff["trajectory_archive_sha256"]:
            raise ValueError("contact-start trajectory archive changed")
        with np.load(archive, allow_pickle=False) as data:
            axial = np.asarray(data["axial"], dtype=np.float64)
        if (axial.ndim != 2 or axial.shape[0] != handoff["axial_sample_count"] or
                not np.isfinite(axial).all()):
            raise ValueError("contact-start axial path is malformed")

        pre_state = task.read_state()
        if not isinstance(pre_state, LiveRobotState):
            raise TypeError("contact-policy handoff needs measured robot feedback")
        # A shape-compatible policy for another tool is not a valid handoff.
        # This check intentionally happens before the first contact command.
        if pre_state.end_effector != self.binding.policy_end_effector:
            raise RuntimeError(
                "end-effector contract mismatch: ZeroDex measured "
                f"{pre_state.end_effector!r}, policy requires "
                f"{self.binding.policy_end_effector!r}")
        limits = task.insertion_limits
        limits.validate()
        pre_state.validate(
            max_arm_hand_skew_s=limits.max_arm_hand_skew_s,
            max_hand_command_error_raw=limits.max_hand_command_error_raw,
            max_arm_velocity_rad_s=limits.max_arm_velocity_rad_s)
        if axial.shape[1] != pre_state.full_q.size:
            raise ValueError("policy handoff path and measured tool DOF differ")

        attempt_dir = Path(runner._attempt_dir).resolve()
        output_dir = attempt_dir / "contact_policy_handoff"
        started_path = output_dir / "started.json"
        failure_path = output_dir / "failure.json"
        receipt_path = output_dir / "receipt.ready.json"
        if output_dir.exists():
            raise FileExistsError("this attempt already started a policy handoff")
        output_dir.mkdir(parents=True)
        binding = self.binding.to_record()
        base = {
            "schema": _RECEIPT_SCHEMA,
            "attempt_id": attempt.attempt_id,
            "candidate_id": attempt.candidate_id,
            "session_calibration_sha256": runner.session_sha256,
            "end_effector": pre_state.end_effector,
            "policy_binding": binding,
            "axial_handoff": {
                "path": str(handoff_source), "sha256": _sha(handoff_source)},
            "trajectory_archive": {
                "path": str(archive), "sha256": _sha(archive)},
            "preinsert_report": {
                "path": handoff["preinsert_report_path"],
                "sha256": handoff["preinsert_report_sha256"],
            },
            "pre_contact_state": pre_state.to_record(),
            "scope": (
                "contact_start_stop_and_controller_transfer_not_insertion_success"),
            "robot_ready": False,
        }
        _write_new(started_path, {
            **base, "status": "contact_motion_requested",
            "requested_at_s": time.time(),
        })
        try:
            axis = np.asarray(
                runner.calibration.socket_pose_robot, dtype=np.float64)[:3, 2]
            result = adapter.follow_contact_start(
                axial.copy(),
                baseline_force_robot_n=pre_state.wrench[:3].copy(),
                force_axis_robot=axis)
            if (not isinstance(result, dict) or
                    result.get("schema") !=
                    "precision_insertion_contact_start_motion_v1" or
                    result.get("contact_detected") is not True or
                    result.get("retreat_commanded") is not False or
                    result.get("terminal_hold_acknowledged") is not True):
                raise RuntimeError(
                    "contact-start path ended without a verified contact hold")
            stop = adapter.stop_and_acknowledge()
            if not isinstance(stop, dict) or stop.get("acknowledged") is not True:
                raise RuntimeError("previous controller did not acknowledge stop")
            post_state = task.read_state()
            if not isinstance(post_state, LiveRobotState):
                raise RuntimeError("policy handoff lacks fresh post-contact state")
            post_state.validate(
                max_arm_hand_skew_s=limits.max_arm_hand_skew_s,
                max_hand_command_error_raw=limits.max_hand_command_error_raw,
                max_arm_velocity_rad_s=limits.max_arm_velocity_rad_s)
            if post_state.end_effector != self.binding.policy_end_effector:
                raise RuntimeError("end effector changed across contact handoff")
            terminal_q = np.asarray(result["terminal_arm_q"], dtype=np.float64)
            error = float(np.max(np.abs(post_state.full_q[:7] - terminal_q)))
            if (terminal_q.shape != (7,) or not math.isfinite(error) or
                    error > limits.max_end_joint_error_rad):
                raise RuntimeError("fresh policy state differs from contact hold")
            receipt = {
                **base,
                "status": "policy_handoff_ready",
                "contact_motion": result,
                "controller_stop_acknowledgement": stop,
                "policy_start_state": post_state.to_record(),
                "maximum_arm_joint_delta_from_contact_rad": error,
                "completed_at_s": time.time(),
                "policy_ready": True,
            }
            _write_new(receipt_path, receipt)
        except Exception as exc:
            try:
                stop = adapter.stop_and_acknowledge()
            except Exception as stop_exc:  # pragma: no cover - hardware fallback
                stop = {"acknowledged": False, "error": str(stop_exc)}
            _write_new(failure_path, {
                **base,
                "status": "contact_policy_handoff_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "stop_acknowledgement": stop,
                "robot_state_after_failure": "requires_supervised_recovery",
            })
            raise
        return ActionLoopStop("policy_handoff_ready")

