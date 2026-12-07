"""Replay the saved pre-insertion snapshot into next-attempt XY advice."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Callable, Mapping

from .action_loop import ActionHandler
from .session_policy import SessionDecision


@dataclass
class LiveGroundedRetryHandlers:
    """Diagnose failure without moving or recapturing the released key.
    """

    live: object
    backend: object
    retry_limits: object
    alignment_limits: object
    diagnostic_parameters: Mapping[str, object]
    xy_estimator: str = "vlm"
    sam_segmentor: object | None = None
    decision_time: Callable[[], float] = time.time

    def _require(self, runner, decision: SessionDecision, action: str) -> None:
        if (runner is not self.live.opened.runner or
                not isinstance(decision, SessionDecision) or
                decision.action != action or
                runner.current_decision() != decision or
                runner.active_attempt is None or
                runner.active_attempt.candidate_id != decision.candidate_id):
            raise ValueError(f"{action} is not this session's held attempt")

    @staticmethod
    def _report(runner, folder: str, index: int) -> Path:
        return Path(runner._attempt_dir) / folder / f"{index:03d}" / "report.json"

    def _unavailable(self, runner, reason: str, report: Path) -> None:
        runner.record_xy_retry_unavailable(
            reason=reason, retry_assessment_path=report,
            timestamp_s=self.decision_time())

    def _record_diagnostic_error(
        self, runner, decision: SessionDecision, *, reason: str,
        report: Path, error: Exception,
    ) -> None:
        """Persist optional-diagnostic failure and continue key recovery.

        The key has already been released before this handler runs.  A saved
        pre-insertion image analysis failure must therefore not strand the
        released key or skip the attempt's restore-to-start operation.
        """
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({
            "schema": "precision_insertion_xy_diagnostic_unavailable_v1",
            "attempt_id": runner.active_attempt.attempt_id,
            "candidate_id": decision.candidate_id,
            "reason": reason,
            "error_type": type(error).__name__,
            "error": str(error),
        }, indent=2) + "\n", encoding="utf-8")
        self._unavailable(runner, reason, report)

    def assess_for_next_trial(self, runner, decision: SessionDecision) -> None:
        self._require(runner, decision, "assess_saved_preinsert_xy")
        if self.xy_estimator == "none":
            diagnostic_index = runner._retry_assessment_index
            diagnostic_path = self._report(
                runner, "xy_retry_assessments", diagnostic_index)
            diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
            diagnostic_path.write_text(json.dumps({
                "schema": "precision_insertion_xy_diagnostic_disabled_v1",
                "attempt_id": runner.active_attempt.attempt_id,
                "candidate_id": decision.candidate_id,
                "reason": "preinsertion_alignment_disabled",
            }, indent=2) + "\n", encoding="utf-8")
            runner._retry_assessment_index += 1
            self._unavailable(
                runner, "preinsertion_alignment_disabled", diagnostic_path)
            return
        if runner._postlift_report_path is None:
            raise ValueError("retry needs this attempt's saved post-lift plan")
        diagnostic_index = runner._retry_assessment_index
        diagnostic_path = self._report(
            runner, "xy_retry_assessments", diagnostic_index)
        try:
            diagnostic = runner.prepare_saved_preinsert_xy_diagnostic(
                backend=self.backend,
                limits=self.retry_limits, alignment_limits=self.alignment_limits,
                square_translation_only=(runner.mode.family == "square"),
                xy_estimator=self.xy_estimator,
                sam_segmentor=self.sam_segmentor,
                **dict(self.diagnostic_parameters))
        except (RuntimeError, TimeoutError) as exc:
            message = str(exc)
            if "XY VLM/SAM backend unavailable" in message:
                backend_outage = "xy_backends_unavailable"
            elif ("capture-PC Qwen" in message or
                  "XY VLM backend unavailable" in message):
                backend_outage = "vlm_backend_unavailable"
            elif "SAM3 ROI" in message:
                backend_outage = "sam_backend_unavailable"
            else:
                backend_outage = "xy_diagnostic_runtime_error"
            self._record_diagnostic_error(
                runner, decision, reason=backend_outage,
                report=diagnostic_path, error=exc)
            return
        except ValueError as exc:
            self._record_diagnostic_error(
                runner, decision, reason="xy_diagnostic_invalid_input",
                report=diagnostic_path, error=exc)
            return
        if diagnostic.status not in {
                "diagnostic_metric_xy_correction",
                "diagnostic_planar_xy_hypothesis",
                "diagnostic_exploratory_xy_step"}:
            self._unavailable(runner, (
                "vlm_abstain" if self.xy_estimator == "vlm" else
                "tracked_tip_unavailable" if self.xy_estimator in {
                    "tracked_tip", "mvgotrack"}
                else "sam_half_ellipse_unavailable"), diagnostic_path)
            return
        try:
            runner.record_next_trial_xy_advice(
                diagnostic=diagnostic, diagnostic_report_path=diagnostic_path,
                timestamp_s=self.decision_time())
        except ValueError as exc:
            unavailable = diagnostic_path.with_name("advice_unavailable.json")
            self._record_diagnostic_error(
                runner, decision, reason="xy_advice_validation_failed",
                report=unavailable, error=exc)
        # A fresh pickup in the next attempt consumes this cumulative update.

    def handlers(self) -> dict[str, ActionHandler]:
        return {
            "assess_saved_preinsert_xy": self.assess_for_next_trial,
        }
