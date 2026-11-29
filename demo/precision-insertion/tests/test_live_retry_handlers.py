"""Failed insertion reuses saved preinsert frames without robot motion."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from precision_insertion import live_retry_handlers  # noqa: E402
from precision_insertion.session_policy import SessionDecision  # noqa: E402


@pytest.mark.parametrize("status", [
    "abstain", "diagnostic_metric_xy_correction",
    "diagnostic_planar_xy_hypothesis", "diagnostic_exploratory_xy_step",
])
@pytest.mark.parametrize("estimator", ["vlm", "tracked_tip",
                                      "sam_half_ellipse", "mvgotrack"])
def test_live_grounded_advice_never_moves_xy_in_same_attempt(
        tmp_path, status, estimator):
    decision = SessionDecision(
        "assess_saved_preinsert_xy", "failed", "table/0/1")
    events = []

    class Runner:
        mode = SimpleNamespace(family="cylinder")
        xy_update_weight = 1.0
        active_attempt = SimpleNamespace(
            attempt_id="attempt_1", candidate_id="table/0/1",
            wrist_correction_socket_m=(0.0, 0.0))
        _postlift_report_path = tmp_path / "postlift.json"
        _attempt_dir = tmp_path
        _retry_assessment_index = 0

        def current_decision(self):
            return decision

        def prepare_saved_preinsert_xy_diagnostic(self, **kwargs):
            events.append(("diagnostic", kwargs["backend"],
                           kwargs["xy_estimator"]))
            report = tmp_path / "xy_retry_assessments/000/report.json"
            report.parent.mkdir(parents=True)
            report.write_text('{"status":"saved"}', encoding="utf-8")
            self._retry_assessment_index += 1
            return SimpleNamespace(
                status=status,
                alignment={"bounded_xy_increment_socket_m": [0.001, 0.0]})

        def record_xy_retry_unavailable(self, **kwargs):
            events.append(("unavailable", kwargs["reason"]))

        def record_next_trial_xy_advice(self, **kwargs):
            events.append(("next_trial", kwargs["diagnostic"].status))

    runner = Runner()
    live = SimpleNamespace(opened=SimpleNamespace(runner=runner))
    backend = object()
    params = dict(
        live=live, backend=backend,
        retry_limits=SimpleNamespace(max_total_offset_m=0.003),
        alignment_limits=object(),
        diagnostic_parameters={},
        decision_time=lambda: 10.0)
    handler = live_retry_handlers.LiveGroundedRetryHandlers(
        **params, xy_estimator=estimator)
    handler.assess_for_next_trial(runner, decision)
    assert events == [("diagnostic", backend, estimator), (
        ("unavailable", ("vlm_abstain" if estimator == "vlm" else
                         "tracked_tip_unavailable" if estimator in {
                             "tracked_tip", "mvgotrack"}
                         else "sam_half_ellipse_unavailable")) if status == "abstain" else
        ("next_trial", status))]
    assert set(handler.handlers()) == {"assess_saved_preinsert_xy"}


@pytest.mark.parametrize("error,reason", [
    ("capture-PC Qwen 24122734: CUDA out of memory",
     "vlm_backend_unavailable"),
    ("SAM3 ROI worker response timed out", "sam_backend_unavailable"),
    ("XY VLM/SAM backend unavailable for every selected camera",
     "xy_backends_unavailable"),
])
def test_optional_xy_diagnostic_records_model_outage(
        tmp_path, error, reason):
    decision = SessionDecision(
        "assess_saved_preinsert_xy", "failed", "table/0/1")
    events = []

    class Runner:
        mode = SimpleNamespace(family="cylinder")
        active_attempt = SimpleNamespace(
            attempt_id="attempt_1", candidate_id="table/0/1")
        _postlift_report_path = tmp_path / "postlift.json"
        _attempt_dir = tmp_path
        _retry_assessment_index = 0

        def current_decision(self):
            return decision

        def prepare_saved_preinsert_xy_diagnostic(self, **_kwargs):
            raise RuntimeError(error)

        def record_xy_retry_unavailable(self, **kwargs):
            events.append(kwargs)

    runner = Runner()
    handler = live_retry_handlers.LiveGroundedRetryHandlers(
        live=SimpleNamespace(opened=SimpleNamespace(runner=runner)),
        backend=object(), retry_limits=object(), alignment_limits=object(),
        diagnostic_parameters={}, decision_time=lambda: 10.0)
    handler.assess_for_next_trial(runner, decision)
    assert len(events) == 1
    assert events[0]["reason"] == reason
    report = events[0]["retry_assessment_path"]
    assert f'"reason": "{reason}"' in report.read_text()


@pytest.mark.parametrize("error,reason", [
    (ValueError("saved preinsert cameras are insufficient"),
     "xy_diagnostic_invalid_input"),
    (RuntimeError("unexpected local inference failure"),
     "xy_diagnostic_runtime_error"),
])
def test_optional_xy_diagnostic_error_does_not_block_recovery(
        tmp_path, error, reason):
    decision = SessionDecision(
        "assess_saved_preinsert_xy", "failed", "table/0/1")
    events = []

    class Runner:
        mode = SimpleNamespace(family="cylinder")
        active_attempt = SimpleNamespace(
            attempt_id="attempt_1", candidate_id="table/0/1")
        _postlift_report_path = tmp_path / "postlift.json"
        _attempt_dir = tmp_path
        _retry_assessment_index = 0

        def current_decision(self):
            return decision

        def prepare_saved_preinsert_xy_diagnostic(self, **_kwargs):
            raise error

        def record_xy_retry_unavailable(self, **kwargs):
            events.append(kwargs)

    runner = Runner()
    handler = live_retry_handlers.LiveGroundedRetryHandlers(
        live=SimpleNamespace(opened=SimpleNamespace(runner=runner)),
        backend=object(), retry_limits=object(), alignment_limits=object(),
        diagnostic_parameters={}, decision_time=lambda: 10.0)
    handler.assess_for_next_trial(runner, decision)
    assert len(events) == 1
    assert events[0]["reason"] == reason
    saved = events[0]["retry_assessment_path"].read_text()
    assert f'"reason": "{reason}"' in saved
    assert f'"error_type": "{type(error).__name__}"' in saved


def test_xy_advice_validation_error_does_not_block_recovery(tmp_path):
    decision = SessionDecision(
        "assess_saved_preinsert_xy", "failed", "table/0/1")
    events = []

    class Runner:
        mode = SimpleNamespace(family="cylinder")
        active_attempt = SimpleNamespace(
            attempt_id="attempt_1", candidate_id="table/0/1")
        _postlift_report_path = tmp_path / "postlift.json"
        _attempt_dir = tmp_path
        _retry_assessment_index = 0

        def current_decision(self):
            return decision

        def prepare_saved_preinsert_xy_diagnostic(self, **_kwargs):
            report = tmp_path / "xy_retry_assessments/000/report.json"
            report.parent.mkdir(parents=True)
            report.write_text('{"status":"saved"}', encoding="utf-8")
            self._retry_assessment_index += 1
            return SimpleNamespace(status="diagnostic_planar_xy_hypothesis")

        def record_next_trial_xy_advice(self, **_kwargs):
            raise ValueError("saved XY source schema is unsupported")

        def record_xy_retry_unavailable(self, **kwargs):
            events.append(kwargs)

    runner = Runner()
    handler = live_retry_handlers.LiveGroundedRetryHandlers(
        live=SimpleNamespace(opened=SimpleNamespace(runner=runner)),
        backend=object(), retry_limits=object(), alignment_limits=object(),
        diagnostic_parameters={}, decision_time=lambda: 10.0)
    handler.assess_for_next_trial(runner, decision)
    assert len(events) == 1
    assert events[0]["reason"] == "xy_advice_validation_failed"
    assert events[0]["retry_assessment_path"].name == (
        "advice_unavailable.json")
