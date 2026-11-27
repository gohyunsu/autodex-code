import numpy as np
import pytest

from precision_layer.partial_observation_alias_benchmark import (
    audit_representation_aliasing,
    build_partial_observation_alias_report,
    generate_partial_observation_alias_cases,
    representation_key,
)


mujoco = pytest.importorskip("mujoco")


def test_shared_probe_finishes_at_one_identical_uninformative_state():
    cases = generate_partial_observation_alias_cases()

    assert len(cases) == 4
    assert len({representation_key(case, "current_state")
                for case in cases}) == 1
    assert len({representation_key(case, "action_history")
                for case in cases}) == 1
    assert all(not case["deployment_visible_probe_history"][-1]["contact_event"]
               for case in cases)
    assert all(np.linalg.norm(case["current_measured_wrench_world"]) ==
               pytest.approx(0.0) for case in cases)
    assert {case["oracle_candidate_id"] for case in cases} == {
        "plus_x", "minus_x", "plus_y", "minus_y"}


def test_contact_or_wrench_history_resolves_the_hidden_boundary_side():
    report = build_partial_observation_alias_report()

    for name in ("current_state", "action_history"):
        audit = report["representations"][name]
        assert audit["unique_representation_states"] == 1
        assert audit["conflicting_state_count"] == 1
        assert audit[
            "best_deterministic_action_accuracy_ceiling"] == pytest.approx(0.25)
        assert audit[
            "oracle_action_conditional_entropy_bits"] == pytest.approx(2.0)
    for name in (
            "contact_event_history", "wrench_history",
            "privileged_hidden_geometry", "privileged_patch_memory"):
        audit = report["representations"][name]
        assert audit["unique_representation_states"] == 4
        assert audit["conflicting_state_count"] == 0
        assert audit[
            "best_deterministic_action_accuracy_ceiling"] == pytest.approx(1.0)


def test_every_case_contains_one_observable_contact_excitation():
    cases = generate_partial_observation_alias_cases()

    for case in cases:
        history = case["deployment_visible_probe_history"]
        assert any(sample["contact_event"] for sample in history)
        assert any(np.linalg.norm(sample["measured_wrench_world"][:3]) > 0.0
                   for sample in history)
        assert np.linalg.norm(
            case["privileged_contact_patch_memory"][
                "normal_on_payload_world"]) == pytest.approx(1.0)


def test_report_is_explicitly_not_estimator_or_control_evidence():
    report = build_partial_observation_alias_report()

    assert report["schema"] == "precision_partial_observation_alias_audit_v1"
    assert "not_learned_estimator" in report["claim_scope"]
    assert "not_R2" in report["claim_scope"]
    assert "not_R3" in report["claim_scope"]
    with pytest.raises(ValueError, match="representation must"):
        representation_key(report["cases"][0], "latent_magic")
    with pytest.raises(ValueError, match="at least one case"):
        audit_representation_aliasing([], "current_state")
