import numpy as np
import pytest

from precision_layer.interaction_alias_benchmark import (
    audit_representation_aliasing,
    build_interaction_alias_report,
    generate_interaction_alias_cases,
    representation_key,
)


mujoco = pytest.importorskip("mujoco")


def test_mujoco_alias_cases_have_same_pose_and_opposing_patch_normals():
    cases = generate_interaction_alias_cases()

    assert len(cases) == 4
    assert len({representation_key(case, "categorical")
                for case in cases}) == 1
    assert len({representation_key(case, "pose") for case in cases}) == 1
    normals = {
        case["case_id"]: np.asarray(
            case["privileged_patch"]["normal_on_payload_world"])
        for case in cases
    }
    assert np.dot(normals["axis_0_sign_-1"],
                  normals["axis_0_sign_+1"]) == pytest.approx(-1.0)
    assert np.dot(normals["axis_1_sign_-1"],
                  normals["axis_1_sign_+1"]) == pytest.approx(-1.0)
    assert {case["oracle_candidate_id"] for case in cases} == {
        "plus_x", "minus_x", "plus_y", "minus_y"}


def test_coarse_representations_are_action_aliased_but_patch_is_not():
    report = build_interaction_alias_report()
    categorical = report["representations"]["categorical"]
    pose = report["representations"]["pose"]
    geometry = report["representations"]["geometry_point"]
    wrench = report["representations"]["privileged_wrench"]
    patch = report["representations"]["sparse_patch"]

    assert categorical["unique_representation_states"] == 1
    assert categorical["conflicting_state_count"] == 1
    assert categorical[
        "best_deterministic_action_accuracy_ceiling"] == pytest.approx(0.25)
    assert categorical[
        "oracle_action_conditional_entropy_bits"] == pytest.approx(2.0)
    assert pose == {
        **categorical,
        "representation": "pose",
    }
    assert geometry["unique_representation_states"] == 4
    assert geometry["conflicting_state_count"] == 0
    assert geometry[
        "best_deterministic_action_accuracy_ceiling"] == pytest.approx(1.0)
    assert wrench["unique_representation_states"] == 4
    assert wrench["conflicting_state_count"] == 0
    assert wrench[
        "best_deterministic_action_accuracy_ceiling"] == pytest.approx(1.0)
    assert patch["unique_representation_states"] == 4
    assert patch["conflicting_state_count"] == 0
    assert patch[
        "best_deterministic_action_accuracy_ceiling"] == pytest.approx(1.0)


def test_audit_rejects_unknown_representation_and_empty_cases():
    cases = generate_interaction_alias_cases()
    with pytest.raises(ValueError, match="representation must"):
        representation_key(cases[0], "dense_magic")
    with pytest.raises(ValueError, match="at least one case"):
        audit_representation_aliasing([], "categorical")


def test_report_is_explicitly_not_estimator_or_control_evidence():
    report = build_interaction_alias_report()

    assert report["schema"] == "precision_interaction_alias_audit_v1"
    assert "not_learned_estimator" in report["claim_scope"]
    assert "not_R3" in report["claim_scope"]
    assert all(case["privileged_patch"]["event_count"] >= 1
               for case in report["cases"])
    assert all(np.linalg.norm(case["privileged_wrench_world"][:3]) > 0.0
               for case in report["cases"])
