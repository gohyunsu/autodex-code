import copy
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.observation_generator import (
    ObservationGeneratorConfig,
    build_observation_sequence,
)
from precision_layer.physical_admission import audit_physical_observation


REPOSITORY = Path(__file__).resolve().parents[2]
AUDIT_SCHEMA = json.loads((
    REPOSITORY
    / "demo/precision-insertion/config/precision_physical_observation_admission_audit.schema.json"
).read_text(encoding="utf-8"))


def _fixture():
    case = generate_cases(GeneratorConfig(
        seed=23, train_count=3, validation_count=1, test_count=1))[0]
    scene = {
        "case_id": case["case_id"],
        "goal_position": [0.03, 0.0, 0.1],
    }
    trajectory = {
        "case_id": case["case_id"],
        "positions_m": [[0.0, 0.0, 0.1], [0.01, 0.0, 0.1]],
    }
    observation = build_observation_sequence(
        case=case,
        scene=scene,
        trajectory=trajectory,
        program=case["program"],
        config=ObservationGeneratorConfig(
            seed=29, view_count=2, view_dropout_probability=0.0),
    )
    return case, observation


def test_admission_reports_measurement_only_joint_motion_without_relabeling():
    case, observation = _fixture()
    for index, sample in enumerate(observation["samples"]):
        sample["base_action"] = (
            None if index == 0 else
            {"kind": "joint_delta", "values": [0.01] * 7})
        sample["proprioception"] = {
            "q": [0.0] * 7,
            "dq": [0.0] * 7,
            "tracking_error": None,
            "joint_torque": None,
            "wrench": [0.0] * 6,
        }

    audit = audit_physical_observation(
        observation, case["program"], entity_id="payload")

    Draft202012Validator(AUDIT_SCHEMA).validate(audit)
    assert audit["coverage"]["action_kind_counts"] == {
        "joint_delta": 1, "missing": 1}
    assert audit["coverage"]["measurement_only_samples"] == 2
    assert audit["coverage"]["unidentifiable_process_samples"] == 0
    assert audit["estimator_compatibility"][
        "point_or_gaussian_geometry_baselines"] is True
    assert audit["estimator_compatibility"][
        "geometry_contact_baselines"] is True


def test_admission_localizes_unknown_covariance_and_process_gap():
    case, observation = _fixture()
    broken = copy.deepcopy(observation)
    for entity in broken["samples"][0]["vision"]["entity_hypotheses"]:
        if entity["entity_id"] == "payload":
            entity["hypotheses"][0]["covariance_diagonal"] = None
    broken["samples"][1]["base_action"] = {
        "kind": "joint_delta", "values": [0.01] * 7}
    broken["samples"][1]["vision"]["entity_hypotheses"] = [
        item for item in broken["samples"][1]["vision"]["entity_hypotheses"]
        if item["entity_id"] != "payload"
    ]

    audit = audit_physical_observation(
        broken, case["program"], entity_id="payload")

    assert audit["coverage"]["numeric_pose_covariance_hypotheses"] < audit[
        "coverage"]["tracked_entity_hypotheses"]
    assert audit["coverage"]["unidentifiable_process_samples"] == 1
    assert audit["estimator_compatibility"][
        "point_or_gaussian_geometry_baselines"] is False
    assert "calibrated_pose_covariance_missing" in audit["limitations"]
