import copy

import pytest

from precision_layer.belief_metrics import score_samples
from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.observation_generator import (
    ObservationGeneratorConfig,
    build_observation_sequence,
)
from precision_layer.point_state_baseline import (
    _translation_action,
    _scene,
    predict_constraint_ensemble_sequence,
    predict_pose_gaussian_sequence,
    predict_point_state_sequence,
)


def _fixture():
    case = generate_cases(GeneratorConfig(
        seed=11, train_count=3, validation_count=1, test_count=1))[0]
    scene = {
        "case_id": case["case_id"],
        "partition": case["partition"],
        "geometry_family": case["geometry_family"],
        "layout_family": case["layout_family"],
        "base_policy_class": case["base_policy_class"],
        "primitive": {"kind": "sphere", "size": [0.02]},
        "start_position": [0.0, 0.0, 0.12],
        "goal_position": [0.36, 0.0, 0.12],
        "boundary_boxes": [
            [[0.18, 0.04, 0.12], [0.18, 0.015, 0.055]],
            [[0.18, -0.04, 0.12], [0.18, 0.015, 0.055]],
        ],
        "movable_neighbour_position": [0.24, 0.075, 0.12],
        "trajectory_positions": [
            [0.0, 0.0, 0.12], [0.18, 0.0, 0.12], [0.36, 0.0, 0.12]],
    }
    trajectory = {
        "case_id": case["case_id"],
        "positions_m": scene["trajectory_positions"],
    }
    observation = build_observation_sequence(
        case=case, scene=scene, trajectory=trajectory,
        program=case["program"],
        config=ObservationGeneratorConfig(
            seed=13, view_count=4, view_dropout_probability=0.0),
    )
    return case, scene, observation


def test_point_state_baseline_outputs_every_predicate_without_labels():
    case, scene_value, observation = _fixture()
    predictions = predict_point_state_sequence(
        observation, case["program"], _scene(scene_value, case["program"]))

    expected = {
        predicate["predicate_id"]
        for stage in case["program"]["stages"]
        for predicate in stage["predicates"]
    }
    assert len(predictions) == len(observation["samples"])
    assert {
        item["predicate_id"] for item in predictions[0]["predicate_beliefs"]
    } == expected
    assert all(
        item["normalized_margin_std"] > 0
        for prediction in predictions
        for item in prediction["predicate_beliefs"])


def test_prediction_is_independent_of_any_truth_object():
    case, scene_value, observation = _fixture()
    scene = _scene(scene_value, case["program"])
    first = predict_point_state_sequence(observation, case["program"], scene)
    unrelated_truth = {"normalized_margin": -999.0, "active": False}
    unrelated_truth["normalized_margin"] = 999.0
    second = predict_point_state_sequence(
        copy.deepcopy(observation), case["program"], scene)
    assert first == second


def test_pose_gaussian_baseline_is_temporal_and_deterministic():
    case, scene_value, observation = _fixture()
    scene = _scene(scene_value, case["program"])
    first = predict_pose_gaussian_sequence(
        observation, case["program"], scene,
        process_noise_std_m=0.0005)
    second = predict_pose_gaussian_sequence(
        copy.deepcopy(observation), case["program"], scene,
        process_noise_std_m=0.0005)
    point = predict_point_state_sequence(
        observation, case["program"], scene)

    assert first == second
    assert first != point
    assert len(first) == len(observation["samples"])
    assert all(
        0.0 <= belief["probability_violation"] <= 1.0
        for prediction in first
        for belief in prediction["predicate_beliefs"])


def test_pose_gaussian_baseline_rejects_nonpositive_process_noise():
    case, scene_value, observation = _fixture()
    scene = _scene(scene_value, case["program"])
    try:
        predict_pose_gaussian_sequence(
            observation, case["program"], scene,
            process_noise_std_m=0.0)
    except ValueError as error:
        assert "process_noise_std_m" in str(error)
    else:
        raise AssertionError("non-positive process noise was accepted")


def test_constraint_ensemble_is_deterministic_and_distributional():
    case, scene_value, observation = _fixture()
    scene = _scene(scene_value, case["program"])
    first = predict_constraint_ensemble_sequence(
        observation, case["program"], scene,
        particle_count=32, seed=19)
    second = predict_constraint_ensemble_sequence(
        copy.deepcopy(observation), case["program"], scene,
        particle_count=32, seed=19)

    assert first == second
    assert len(first) == len(observation["samples"])
    assert all(
        0.0 <= belief["probability_active"] <= 1.0 and
        0.0 <= belief["probability_violation"] <= 1.0 and
        belief["normalized_margin_std"] > 0.0
        for prediction in first
        for belief in prediction["predicate_beliefs"])


def test_constraint_ensemble_rejects_unknown_pose_covariance():
    case, scene_value, observation = _fixture()
    observation["samples"][0]["vision"]["entity_hypotheses"][0][
        "hypotheses"][0]["covariance_diagonal"] = None

    try:
        predict_constraint_ensemble_sequence(
            observation, case["program"],
            _scene(scene_value, case["program"]),
            particle_count=32)
    except ValueError as error:
        assert "calibrated numeric pose covariance" in str(error)
    else:
        raise AssertionError("unknown covariance was silently invented")


def test_joint_delta_is_never_interpreted_as_cartesian_translation():
    with pytest.raises(ValueError, match="joint-space actions"):
        _translation_action({
            "base_action": {
                "kind": "joint_delta",
                "values": [0.01] * 7,
            },
        })


def test_pose_gaussian_uses_visual_measurement_when_joint_motion_is_recorded():
    case, scene_value, observation = _fixture()
    for index, sample in enumerate(observation["samples"]):
        sample["base_action"] = (
            None if index == 0 else
            {"kind": "joint_delta", "values": [0.01] * 7})

    predictions = predict_pose_gaussian_sequence(
        observation, case["program"], _scene(scene_value, case["program"]))

    assert len(predictions) == len(observation["samples"])


def test_pose_gaussian_rejects_joint_motion_when_visual_pose_is_missing():
    case, scene_value, observation = _fixture()
    observation["samples"][1]["base_action"] = {
        "kind": "joint_delta", "values": [0.01] * 7}
    observation["samples"][1]["vision"]["entity_hypotheses"] = [
        item for item in observation["samples"][1]["vision"][
            "entity_hypotheses"]
        if item["entity_id"] != "payload"
    ]

    with pytest.raises(ValueError, match="unidentifiable"):
        predict_pose_gaussian_sequence(
            observation, case["program"],
            _scene(scene_value, case["program"]))
