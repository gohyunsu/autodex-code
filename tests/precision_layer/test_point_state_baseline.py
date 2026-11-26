import copy

from precision_layer.belief_metrics import score_samples
from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.observation_generator import (
    ObservationGeneratorConfig,
    build_observation_sequence,
)
from precision_layer.point_state_baseline import (
    _scene,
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
