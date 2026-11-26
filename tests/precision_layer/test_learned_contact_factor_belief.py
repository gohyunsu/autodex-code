import copy

import numpy as np

from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.learned_contact_factor_belief import (
    _model,
    contact_token_features,
    token_feature_names,
)
from precision_layer.observation_generator import (
    ObservationGeneratorConfig,
    build_observation_sequence,
)
from precision_layer.procedural_mujoco import (
    make_scene,
    simulate_payload_sensor_trace,
)


def _observation():
    case = generate_cases(GeneratorConfig(
        seed=4, train_count=3, validation_count=1, test_count=1))[0]
    scene = make_scene(case, seed=11, contact_profile="beta")
    trace = simulate_payload_sensor_trace(scene, physics_steps_per_waypoint=5)
    observation = build_observation_sequence(
        case=case,
        scene={
            "case_id": case["case_id"],
            "goal_position": list(scene.goal_position),
        },
        trajectory={
            "case_id": case["case_id"],
            "positions_m": [list(value) for value in scene.trajectory_positions],
        },
        program=case["program"],
        config=ObservationGeneratorConfig(seed=5, view_count=4),
        proprioception_trace=trace)
    emissions = [{
        "none": 0.7,
        "goal": 0.1,
        "boundary": 0.1,
        "movable_neighbour": 0.1,
    } for _ in observation["samples"]]
    return observation, emissions


def test_contact_token_features_are_finite_and_identifier_free():
    observation, emissions = _observation()
    raw, features = contact_token_features(observation, emissions)

    assert raw.shape == (len(observation["samples"]), 4)
    assert features.shape == (
        len(observation["samples"]), 4, len(token_feature_names()))
    assert np.isfinite(raw).all()
    assert np.isfinite(features).all()
    assert not any(
        token in name for name in token_feature_names()
        for token in ("task", "case", "stage", "predicate", "program"))


def test_shared_factor_is_equivariant_to_contact_candidate_permutation():
    import torch

    torch.manual_seed(3)
    model = _model(torch, len(token_feature_names()), hidden_size=8)
    features = torch.randn(5, 4, len(token_feature_names()))
    features[:, 0, -1] = 1.0
    features[:, 1:, -1] = 0.0
    emissions = torch.log_softmax(torch.randn(5, 4), dim=1)
    first = model(features, emissions)
    permutation = torch.tensor([0, 3, 1, 2])
    second = model(features[:, permutation], emissions[:, permutation])
    inverse = torch.argsort(permutation)

    assert torch.allclose(first, second[:, inverse], atol=1e-6, rtol=1e-6)


def test_features_do_not_change_when_observation_metadata_is_renamed():
    observation, emissions = _observation()
    renamed = copy.deepcopy(observation)
    renamed["case_id"] = "different_case_name"
    renamed["program_id"] = "different_program_name"

    first = contact_token_features(observation, emissions)
    second = contact_token_features(renamed, emissions)

    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
