import numpy as np

from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.geometry_contact_history_baseline import (
    contact_history_features,
    feature_names,
)
from precision_layer.observation_generator import (
    ObservationGeneratorConfig,
    build_observation_sequence,
)
from precision_layer.procedural_mujoco import (
    make_scene,
    simulate_payload_sensor_trace,
)


def _inputs():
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
    return case, scene, observation


def test_contact_history_features_have_no_task_or_identifier_tokens():
    case, scene, observation = _inputs()
    names = feature_names()
    features = contact_history_features(
        observation, case["program"], scene, include_wrench=True)

    assert features.shape == (len(scene.trajectory_positions), len(names))
    assert np.isfinite(features).all()
    assert not any(
        token in name for name in names
        for token in ("task", "case", "stage", "predicate", "program"))


def test_wrench_ablation_changes_only_declared_wrench_features():
    case, scene, observation = _inputs()
    with_wrench = contact_history_features(
        observation, case["program"], scene, include_wrench=True)
    without_wrench = contact_history_features(
        observation, case["program"], scene, include_wrench=False)
    names = feature_names()
    wrench_columns = [index for index, name in enumerate(names)
                      if name.startswith("wrench_")]
    other_columns = [index for index in range(len(names))
                     if index not in wrench_columns]

    assert np.array_equal(
        with_wrench[:, other_columns], without_wrench[:, other_columns])
    assert np.all(without_wrench[:, wrench_columns] == 0.0)
    assert np.any(with_wrench[:, wrench_columns] != 0.0)
