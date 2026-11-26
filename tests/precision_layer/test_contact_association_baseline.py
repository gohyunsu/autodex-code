import math

from precision_layer.contact_association_baseline import (
    CONTACT_IDENTITIES,
    predict_geometry_contact_sequence,
)
from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.observation_generator import (
    ObservationGeneratorConfig,
    build_observation_sequence,
)
from precision_layer.procedural_mujoco import (
    make_scene,
    simulate_payload_sensor_trace,
)


def test_geometry_contact_baseline_is_normalized_and_task_id_free():
    case = generate_cases(GeneratorConfig(
        seed=4, train_count=3, validation_count=1, test_count=1))[0]
    scene = make_scene(case, seed=11, contact_profile="beta")
    trajectory = {
        "case_id": case["case_id"],
        "positions_m": [list(value) for value in scene.trajectory_positions],
    }
    scene_mapping = {
        "case_id": case["case_id"],
        "goal_position": list(scene.goal_position),
    }
    trace = simulate_payload_sensor_trace(
        scene, physics_steps_per_waypoint=5)
    observation = build_observation_sequence(
        case=case, scene=scene_mapping, trajectory=trajectory,
        program=case["program"],
        config=ObservationGeneratorConfig(seed=5, view_count=4),
        proprioception_trace=trace)

    predictions = predict_geometry_contact_sequence(
        observation, case["program"], scene)

    assert len(predictions) == len(scene.trajectory_positions)
    assert all(tuple(prediction) == CONTACT_IDENTITIES
               for prediction in predictions)
    assert all(math.isclose(sum(prediction.values()), 1.0)
               for prediction in predictions)
    assert predictions[0]["none"] > max(
        predictions[0][identity] for identity in CONTACT_IDENTITIES[1:])
    assert any(prediction["none"] == 0.0 for prediction in predictions)
