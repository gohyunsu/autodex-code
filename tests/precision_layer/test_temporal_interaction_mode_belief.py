from dataclasses import asdict
import json

import numpy as np

from precision_layer.entity_motion_belief import fit_contact_entity_motion
from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.observation_generator import (
    ObservationGeneratorConfig,
    build_observation_sequence,
)
from precision_layer.point_state_baseline import _scene
from precision_layer.procedural_mujoco import (
    evaluate_scene,
    make_scene,
    simulate_observable_environment_trace,
    simulate_payload_sensor_trace,
)
from precision_layer.temporal_interaction_mode_belief import (
    attach_privileged_mode_targets,
    build_temporal_mode_sequences,
    predict_temporal_modes,
    temporal_mode_feature_names,
    train_temporal_mode_model,
)


def _disturbance_case():
    case = next(
        item for item in generate_cases(GeneratorConfig(
            seed=41, train_count=18, validation_count=3, test_count=3))
        if item["partition"] == "train" and any(
            predicate["type"] == "disturbance_budget"
            for stage in item["program"]["stages"]
            for predicate in stage["predicates"]))
    generated = make_scene(case, seed=41, contact_profile="epsilon")
    scene = json.loads(json.dumps(asdict(generated)))
    scene.pop("program")
    trajectory = {
        "case_id": case["case_id"],
        "positions_m": [list(item) for item in generated.trajectory_positions],
    }
    observation = build_observation_sequence(
        case=case, scene=scene, trajectory=trajectory,
        program=case["program"],
        config=ObservationGeneratorConfig(
            seed=42, view_count=4, include_environment_entities=True,
            environment_entity_blackout_count=1,
            environment_entity_blackout_length_samples=2),
        proprioception_trace=simulate_payload_sensor_trace(
            generated, physics_steps_per_waypoint=5),
        environment_trace=simulate_observable_environment_trace(
            generated, physics_steps_per_waypoint=5))
    labels = evaluate_scene(generated, physics_steps_per_waypoint=5)
    identities = ("none", "goal", "boundary", "movable_neighbour")
    contacts = [{
        identity: float(identity == row["native_contact"]["identity"])
        for identity in identities
    } for row in labels]
    parameters = fit_contact_entity_motion(
        [(case["program"], observation, labels)],
        contact_identities=identities,
        transition_model="interaction_mixture")
    return case, scene, observation, labels, contacts, parameters


def test_temporal_mode_features_are_task_identifier_free():
    case, scene, observation, _, contacts, _ = _disturbance_case()
    sequences = build_temporal_mode_sequences(
        observation, case["program"], _scene(scene, case["program"]), contacts)

    assert sequences
    assert all(
        sequence.features.shape == (
            len(observation["samples"]), len(temporal_mode_feature_names()))
        for sequence in sequences)
    assert all(np.isfinite(sequence.features).all() for sequence in sequences)
    assert not any(
        token in name for name in temporal_mode_feature_names()
        for token in ("task", "case", "stage", "predicate", "program"))


def test_privileged_teacher_is_separate_from_deployment_prediction():
    import torch

    case, scene, observation, labels, contacts, parameters = _disturbance_case()
    visible = build_temporal_mode_sequences(
        observation, case["program"], _scene(scene, case["program"]), contacts)
    assert all(sequence.targets is None for sequence in visible)

    taught = attach_privileged_mode_targets(
        visible, observation, labels, parameters)
    assert sum(np.sum(sequence.target_mask) for sequence in taught) > 0
    model, mean, std, _, _ = train_temporal_mode_model(
        torch, taught, seed=3, hidden_size=8, epochs=2,
        learning_rate=1e-3)

    # Held-out prediction needs only deployment-visible feature sequences.
    predicted = predict_temporal_modes(
        torch, model, visible, mean, std, len(observation["samples"]))
    assert len(predicted) == len(observation["samples"])
    assert all(
        np.isclose(sum(probability), 1.0)
        for row in predicted for probability in row.values())
