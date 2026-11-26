from dataclasses import asdict
import json
import math

import numpy as np

from precision_layer.entity_motion_belief import (
    _probability_norm_exceeds,
    fit_contact_entity_motion,
    predict_entity_motion_sequence,
)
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
from precision_layer.structured_graph_belief import score_entity_motion_support


def test_radial_gaussian_probability_separates_motion_from_uncertainty():
    threshold = 0.01
    inside = _probability_norm_exceeds(
        np.zeros(3), np.full(3, 1e-8), threshold)
    outside = _probability_norm_exceeds(
        np.asarray([0.02, 0.0, 0.0]), np.full(3, 1e-8), threshold)

    assert inside[0] < 1e-6
    assert inside[1] > 0.009
    assert outside[0] > 1.0 - 1e-6
    assert outside[1] < -0.009


def test_radial_gaussian_probability_matches_central_chi_tail():
    sigma = 0.004
    threshold = 0.006
    predicted, _, _ = _probability_norm_exceeds(
        np.zeros(3), np.full(3, sigma ** 2), threshold)
    ratio = threshold / sigma
    expected = (
        math.erfc(ratio / math.sqrt(2.0))
        + math.sqrt(2.0 / math.pi) * ratio
        * math.exp(-0.5 * ratio ** 2))

    assert abs(predicted - expected) < 0.015


def test_continuous_entity_motion_tracks_and_propagates_bound_entity():
    case = next(
        item for item in generate_cases(GeneratorConfig(
            seed=19, train_count=12, validation_count=3, test_count=3))
        if item["partition"] == "train" and any(
            predicate["type"] == "disturbance_budget"
            for stage in item["program"]["stages"]
            for predicate in stage["predicates"]))
    generated = make_scene(case, seed=19, contact_profile="gamma")
    scene = json.loads(json.dumps(asdict(generated)))
    scene.pop("program")
    trajectory = {
        "case_id": case["case_id"],
        "positions_m": [list(item) for item in generated.trajectory_positions],
    }
    proprioception = simulate_payload_sensor_trace(
        generated, physics_steps_per_waypoint=5)
    environment = simulate_observable_environment_trace(
        generated, physics_steps_per_waypoint=5)
    observation = build_observation_sequence(
        case=case, scene=scene, trajectory=trajectory,
        program=case["program"],
        config=ObservationGeneratorConfig(
            seed=19, view_count=4, include_environment_entities=True),
        proprioception_trace=proprioception,
        environment_trace=environment)
    labels = evaluate_scene(generated, physics_steps_per_waypoint=5)

    parameters = fit_contact_entity_motion(
        [(case["program"], observation, labels)],
        contact_identities=(
            "none", "goal", "boundary", "movable_neighbour"))
    contact = [{
        identity: float(identity == row["native_contact"]["identity"])
        for identity in (
            "none", "goal", "boundary", "movable_neighbour")
    } for row in labels]
    predictions = predict_entity_motion_sequence(
        observation, case["program"],
        _scene(scene, case["program"]), contact, parameters)
    predicate_id = next(iter(predictions[-1]))

    assert len(predictions) == len(labels)
    assert parameters["training_contact_transitions"] > 0
    assert predictions[-1][predicate_id]["measurement_used"] is True
    assert predictions[-1][predicate_id]["probability_violation"] > (
        predictions[0][predicate_id]["probability_violation"])
    assert any(abs(value) > 1e-5 for value in predictions[-1][
        predicate_id]["relative_twist_mean"][:3])

    contact_only = dict(parameters, use_pose_measurements=False)
    contact_predictions = predict_entity_motion_sequence(
        observation, case["program"],
        _scene(scene, case["program"]), contact, contact_only)
    assert all(
        not row[predicate_id]["measurement_used"]
        for row in contact_predictions)

    response_parameters = fit_contact_entity_motion(
        [(case["program"], observation, labels)],
        contact_identities=(
            "none", "goal", "boundary", "movable_neighbour"),
        transition_model="response_linear")
    response_predictions = predict_entity_motion_sequence(
        observation, case["program"],
        _scene(scene, case["program"]), contact, response_parameters)
    assert response_parameters["transition_model"] == "response_linear"
    assert len(response_parameters["response_feature_names"]) == 9
    assert np.asarray(
        response_parameters["response_motion_weights"]).shape == (10, 3)
    assert all(
        np.isfinite(row[predicate_id]["probability_violation"])
        for row in response_predictions)


def test_interaction_mixture_uses_privileged_motion_only_for_training():
    case = next(
        item for item in generate_cases(GeneratorConfig(
            seed=23, train_count=18, validation_count=3, test_count=3))
        if item["partition"] == "train" and any(
            predicate["type"] == "disturbance_budget"
            for stage in item["program"]["stages"]
            for predicate in stage["predicates"]))
    generated = make_scene(case, seed=23, contact_profile="epsilon")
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
            seed=23, view_count=4, include_environment_entities=True,
            environment_entity_blackout_count=1,
            environment_entity_blackout_length_samples=3),
        proprioception_trace=simulate_payload_sensor_trace(
            generated, physics_steps_per_waypoint=5),
        environment_trace=simulate_observable_environment_trace(
            generated, physics_steps_per_waypoint=5))
    labels = evaluate_scene(generated, physics_steps_per_waypoint=5)
    identities = ("none", "goal", "boundary", "movable_neighbour")
    parameters = fit_contact_entity_motion(
        [(case["program"], observation, labels)],
        contact_identities=identities,
        transition_model="interaction_mixture")
    contact = [{
        identity: float(identity == row["native_contact"]["identity"])
        for identity in identities
    } for row in labels]

    # Deployment prediction receives no privileged labels.
    predictions = predict_entity_motion_sequence(
        observation, case["program"],
        _scene(scene, case["program"]), contact, parameters)
    predicate_id = next(iter(predictions[-1]))
    mode_names = parameters["interaction_mode_names"]

    assert parameters["schema"] == (
        "precision_interaction_mode_entity_motion_v1")
    assert parameters["privileged_positions_used_for_train_targets_only"]
    assert sum(parameters["training_mode_hard_counts"]) == (
        parameters["training_contact_transitions"])
    assert mode_names == [
        "contact_without_transfer", "contact_with_transfer"]
    assert np.asarray(parameters["interaction_motion_gains"]).shape == (2, 2)
    assert np.asarray(parameters["interaction_mode_transition"]).shape == (2, 2)
    assert all(
        math.isclose(sum(row[predicate_id][
            "interaction_mode_probabilities"].values()), 1.0,
            rel_tol=1e-7, abs_tol=1e-7)
        for row in predictions)
    assert all(
        np.isfinite(row[predicate_id]["probability_violation"])
        for row in predictions)


def test_entity_motion_support_metrics_separate_occluded_contact_samples():
    def sample(index, *, visible, contact, probability, violated, margin):
        return {
            "sample_id": f"case:waypoint_{index:04d}",
            "prediction": {"predicate_beliefs": [{
                "predicate_id": "disturbance",
                "probability_violation": probability,
                "normalized_margin_mean": margin + 0.1,
                "normalized_margin_std": 0.2,
                "entity_motion_belief": {
                    "entity_id": "neighbour",
                    "measurement_used": visible,
                },
            }]},
            "truth": {
                "predicates": [{
                    "predicate_id": "disturbance",
                    "active": True,
                    "violated": violated,
                    "normalized_margin": margin,
                }],
                "contact_identity": contact,
            },
        }

    metrics = score_entity_motion_support([
        sample(0, visible=True, contact="none", probability=0.1,
               violated=False, margin=0.5),
        sample(1, visible=False, contact="neighbour", probability=0.8,
               violated=True, margin=-0.4),
        sample(2, visible=False, contact="none", probability=0.2,
               violated=False, margin=0.2),
    ])

    assert metrics["visible"]["count"] == 1
    assert metrics["occluded"]["count"] == 2
    assert metrics["occluded_bound_contact"]["count"] == 1
    assert metrics["occluded_bound_contact"]["false_safe"] == 0.0
    assert metrics["subset_assignment_uses_evaluation_labels_only"] is True


def test_supplied_temporal_mode_posterior_is_used_without_truth_access():
    case = next(
        item for item in generate_cases(GeneratorConfig(
            seed=29, train_count=18, validation_count=3, test_count=3))
        if item["partition"] == "train" and any(
            predicate["type"] == "disturbance_budget"
            for stage in item["program"]["stages"]
            for predicate in stage["predicates"]))
    generated = make_scene(case, seed=29, contact_profile="epsilon")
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
            seed=29, view_count=4, include_environment_entities=True),
        proprioception_trace=simulate_payload_sensor_trace(
            generated, physics_steps_per_waypoint=5),
        environment_trace=simulate_observable_environment_trace(
            generated, physics_steps_per_waypoint=5))
    labels = evaluate_scene(generated, physics_steps_per_waypoint=5)
    identities = ("none", "goal", "boundary", "movable_neighbour")
    parameters = fit_contact_entity_motion(
        [(case["program"], observation, labels)],
        contact_identities=identities,
        transition_model="interaction_mixture")
    contacts = [{
        identity: float(identity == row["native_contact"]["identity"])
        for identity in identities
    } for row in labels]
    entity_id = next(
        predicate["entities"][0]
        for stage in case["program"]["stages"]
        for predicate in stage["predicates"]
        if predicate["type"] == "disturbance_budget")
    supplied = [{entity_id: [0.2, 0.8]} for _ in labels]

    predictions = predict_entity_motion_sequence(
        observation, case["program"], _scene(scene, case["program"]),
        contacts, parameters, interaction_mode_beliefs=supplied)
    predicate_id = next(iter(predictions[-1]))

    assert all(row[predicate_id]["interaction_mode_posterior_source"] ==
               "causal_temporal_model" for row in predictions)
    assert all(np.isclose(row[predicate_id][
        "interaction_mode_probabilities"]["contact_with_transfer"], 0.8)
        for row in predictions)
