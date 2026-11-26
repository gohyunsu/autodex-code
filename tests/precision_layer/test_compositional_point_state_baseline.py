import copy
import math

import numpy as np
import pytest

from precision_layer.compositional_mujoco import (
    make_compositional_scene,
)
from precision_layer.compositional_point_state_baseline import (
    CompositionalPoseEvaluator,
    estimate_compositional_pose_state_sequence,
    fuse_entity_pose,
    predict_compositional_point_state_sequence,
)
from precision_layer.compositional_program_generator import (
    CompositionalGeneratorConfig,
    generate_compositional_cases,
)


pytest.importorskip("mujoco")


def _case():
    return generate_compositional_cases(CompositionalGeneratorConfig(
        seed=23, train_count=12, validation_count=3, test_count=6))[0]


def _hypothesis(entity_id, translation, quaternion=(1.0, 0.0, 0.0, 0.0)):
    return {
        "entity_id": entity_id,
        "hypotheses": [{
            "translation_m": list(translation),
            "quaternion_wxyz": list(quaternion),
            "covariance_diagonal": [1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4],
            "weight": 1.0,
            "source_ids": ["test_view"],
        }],
    }


def _observation(scene, *, payload_visible=True):
    hypotheses = [
        _hypothesis("goal", scene.goal_position),
        *[_hypothesis(entity.entity_id, entity.position)
          for entity in scene.environment_entities],
    ]
    if payload_visible:
        hypotheses.insert(0, _hypothesis("payload", scene.start_position))
    return {
        "schema": "precision_estimator_observation_sequence_v1",
        "case_id": scene.case_id,
        "partition": scene.partition,
        "program_id": scene.program["program_id"],
        "geometry_known_at_test": True,
        "samples": [{
            "sample_index": 0,
            "timestamp_s": 0.0,
            "base_action": {
                "kind": "cartesian_delta",
                "representation": "translation_m_rotation_vector_rad",
                "values": [0.0] * 6,
            },
            "vision": {
                "frames": [],
                "entity_hypotheses": hypotheses,
                "synchronized": True,
            },
            "proprioception": None,
        }],
    }


def test_weighted_se3_fusion_preserves_nonidentity_orientation():
    angle = 0.2
    quaternion = [math.cos(angle / 2.0), 0.0, math.sin(angle / 2.0), 0.0]
    vision = {"entity_hypotheses": [
        _hypothesis("payload", [0.1, 0.2, 0.3], quaternion)]}

    fused = fuse_entity_pose(vision, "payload")

    assert fused is not None
    assert np.allclose(fused.translation_m, [0.1, 0.2, 0.3])
    assert abs(float(np.dot(fused.quaternion_wxyz, quaternion))) > 0.999999
    assert fused.covariance_diagonal.shape == (6,)


def test_generic_evaluator_uses_variable_entities_and_orientation():
    case = _case()
    scene = make_compositional_scene(case, seed=23)
    evaluator = CompositionalPoseEvaluator(scene)
    states = evaluator.initial_states(
        translation_prior_std_m=0.001, rotation_prior_std_rad=0.01)
    payload = states["payload"]
    states["payload"] = type(payload)(
        np.asarray(scene.goal_position, dtype=float),
        payload.quaternion_wxyz.copy(),
        payload.covariance_diagonal.copy())
    identity = evaluator.margins(states)
    rotated = dict(states)
    angle = 0.3
    payload = states["payload"]
    rotated["payload"] = type(payload)(
        payload.translation_m.copy(),
        np.asarray([math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0]),
        payload.covariance_diagonal.copy())
    changed = evaluator.margins(rotated)

    assert set(identity) == {
        predicate["predicate_id"]
        for stage in case["program"]["stages"]
        for predicate in stage["predicates"]}
    assert changed["goal_relation"] < identity["goal_relation"]


def test_prediction_is_task_id_free_and_supports_all_contact_entities():
    case = _case()
    scene = make_compositional_scene(case, seed=23)
    observation = _observation(scene)

    prediction = predict_compositional_point_state_sequence(
        observation, case["program"], scene)

    assert len(prediction) == 1
    assert {item["predicate_id"] for item in prediction[0]["predicate_beliefs"]} == {
        predicate["predicate_id"]
        for stage in case["program"]["stages"]
        for predicate in stage["predicates"]}
    assert set(prediction[0]["contact_identity_probabilities"]) == {
        "none", "goal", *[entity.entity_id for entity in scene.environment_entities]}
    assert math.isclose(
        sum(prediction[0]["contact_identity_probabilities"].values()), 1.0)


def test_missing_payload_is_propagated_by_full_six_dimensional_action():
    case = _case()
    scene = make_compositional_scene(case, seed=23)
    observation = _observation(scene, payload_visible=False)
    observation = copy.deepcopy(observation)
    observation["samples"][0]["base_action"]["values"] = [
        0.01, 0.0, 0.0, 0.0, 0.1, 0.0]

    prediction = predict_compositional_point_state_sequence(
        observation, case["program"], scene)

    assert len(prediction) == 1
    goal = next(
        item for item in prediction[0]["predicate_beliefs"]
        if item["predicate_id"] == "goal_relation")
    assert math.isfinite(goal["normalized_margin_mean"])
    assert goal["normalized_margin_std"] > 0.0


def test_exported_pose_state_matches_prediction_filter_and_has_no_labels():
    case = _case()
    scene = make_compositional_scene(case, seed=23)
    observation = _observation(scene)

    sequence = estimate_compositional_pose_state_sequence(
        observation, scene,
        translation_prior_std_m=0.004,
        rotation_prior_std_rad=0.05)

    assert len(sequence) == 1
    assert set(sequence[0]) == {
        "payload", "goal",
        *[entity.entity_id for entity in scene.environment_entities]}
    assert np.allclose(
        sequence[0]["payload"].translation_m, scene.start_position)
