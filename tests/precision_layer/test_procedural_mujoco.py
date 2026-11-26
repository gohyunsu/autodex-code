import math

import numpy as np
import pytest

from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.procedural_mujoco import (
    PoseStateEvaluator,
    evaluate_pose_state,
    evaluate_scene,
    make_scene,
    simulate_observable_environment_trace,
    simulate_payload_sensor_trace,
)


def _cases():
    return generate_cases(GeneratorConfig(
        seed=4, train_count=6, validation_count=2, test_count=3))


def test_scene_generation_is_deterministic_and_holds_out_geometry_families():
    cases = _cases()
    first = make_scene(cases[0], seed=11)
    assert first == make_scene(cases[0], seed=11)

    development_shapes = {
        make_scene(case, seed=11).primitive.kind
        for case in cases
        if case["partition"] == "train"
    }
    test_shapes = {
        make_scene(case, seed=11).primitive.kind
        for case in cases
        if case["partition"] == "test"
    }
    assert development_shapes == {"sphere", "box", "cylinder"}
    assert test_shapes == {"capsule", "ellipsoid", "composite_cross"}
    assert development_shapes.isdisjoint(test_shapes)


def test_beta_contact_roles_cycle_without_changing_geometry_holdout():
    cases = _cases()
    scenes = [make_scene(case, seed=11, contact_profile="beta")
              for case in cases]
    for partition in ("train", "validation", "test"):
        partition_scenes = [scene for scene in scenes
                            if scene.partition == partition]
        expected = {"goal", "boundary", "movable_neighbour"}
        if len(partition_scenes) >= 3:
            assert {scene.contact_role for scene in partition_scenes} == expected
        assert all(scene.contact_profile == "beta"
                   for scene in partition_scenes)
    development_shapes = {
        scene.primitive.kind for scene in scenes
        if scene.partition != "test"}
    test_shapes = {
        scene.primitive.kind for scene in scenes
        if scene.partition == "test"}
    assert development_shapes.isdisjoint(test_shapes)


mujoco = pytest.importorskip("mujoco")


@pytest.mark.parametrize("predicate_type", [
    "required_contact", "disturbance_budget", "path_manifold"])
def test_generated_world_returns_finite_privileged_margins(predicate_type):
    cases = _cases()
    case = next(
        item for item in cases
        if any(
            predicate["type"] == predicate_type
            for stage in item["program"]["stages"]
            for predicate in stage["predicates"]
        )
    )
    scene = make_scene(case, seed=11)
    labels = evaluate_scene(scene, physics_steps_per_waypoint=2)
    assert len(labels) == len(scene.trajectory_positions) == 41
    assert labels[-1]["payload_position_m"] == pytest.approx(scene.goal_position)
    assert all(
        math.isfinite(margin["signed_margin_m"])
        for waypoint in labels
        for margin in waypoint["margins"].values()
    )


def test_corrupted_trajectory_has_constraint_violations_not_only_successes():
    case = next(
        item for item in _cases()
        if item["partition"] == "test")
    labels = evaluate_scene(make_scene(case, seed=11), physics_steps_per_waypoint=1)
    guide_states = [
        waypoint["margins"]["guide_membership"]["satisfied"]
        for waypoint in labels
    ]
    assert any(guide_states)
    assert not all(guide_states)


def test_stage_activation_is_derived_from_program_dependencies():
    case = next(
        item for item in _cases()
        if any(
            predicate["type"] == "required_contact"
            for stage in item["program"]["stages"]
            for predicate in stage["predicates"]
        ))
    labels = evaluate_scene(make_scene(case, seed=11), physics_steps_per_waypoint=1)
    assert labels[0]["margins"]["target_contact"]["active"] is False
    assert labels[-1]["margins"]["target_contact"]["active"] is True
    assert len(labels[-1]["completed_stage_ids"]) == 2


def test_reusable_pose_evaluator_matches_one_shot_backend():
    scene = make_scene(_cases()[0], seed=11)
    position = scene.trajectory_positions[7]
    one_shot = evaluate_pose_state(scene, position)
    reusable = PoseStateEvaluator(scene)
    first = reusable.evaluate(position)
    second = reusable.evaluate(
        scene.trajectory_positions[8], goal_position=scene.goal_position)

    assert first == one_shot
    assert set(second) == set(first)


def test_pose_evaluator_accepts_current_movable_neighbour_state():
    case = next(
        item for item in _cases()
        if any(
            predicate["type"] == "disturbance_budget"
            for stage in item["program"]["stages"]
            for predicate in stage["predicates"]
        ))
    scene = make_scene(case, seed=11, contact_profile="beta")
    evaluator = PoseStateEvaluator(scene)
    initial = evaluator.evaluate(scene.start_position)
    displaced = np.asarray(scene.movable_neighbour_position) + [0.02, 0, 0]
    moved = evaluator.evaluate(
        scene.start_position,
        movable_neighbour_position=displaced)

    assert initial["neighbour_motion"].normalized_margin > 0
    assert moved["neighbour_motion"].normalized_margin < 0


def test_beta_sensor_trace_exposes_native_wrench_without_contact_identity():
    scene = make_scene(_cases()[0], seed=11, contact_profile="beta")
    trace = simulate_payload_sensor_trace(
        scene, physics_steps_per_waypoint=5)

    assert len(trace) == len(scene.trajectory_positions)
    assert all(len(row["q"]) == len(row["dq"]) == 6 for row in trace)
    assert all(len(row["wrench"]) == 6 for row in trace)
    assert any(math.sqrt(sum(value * value for value in row["wrench"][:3])) > 0
               for row in trace)
    assert "contact_identity" not in str(trace)


def test_beta_privileged_labels_include_native_contact_identity():
    scene = make_scene(_cases()[0], seed=11, contact_profile="beta")
    labels = evaluate_scene(scene, physics_steps_per_waypoint=5)

    identities = [row["native_contact"]["identity"] for row in labels]
    assert set(identities) <= {
        "none", "goal", "boundary", "movable_neighbour"}
    assert scene.contact_role in identities


def test_gamma_separates_alignment_from_required_contact():
    cases = generate_cases(GeneratorConfig(
        seed=9, train_count=6, validation_count=3, test_count=3))
    case = next(
        item for item in cases
        if item["partition"] == "train" and
        make_scene(item, seed=9, contact_profile="gamma").contact_role == "goal")
    scene = make_scene(case, seed=9, contact_profile="gamma")
    labels = evaluate_scene(scene, physics_steps_per_waypoint=5)
    contact = [row["margins"]["target_contact"] for row in labels]

    assert scene.contact_alignment_offset_m > 0
    assert any(item["active"] and not item["satisfied"] for item in contact)
    assert any(item["active"] and item["satisfied"] for item in contact)


def test_gamma_movable_contact_exceeds_declared_disturbance_budget():
    cases = generate_cases(GeneratorConfig(
        seed=9, train_count=6, validation_count=3, test_count=3))
    for partition in ("train", "validation"):
        case = next(
            item for item in cases
            if item["partition"] == partition and
            make_scene(
                item, seed=9,
                contact_profile="gamma").contact_role == "movable_neighbour")
        labels = evaluate_scene(
            make_scene(case, seed=9, contact_profile="gamma"),
            physics_steps_per_waypoint=5)
        disturbance = [
            row["margins"]["neighbour_motion"] for row in labels]

        assert any(
            item["active"] and not item["satisfied"]
            for item in disturbance)


def test_gamma_environment_trace_exposes_movable_pose_without_margins():
    cases = generate_cases(GeneratorConfig(
        seed=9, train_count=6, validation_count=3, test_count=3))
    case = next(
        item for item in cases
        if item["partition"] == "train" and
        make_scene(
            item, seed=9,
            contact_profile="gamma").contact_role == "movable_neighbour")
    scene = make_scene(case, seed=9, contact_profile="gamma")

    trace = simulate_observable_environment_trace(
        scene, physics_steps_per_waypoint=5)
    positions = [
        row["entity_positions_m"]["movable_neighbour"]
        for row in trace]

    assert len(trace) == len(scene.trajectory_positions)
    assert not np.allclose(positions[0], positions[-1])
    assert "margin" not in str(trace)


def test_epsilon_progressive_push_excites_repeated_entity_motion():
    cases = generate_cases(GeneratorConfig(
        seed=9, train_count=6, validation_count=3, test_count=3))
    case = next(
        item for item in cases
        if item["partition"] == "train" and
        make_scene(
            item, seed=9,
            contact_profile="epsilon").contact_role == "movable_neighbour")
    scene = make_scene(case, seed=9, contact_profile="epsilon")
    labels = evaluate_scene(scene, physics_steps_per_waypoint=5)
    trace = simulate_observable_environment_trace(
        scene, physics_steps_per_waypoint=5)
    positions = np.asarray([
        row["entity_positions_m"]["movable_neighbour"]
        for row in trace])

    assert scene.movable_contact_push_steps >= 3
    assert scene.movable_contact_push_distance_m > 0
    assert sum(
        row["native_contact"]["identity"] == "movable_neighbour"
        for row in labels) >= scene.movable_contact_push_steps
    displacements = np.linalg.norm(positions - positions[0], axis=1)
    assert np.count_nonzero(np.diff(displacements) > 1e-4) >= 6

    privileged_positions = np.asarray([
        row["environment_entity_positions_m"]["movable_neighbour"]
        for row in labels])
    assert np.allclose(privileged_positions, positions)


def test_privileged_environment_positions_are_not_observation_fields():
    cases = generate_cases(GeneratorConfig(
        seed=9, train_count=6, validation_count=3, test_count=3))
    case = next(
        item for item in cases
        if item["partition"] == "train" and
        make_scene(
            item, seed=9,
            contact_profile="epsilon").contact_role == "movable_neighbour")
    scene = make_scene(case, seed=9, contact_profile="epsilon")

    labels = evaluate_scene(scene, physics_steps_per_waypoint=5)
    observation_trace = simulate_observable_environment_trace(
        scene, physics_steps_per_waypoint=5)

    assert labels[0]["environment_entity_positions_m"]
    assert all(
        "environment_entity_positions_m" not in row
        for row in observation_trace)
