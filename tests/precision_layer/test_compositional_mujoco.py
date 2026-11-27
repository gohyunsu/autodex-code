import math

import numpy as np
import pytest

from precision_layer.compositional_mujoco import (
    build_compositional_model,
    evaluate_compositional_scene,
    make_compositional_scene,
    write_compositional_physics_corpus,
)
from precision_layer.compositional_program_generator import (
    CompositionalGeneratorConfig,
    generate_compositional_cases,
)


mujoco = pytest.importorskip("mujoco")


def _cases():
    return generate_compositional_cases(CompositionalGeneratorConfig(
        seed=13, train_count=12, validation_count=3, test_count=6))


def _predicate_count(program):
    return sum(len(stage["predicates"]) for stage in program["stages"])


def test_variable_entities_compile_directly_to_mujoco_evidence():
    for case in _cases():
        scene = make_compositional_scene(case, seed=13)
        model, spec, entity_geoms, entity_frames = build_compositional_model(scene)
        environment_ids = {
            entity["entity_id"] for entity in case["program"]["entities"]
            if entity["role"] == "environment"}

        assert {entity.entity_id for entity in scene.environment_entities} == environment_ids
        assert environment_ids <= set(entity_geoms)
        assert all(model.geom(names[0]).id >= 0
                   for entity_id, names in entity_geoms.items()
                   if entity_id in environment_ids)
        assert len(spec.relative_transforms) + len(spec.pair_distances) + len(
            spec.displacements) + len(spec.manifolds) == _predicate_count(
                case["program"])
        assert all(
            entity.entity_id in entity_frames
            for entity in scene.environment_entities if entity.movable)


def test_development_and_test_use_disjoint_physical_shape_kinds():
    scenes = [make_compositional_scene(case, seed=13) for case in _cases()]
    development = {
        scene.payload_primitive.kind for scene in scenes
        if scene.partition != "test"}
    held_out = {
        scene.payload_primitive.kind for scene in scenes
        if scene.partition == "test"}

    assert development == {"sphere", "box", "cylinder"}
    assert held_out == {"capsule", "ellipsoid", "composite_cross"}
    assert development.isdisjoint(held_out)


def test_compositional_scene_produces_finite_margin_and_contact_evidence():
    for case in _cases():
        scene = make_compositional_scene(case, seed=13)
        labels = evaluate_compositional_scene(
            scene, physics_steps_per_waypoint=2)

        assert len(labels) == 61
        assert all(len(row["margins"]) == _predicate_count(case["program"])
                   for row in labels)
        assert all(math.isfinite(margin["signed_margin_m"])
                   for row in labels for margin in row["margins"].values())
        valid_contacts = {"none", "goal"} | {
            entity.entity_id for entity in scene.environment_entities}
        assert all(row["native_contact"]["identity"] in valid_contacts
                   for row in labels)
        for row in labels:
            measurement = row["native_contact"]
            patches = measurement["patches"]
            if measurement["identity"] == "none":
                assert patches == []
                continue
            assert measurement["identity"] in {
                patch["counterpart_entity_id"] for patch in patches}
            for patch in patches:
                assert patch["counterpart_entity_id"] in valid_contacts
                assert patch["event_count"] >= 1
                assert np.asarray(patch["centroid_world_m"]).shape == (3,)
                assert np.asarray(
                    patch["payload_local_centroid_m"]).shape == (3,)
                covariance = np.asarray(
                    patch["payload_local_covariance_m2"])
                assert covariance.shape == (3, 3)
                assert np.allclose(covariance, covariance.T)
                assert np.linalg.eigvalsh(covariance).min() >= -1e-15
                normal = np.asarray(patch["normal_on_payload_world"])
                assert np.linalg.norm(normal) == pytest.approx(1.0)
                assert math.isfinite(patch["minimum_signed_gap_m"])
                assert len(patch[
                    "integrated_force_on_payload_world_n"]) == 3


def test_virtual_pose_goal_does_not_create_undeclared_native_contact():
    case = next(
        item for item in _cases()
        if not any(
            predicate["type"] == "required_contact" and
            tuple(predicate["entities"]) == ("payload", "goal")
            for stage in item["program"]["stages"]
            for predicate in stage["predicates"]))
    labels = evaluate_compositional_scene(
        make_compositional_scene(case, seed=13),
        physics_steps_per_waypoint=2)

    assert all(row["native_contact"]["identity"] != "goal" for row in labels)


def test_trajectory_contains_rotation_but_returns_to_goal_orientation():
    cases = _cases()
    for policy_class in ("model_based", "imitation", "language_conditioned"):
        case = next(item for item in cases
                    if item["base_policy_class"] == policy_class)
        scene = make_compositional_scene(case, seed=13)
        quaternions = np.asarray(scene.trajectory_quaternions_wxyz)

        assert np.allclose(quaternions[0], [1, 0, 0, 0])
        assert np.allclose(quaternions[-1], [1, 0, 0, 0])
        assert np.max(np.linalg.norm(
            quaternions[1:-1] - np.asarray([1, 0, 0, 0]), axis=1)) > 0


def test_written_manifest_is_explicit_about_remaining_R1_gaps(tmp_path):
    manifest_path = write_compositional_physics_corpus(
        tmp_path / "corpus",
        CompositionalGeneratorConfig(
            seed=5, train_count=12, validation_count=6, test_count=6),
        physics_steps_per_waypoint=1)
    manifest = __import__("json").loads(manifest_path.read_text())

    assert manifest["case_count"] == 24
    assert manifest["simulator_timestep_s"] == 0.002
    assert manifest["sample_period_s"] == 0.002
    assert manifest["physics_generator_revision"] == (
        "compositional_mujoco_v4_sparse_contact_patches")
    assert manifest["variable_entity_physics_binding_complete"] is True
    assert manifest["split_leakage_audit_passed"] is True
    assert manifest["task_or_archetype_label_emitted"] is False
    assert manifest["interaction_trajectory_contract"][
        "mode_labels_derived_from_privileged_physics"] is True
    patch_contract = manifest["interaction_trajectory_contract"][
        "privileged_sparse_contact_patch_state"]
    assert patch_contract["deployment_visible"] is False
    assert patch_contract["pointwise_force_claim"] is False
    assert manifest["interaction_trajectory_contract"][
        "normal_penetration_m"]["gentle_movable_touch"] < (
            manifest["interaction_trajectory_contract"][
                "normal_penetration_m"]["fixed_or_transfer"])
    assert manifest["passes_R1"] is False
    assert "validated_mesh_geometry_generators" in manifest["R1_missing"]
    for partition in ("train", "validation", "test"):
        for record in manifest["predicate_support_audit"][partition].values():
            assert record["cases_with_satisfied"] > 0
            assert record["cases_with_violation"] > 0
