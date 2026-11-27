import json
from collections import defaultdict
from dataclasses import asdict

import pytest

from precision_layer.compositional_interaction_modes import (
    derive_interaction_mode_sequence,
    export_interaction_mode_sidecars,
    validate_interaction_mode_sidecar,
)
from precision_layer.compositional_mujoco import (
    evaluate_compositional_scene,
    make_compositional_scene,
    write_compositional_physics_corpus,
)
from precision_layer.compositional_program_generator import (
    CompositionalGeneratorConfig,
    generate_compositional_cases,
)
from precision_layer.observation_generator import (
    ObservationGeneratorConfig,
    generate_observation_corpus,
)


pytest.importorskip("mujoco")


def _waypoint(index, payload_x, contact, movable_x):
    return {
        "waypoint_index": index,
        "payload_position_m": [payload_x, 0.0, 0.0],
        "native_contact": {"identity": contact},
        "environment_entity_positions_m": {
            "movable_0": [movable_x, 0.0, 0.0]},
    }


def test_factored_modes_separate_onset_slip_and_transfer():
    scene = {
        "goal_position": [1.0, 0.0, 0.0],
        "environment_entities": [{
            "entity_id": "movable_0", "movable": True,
            "position": [0.1, 0.0, 0.0]}],
    }
    program = {
        "stages": [{"predicates": [{
            "tolerance": {"unit": "m", "value": 0.001},
        }]}],
    }
    labels = [
        _waypoint(0, 0.0, "none", 0.1),
        _waypoint(1, 0.01, "movable_0", 0.1),
        _waypoint(2, 0.02, "movable_0", 0.11),
        _waypoint(3, 0.03, "movable_0", 0.115),
        _waypoint(4, 0.04, "movable_0", 0.115),
        _waypoint(5, 0.05, "none", 0.115),
        _waypoint(6, 0.06, "movable_0", 0.115),
    ]

    result = derive_interaction_mode_sequence(scene, program, labels)

    assert result[0]["contact_phase"] == "separation"
    assert result[0]["counterpart_response"] == "not_applicable"
    assert result[1]["contact_phase"] == "onset"
    assert result[1]["counterpart_response"] == "no_transfer"
    assert result[2]["relative_motion_mode"] == "sticking"
    assert result[2]["counterpart_response"] == "transfer"
    assert result[3]["relative_motion_mode"] == "sliding"
    assert result[4]["relative_motion_mode"] == "sliding"
    assert result[4]["relative_motion_threshold_m"] == 0.001
    assert result[4][
        "relative_motion_normalized_displacement"] > 1.0
    assert result[4]["counterpart_response"] == "transfer"
    assert result[4]["privileged_motion_m"]["counterpart"] == 0.0
    assert result[4]["privileged_motion_m"][
        "counterpart_accumulated"] > 0.0
    assert result[4]["counterpart_response_threshold_m"] == 0.001
    assert result[4][
        "counterpart_response_normalized_displacement"] > 1.0
    assert result[5]["counterpart_response"] == "not_applicable"
    assert result[6]["counterpart_response"] == "no_transfer"
    assert result[6]["relative_motion_mode"] == "sticking"
    assert result[6]["relative_motion_normalized_displacement"] == 0.0
    assert not validate_interaction_mode_sidecar({"waypoints": result})


def test_export_preserves_privileged_label_separation_and_support(tmp_path):
    physics = tmp_path / "physics"
    observations = tmp_path / "observations"
    output = tmp_path / "interaction_modes"
    write_compositional_physics_corpus(
        physics,
        CompositionalGeneratorConfig(
            seed=41, train_count=6, validation_count=1, test_count=2),
        physics_steps_per_waypoint=5)
    generate_observation_corpus(
        physics, observations,
        config=ObservationGeneratorConfig(
            seed=41, view_count=2, view_dropout_probability=0.0,
            include_environment_entities=True))

    manifest_path = export_interaction_mode_sidecars(observations, output)
    manifest = json.loads(manifest_path.read_text())

    assert manifest["privileged_evaluation_only"] is True
    assert manifest["passes_R2"] is False
    assert len(manifest["cases"]) == 9
    assert manifest["missing_nontrivial_train_support"] == {}
    assert manifest["train_support_sufficient_for_all_declared_factors"] is True
    assert manifest["response_episode_support_sufficient"] is False
    assert manifest["insufficient_response_episode_support"]
    assert manifest["relative_episode_support_sufficient"] is False
    assert manifest["insufficient_relative_episode_support"]
    assert manifest["support_counts"]["train"]["relative_motion_mode"][
        "sticking"] > 0
    assert manifest["support_counts"]["train"]["counterpart_response"][
        "no_transfer"] > 0
    first = json.loads((
        output / manifest["cases"][0]["interaction_mode_labels_path"]
    ).read_text())
    assert first["privileged_evaluation_only"] is True
    assert not validate_interaction_mode_sidecar(first)


def test_fixed_counterpart_has_matched_sticking_and_sliding_physics():
    cases = generate_compositional_cases(CompositionalGeneratorConfig(
        seed=41, train_count=6, validation_count=1, test_count=2))
    case = next(item for item in cases if any(
        predicate["type"] == "signed_clearance"
        for stage in item["program"]["stages"]
        for predicate in stage["predicates"]))
    scene = make_compositional_scene(case, seed=41)
    privileged = evaluate_compositional_scene(
        scene, physics_steps_per_waypoint=2)
    sequence = derive_interaction_mode_sequence(
        asdict(scene), case["program"], privileged)

    modes_by_identity = defaultdict(set)
    for row in sequence:
        if row["contact_identity"] != "none":
            modes_by_identity[row["contact_identity"]].add(
                row["relative_motion_mode"])

    assert any(
        {"sticking", "sliding"} <= modes
        for identity, modes in modes_by_identity.items()
        if identity.startswith("boundary_"))
