import json

import pytest

from precision_layer.compositional_interaction_modes import (
    InteractionModeThresholds,
    derive_interaction_mode_sequence,
    export_interaction_mode_sidecars,
    validate_interaction_mode_sidecar,
)
from precision_layer.compositional_mujoco import (
    write_compositional_physics_corpus,
)
from precision_layer.compositional_program_generator import (
    CompositionalGeneratorConfig,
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
    labels = [
        _waypoint(0, 0.0, "none", 0.1),
        _waypoint(1, 0.01, "movable_0", 0.1),
        _waypoint(2, 0.02, "movable_0", 0.11),
        _waypoint(3, 0.03, "movable_0", 0.115),
    ]

    result = derive_interaction_mode_sequence(
        scene, labels,
        thresholds=InteractionModeThresholds(
            relative_motion_epsilon_m=1e-6,
            transfer_motion_epsilon_m=1e-6))

    assert result[0]["contact_phase"] == "separation"
    assert result[0]["counterpart_response"] == "not_applicable"
    assert result[1]["contact_phase"] == "onset"
    assert result[1]["counterpart_response"] == "no_transfer"
    assert result[2]["relative_motion_mode"] == "sticking"
    assert result[2]["counterpart_response"] == "transfer"
    assert result[3]["relative_motion_mode"] == "sliding"
    assert not validate_interaction_mode_sidecar({"waypoints": result})


def test_export_preserves_privileged_label_separation_and_support(tmp_path):
    physics = tmp_path / "physics"
    observations = tmp_path / "observations"
    output = tmp_path / "interaction_modes"
    write_compositional_physics_corpus(
        physics,
        CompositionalGeneratorConfig(
            seed=41, train_count=6, validation_count=1, test_count=2),
        physics_steps_per_waypoint=1)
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
    first = json.loads((
        output / manifest["cases"][0]["interaction_mode_labels_path"]
    ).read_text())
    assert first["privileged_evaluation_only"] is True
    assert not validate_interaction_mode_sidecar(first)
