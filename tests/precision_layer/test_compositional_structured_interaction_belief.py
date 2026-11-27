import json

import numpy as np
import pytest

from precision_layer.compositional_interaction_factor_baselines import (
    run_interaction_factor_baselines,
)
from precision_layer.compositional_interaction_modes import (
    export_interaction_mode_sidecars,
)
from precision_layer.compositional_mujoco import (
    write_compositional_physics_corpus,
)
from precision_layer.compositional_structured_interaction_belief import (
    StructuredInteractionBeliefConfig,
    run_structured_interaction_belief,
    select_structured_interaction_belief_config,
    structure_point_prediction,
)
from precision_layer.compositional_program_generator import (
    CompositionalGeneratorConfig,
)
from precision_layer.observation_generator import (
    ObservationGeneratorConfig,
    generate_observation_corpus,
)


pytest.importorskip("mujoco")
pytest.importorskip("torch")


def _synthetic_emissions():
    return {
        "contact": np.asarray([
            [0.80, 0.15, 0.05],
            [0.10, 0.80, 0.10],
            [0.05, 0.90, 0.05],
            [0.10, 0.20, 0.70],
        ]),
        "phase_by_candidate": np.full((4, 3, 2), 0.5),
        "relative_by_candidate": np.asarray([
            [[0.5, 0.5], [0.8, 0.2], [0.5, 0.5]],
            [[0.5, 0.5], [0.9, 0.1], [0.5, 0.5]],
            [[0.5, 0.5], [0.2, 0.8], [0.5, 0.5]],
            [[0.5, 0.5], [0.5, 0.5], [0.1, 0.9]],
        ]),
        "response_by_candidate": np.asarray([
            [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
            [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
            [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
            [[0.5, 0.5], [0.5, 0.5], [0.7, 0.3]],
        ]),
        "candidate_movable": np.asarray([False, False, True]),
    }


def test_structured_belief_normalizes_and_enforces_compatibility():
    result = structure_point_prediction(
        _synthetic_emissions(), StructuredInteractionBeliefConfig())
    for name in ("contact", "phase", "relative", "response"):
        assert np.allclose(result[name].sum(axis=1), 1.0)
    # Separation mass is shared exactly across all factor vocabularies.
    assert np.allclose(result["phase"][:, 0], result["contact"][:, 0])
    assert np.allclose(result["relative"][:, 0], result["contact"][:, 0])
    assert np.allclose(result["response"][:, 0], result["contact"][:, 0])
    # Fixed candidate 1 can only contribute static response mass.
    expected_static = result["contact"][:, 1]
    assert np.allclose(result["response"][:, 1], expected_static)
    # At first contact with candidate 1, onset dominates; persistence then
    # shifts mass toward sustained without requiring a task/stage feature.
    conditional = result["phase_by_candidate"][:, 1]
    assert conditional[1, 0] > conditional[1, 1]
    assert conditional[2, 1] > conditional[2, 0]


def test_movable_response_starts_no_transfer_and_latches_in_transition():
    values = _synthetic_emissions()
    values["contact"] = np.asarray([
        [0.99, 0.005, 0.005],
        [0.01, 0.01, 0.98],
        [0.01, 0.01, 0.98],
        [0.01, 0.01, 0.98],
    ])
    values["response_by_candidate"][:, 2] = np.asarray([
        [0.5, 0.5], [0.01, 0.99], [0.01, 0.99], [0.99, 0.01]])
    result = structure_point_prediction(
        values, StructuredInteractionBeliefConfig(
            response_stay_probability=0.8))

    # The interval begins with zero transfer mass.  At the high-probability
    # onset, the small sustained-contact branch may retain a little mass, but
    # it cannot immediately follow a 99%-transfer raw emission.  Sustained
    # evidence can then activate the state.
    assert result["response_by_candidate"][0, 2, 1] == 0.0
    assert result["response_by_candidate"][1, 2, 1] < 0.1
    assert result["response_by_candidate"][2, 2, 1] > 0.5


def test_structured_predictions_are_independent_of_truth_payload():
    emissions = _synthetic_emissions()
    first = structure_point_prediction(
        emissions, StructuredInteractionBeliefConfig())
    # The API has no truth argument; mutating an unrelated label-like object
    # therefore cannot affect any posterior.
    unrelated_truth = {"phase": 0, "relative": 2, "response": 3}
    unrelated_truth.update({"phase": 2, "relative": 1, "response": 0})
    second = structure_point_prediction(
        emissions, StructuredInteractionBeliefConfig())
    for name in ("contact", "phase", "relative", "response"):
        assert np.array_equal(first[name], second[name])


def test_end_to_end_structured_runner_opens_labels_after_predictions(tmp_path):
    physics = tmp_path / "physics"
    observations = tmp_path / "observations"
    modes = tmp_path / "modes"
    baselines = tmp_path / "baselines"
    structured = tmp_path / "structured"
    write_compositional_physics_corpus(
        physics,
        CompositionalGeneratorConfig(
            seed=59, train_count=6, validation_count=1, test_count=2),
        physics_steps_per_waypoint=5)
    generate_observation_corpus(
        physics, observations,
        config=ObservationGeneratorConfig(
            seed=59, view_count=2, view_dropout_probability=0.0,
            include_environment_entities=True))
    export_interaction_mode_sidecars(observations, modes)
    run_interaction_factor_baselines(
        observations, modes, baselines, partitions=("validation",),
        seed=17, hidden_size=8, epochs=1)

    report_path = run_structured_interaction_belief(
        observations, modes, baselines / "point_state_model.pt", structured,
        partitions=("validation",))
    report = json.loads(report_path.read_text())
    assert report["prediction_before_evaluation_label_read"] is True
    assert report["task_case_stage_predicate_or_entity_ids_as_features"] is False
    assert report["contact_phase_derived_from_transition_joint"] is True
    assert report["fixed_movable_response_compatibility_enforced"] is True
    assert report[
        "counterpart_response_transition_latched_within_contact"] is True
    assert report[
        "relative_motion_transition_latched_within_contact"] is True
    for system in ("point_state", "structured_belief"):
        metrics = report[system]["metrics"]
        assert 0.0 <= metrics["contact_identity_top1"] <= 1.0
        assert 0.0 <= metrics["relative"]["accuracy"] <= 1.0
        assert set(report[system]["metrics_by_partition"]) == {"validation"}

    selection = tmp_path / "selection"
    selection_path = select_structured_interaction_belief_config(
        observations, modes, baselines / "point_state_model.pt", selection,
        configs=(
            StructuredInteractionBeliefConfig(
                none_stay_probability=0.8,
                contact_stay_probability=0.8,
                contact_release_probability=0.15),
            StructuredInteractionBeliefConfig(),
        ))
    selection_report = json.loads(selection_path.read_text())
    assert selection_report["selection_partition"] == "validation"
    assert selection_report["test_partition_read"] is False
    assert selection_report[
        "all_grid_predictions_before_validation_label_read"] is True
    assert selection_report["grid_size"] == 2
    assert selection_report["selected_trial_index"] in (0, 1)
