import json

import numpy as np
import pytest

from precision_layer.compositional_history_baseline import (
    build_compositional_history_case,
    contact_feature_names,
    predicate_feature_names,
    train_and_export_compositional_history,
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


def _corpus(tmp_path):
    physics = tmp_path / "physics"
    observations = tmp_path / "observations"
    write_compositional_physics_corpus(
        physics,
        CompositionalGeneratorConfig(
            seed=31, train_count=6, validation_count=1, test_count=2),
        physics_steps_per_waypoint=1)
    generate_observation_corpus(
        physics, observations,
        config=ObservationGeneratorConfig(
            seed=31, view_count=2, view_dropout_probability=0.0,
            include_environment_entities=True))
    return observations


def test_variable_graph_history_features_are_finite_and_id_free(tmp_path):
    root = _corpus(tmp_path)
    manifest = json.loads((root / "estimator_manifest.json").read_text())
    first = manifest["cases"][0]

    case = build_compositional_history_case(
        root, first, read_labels=False)

    assert case.predicate_features
    assert set(case.point_margin_stds) == set(case.predicate_features)
    assert all((value > 0.0).all()
               for value in case.point_margin_stds.values())
    assert set(case.point_active_probabilities) == set(case.predicate_features)
    assert set(case.point_violation_probabilities) == set(case.predicate_features)
    assert all(np.logical_and(value >= 0.0, value <= 1.0).all()
               for value in case.point_active_probabilities.values())
    assert all(np.logical_and(value >= 0.0, value <= 1.0).all()
               for value in case.point_violation_probabilities.values())
    assert all(value.shape == (61, len(predicate_feature_names()))
               for value in case.predicate_features.values())
    assert case.contact_features.shape == (
        len(case.contact_candidates), 61, len(contact_feature_names()))
    assert np.isfinite(case.contact_features).all()
    assert all(np.isfinite(value).all()
               for value in case.predicate_features.values())
    assert not any(
        token in " ".join(predicate_feature_names() + contact_feature_names())
        for token in (first["case_id"], "stage_0", "goal_relation"))


def test_training_labels_are_attached_only_when_requested(tmp_path):
    root = _corpus(tmp_path)
    manifest = json.loads((root / "estimator_manifest.json").read_text())
    first = manifest["cases"][0]

    deployment = build_compositional_history_case(
        root, first, read_labels=False)
    training = build_compositional_history_case(
        root, first, read_labels=True)

    assert deployment.predicate_targets is None
    assert deployment.contact_targets is None
    assert training.predicate_targets is not None
    assert training.contact_targets is not None
    assert set(training.contact_targets) <= set(range(
        len(training.contact_candidates)))


def test_history_baseline_exports_anchored_heldout_predictions(tmp_path):
    root = _corpus(tmp_path)
    model_path = tmp_path / "history_model.pt"

    samples, report = train_and_export_compositional_history(
        root, model_path, seed=7, hidden_size=8, epochs=1)

    assert model_path.is_file()
    assert samples
    assert {sample["partition"] for sample in samples} == {
        "validation", "test"}
    assert report["geometry_point_state_anchored_residual_heads"] is True
    assert report["prediction_before_evaluation_label_read"] is True
    assert report["task_case_stage_predicate_or_entity_ids_as_features"] is False
    assert set(report["metrics"]["partitions"]) == {"validation", "test"}
