import json

import numpy as np
import pytest

from precision_layer.compositional_explicit_belief import (
    _predicate_prediction_arrays,
    build_compositional_explicit_case,
    train_and_export_compositional_explicit_belief,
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
from precision_layer.predicate_graph_history_belief import RELATION_NAMES


pytest.importorskip("mujoco")


def _corpus(tmp_path):
    physics = tmp_path / "physics"
    observations = tmp_path / "observations"
    write_compositional_physics_corpus(
        physics,
        CompositionalGeneratorConfig(
            seed=37, train_count=6, validation_count=1, test_count=2),
        physics_steps_per_waypoint=1)
    generate_observation_corpus(
        physics, observations,
        config=ObservationGeneratorConfig(
            seed=37, view_count=2, view_dropout_probability=0.0,
            include_environment_entities=True))
    return observations


def test_explicit_case_is_variable_graph_and_label_separated(tmp_path):
    root = _corpus(tmp_path)
    manifest = json.loads((root / "estimator_manifest.json").read_text())
    item = manifest["cases"][0]

    deployment = build_compositional_explicit_case(
        root, item, read_labels=False)
    training = build_compositional_explicit_case(
        root, item, read_labels=True)

    assert deployment.predicate_targets is None
    assert training.predicate_targets is not None
    assert deployment.predicate_features.shape[:2] == (
        61, len(deployment.predicate_ids))
    assert deployment.relations.shape == (
        len(RELATION_NAMES), len(deployment.predicate_ids),
        len(deployment.predicate_ids))
    assert np.isfinite(deployment.predicate_features).all()


def test_violation_probability_is_derived_from_active_margin_joint():
    output = np.zeros((1, 1, 5), dtype=float)
    point_margin = np.asarray([[0.0]])
    point_margin_std = np.asarray([[1.0]])
    point_active = np.asarray([[0.5]])

    prediction = _predicate_prediction_arrays(
        output, point_margin, point_margin_std, point_active,
        residual_mean=0.0, residual_std=1.0,
        margin_std_floor=0.05)

    assert prediction["active"][0, 0] == pytest.approx(0.5)
    assert prediction["violation"][0, 0] == pytest.approx(0.25)


def test_explicit_belief_exports_heldout_predictions(tmp_path):
    root = _corpus(tmp_path)
    model_path = tmp_path / "explicit_model.pt"

    samples, report = train_and_export_compositional_explicit_belief(
        root, model_path, seed=9, hidden_size=8,
        contact_hidden_size=8, epochs=1)

    assert model_path.is_file()
    assert samples
    assert {sample["partition"] for sample in samples} == {
        "validation", "test"}
    assert report["violation_derived_from_active_margin_joint"] is True
    assert report["explicit_latent_state"]["contact_entity_categorical_posterior"]
    assert report["prediction_before_evaluation_label_read"] is True
    assert report["task_case_stage_predicate_or_entity_ids_as_features"] is False
