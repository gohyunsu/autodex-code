import json

import numpy as np
import pytest

from precision_layer.compositional_history_baseline import contact_feature_names
from precision_layer.compositional_interaction_factor_baselines import (
    run_interaction_factor_baselines,
)
from precision_layer.compositional_interaction_modes import (
    export_interaction_mode_sidecars,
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
pytest.importorskip("torch")


def test_interaction_factor_baselines_are_matched_causal_comparison(tmp_path):
    physics = tmp_path / "physics"
    observations = tmp_path / "observations"
    modes = tmp_path / "modes"
    output = tmp_path / "results"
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
    export_interaction_mode_sidecars(observations, modes)

    report_path = run_interaction_factor_baselines(
        observations, modes, output, seed=17, hidden_size=8, epochs=1)
    report = json.loads(report_path.read_text())

    assert report["prediction_before_evaluation_label_read"] is True
    assert report["task_case_stage_predicate_or_entity_ids_as_features"] is False
    assert report["same_features_heads_parameter_count_and_optimizer"] is True
    assert report["response_class_weight_exponent"] == 0.5
    point = report["baselines"]["point_state"]
    history = report["baselines"]["causal_history"]
    assert point["parameter_count"] == history["parameter_count"]
    assert point["uses_causal_history"] is False
    assert history["uses_causal_history"] is True
    assert np.isfinite(point["loss_first"])
    assert np.isfinite(history["loss_first"])
    assert 0.0 <= point["metrics"]["relative_contact_only"]["accuracy"] <= 1.0
    assert 0.0 <= history["metrics"]["response_contact_only"]["accuracy"] <= 1.0
    assert set(point["metrics_by_partition"]) == {"validation", "test"}
    assert set(history["metrics_by_partition"]) == {"validation", "test"}

    samples = json.loads((output / "causal_history_samples.json").read_text())
    assert samples
    for sample in samples:
        assert len(sample["candidate_movable"]) == len(
            sample["contact_candidates"])
        assert sample["candidate_movable"][0] is False
        for factor in ("contact", "phase", "relative", "response"):
            assert np.isclose(sum(sample["prediction"][factor]), 1.0)
        for factor in (
                "phase_given_oracle_contact",
                "relative_given_oracle_contact",
                "response_given_oracle_contact"):
            assert np.isclose(sum(sample["prediction"][factor]), 1.0)


def test_interaction_features_do_not_contain_identifier_channels():
    names = contact_feature_names()
    forbidden = ("task_id", "case_id", "stage_id", "predicate_id", "entity_id")
    assert all(not any(token in name for token in forbidden) for name in names)
