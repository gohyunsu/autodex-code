import math

import numpy as np
import pytest

from precision_layer.patch_response_likelihood import (
    _metrics,
    _patch_targets,
    calibrated_posterior_and_likelihood_ratio,
    response_feature_names,
)


def test_response_features_exclude_geometry_prior_and_current_gap_proxies():
    names = response_feature_names()

    assert "point_contact_probability" not in names
    assert not any(name.startswith("candidate_relative_translation_")
                   for name in names)
    assert not any(name.startswith("candidate_std_") for name in names)
    assert "candidate_visible" not in names
    assert "candidate_hypothesis_count" not in names
    assert "wrench_0" in names
    assert "candidate_motion_history_present" in names
    assert "candidate_window_100ms_history_present" in names


def test_sparse_patch_labels_support_simultaneous_contacts():
    labels = {
        "waypoints": [
            {"native_contact": {"patches": []}},
            {"native_contact": {"patches": [
                {"counterpart_entity_id": "left"},
                {"counterpart_entity_id": "right"},
            ]}},
        ]}
    targets = _patch_targets(labels, ["left", "right"], 2)

    assert targets.tolist() == [[0.0, 1.0], [0.0, 1.0]]


def test_calibrated_logit_is_converted_to_likelihood_ratio_by_prior_removal():
    calibration = {
        "logit_scale": 2.0,
        "logit_bias": -0.5,
        "validation_contact_prior": 0.2,
    }
    raw = np.asarray([[0.0, 1.0]], dtype=float)
    posterior, log_lr = calibrated_posterior_and_likelihood_ratio(
        raw, calibration)
    prior_logit = math.log(0.2) - math.log(0.8)

    assert posterior[0, 0] == pytest.approx(1.0 / (1.0 + math.exp(0.5)))
    assert log_lr[0, 0] == pytest.approx(-0.5 - prior_logit)
    assert log_lr[0, 1] == pytest.approx(1.5 - prior_logit)


def test_invalid_calibration_is_rejected():
    with pytest.raises(ValueError):
        calibrated_posterior_and_likelihood_ratio(
            np.asarray([0.0]), {
                "logit_scale": 1.0,
                "logit_bias": 0.0,
                "validation_contact_prior": 1.0,
            })


def test_binary_metrics_include_ranking_and_constant_scores():
    metrics = _metrics(
        np.asarray([0.1, 0.8, 0.2, 0.9]),
        np.asarray([0, 1, 0, 1]),
    )

    assert metrics["auroc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["positive_rate"] == pytest.approx(0.5)
    assert metrics["positive_probability_mean"] == pytest.approx(0.85)
    assert metrics["negative_probability_mean"] == pytest.approx(0.15)
