import math

import pytest

from precision_layer.interaction_posterior import (
    bayesian_interaction_update,
    gaussian_contact_probability,
)


def test_gaussian_gap_prior_is_a_continuous_physical_event_probability():
    assert math.isclose(gaussian_contact_probability(0.0, 0.002), 0.5)
    assert gaussian_contact_probability(-0.004, 0.002) > 0.97
    assert gaussian_contact_probability(+0.004, 0.002) < 0.03


def test_zero_response_evidence_preserves_geometry_prior():
    update = bayesian_interaction_update(0.001, 0.003)

    assert math.isclose(
        update.posterior_contact_probability,
        update.geometry_contact_prior,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_action_response_likelihood_moves_probability_in_both_directions():
    supporting = bayesian_interaction_update(
        0.0, 0.002, response_log_likelihood_ratio=2.0)
    contradicting = bayesian_interaction_update(
        0.0, 0.002, response_log_likelihood_ratio=-2.0)

    assert supporting.posterior_contact_probability > 0.5
    assert contradicting.posterior_contact_probability < 0.5
    assert math.isclose(
        supporting.posterior_contact_probability,
        1.0 - contradicting.posterior_contact_probability,
        rel_tol=1e-12,
    )


def test_large_likelihood_ratios_are_numerically_stable():
    assert bayesian_interaction_update(
        0.0, 0.001,
        response_log_likelihood_ratio=1000.0,
    ).posterior_contact_probability == 1.0
    assert bayesian_interaction_update(
        0.0, 0.001,
        response_log_likelihood_ratio=-1000.0,
    ).posterior_contact_probability == 0.0


def test_deterministic_geometry_is_not_silently_probability_clipped():
    separated = bayesian_interaction_update(
        0.001, 0.0, response_log_likelihood_ratio=100.0)
    penetrating = bayesian_interaction_update(
        -0.001, 0.0, response_log_likelihood_ratio=-100.0)

    assert separated.geometry_contact_prior == 0.0
    assert separated.posterior_contact_probability == 0.0
    assert penetrating.geometry_contact_prior == 1.0
    assert penetrating.posterior_contact_probability == 1.0


@pytest.mark.parametrize(
    "mean,std,boundary",
    [
        (float("nan"), 0.001, 0.0),
        (0.0, float("inf"), 0.0),
        (0.0, -0.001, 0.0),
        (0.0, 0.001, float("nan")),
    ],
)
def test_invalid_gap_model_is_rejected(mean, std, boundary):
    with pytest.raises(ValueError):
        gaussian_contact_probability(
            mean, std, contact_boundary_m=boundary)


def test_invalid_likelihood_ratio_is_rejected():
    with pytest.raises(ValueError):
        bayesian_interaction_update(
            0.0, 0.001,
            response_log_likelihood_ratio=float("nan"))
