"""Minimal Bayesian update for a geometry-induced interaction hypothesis.

This module deliberately does *not* decide contact with a hand-written force,
gap, or velocity threshold.  Geometry supplies a probability that a signed gap
is non-positive.  A separately trained or calibrated observation model may
then supply one joint log-likelihood ratio for the recorded action/response
history.  Bayes' rule combines the two in log-odds space.

The update is per candidate patch.  It therefore returns marginal contact
probabilities and does not normalize different patches as though only one
contact could exist.  Multi-contact configurations remain representable.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class InteractionProbabilityUpdate:
    """Auditable result of one binary interaction-hypothesis update."""

    geometry_contact_prior: float
    response_log_likelihood_ratio: float
    posterior_contact_probability: float

    def as_dict(self) -> dict[str, float]:
        return {
            "geometry_contact_prior": self.geometry_contact_prior,
            "response_log_likelihood_ratio": (
                self.response_log_likelihood_ratio),
            "posterior_contact_probability": (
                self.posterior_contact_probability),
        }


def gaussian_contact_probability(
    signed_gap_mean_m: float,
    signed_gap_std_m: float,
    *,
    contact_boundary_m: float = 0.0,
) -> float:
    """Return ``P(gap <= contact_boundary)`` for a Gaussian gap belief.

    ``contact_boundary_m`` defines the physical event being queried.  Its
    default is exact non-positive signed gap; it is not a controller safety
    margin.  A non-zero value must come from the declared geometry/sensor model
    rather than being silently introduced here.
    """

    mean = float(signed_gap_mean_m)
    std = float(signed_gap_std_m)
    boundary = float(contact_boundary_m)
    if not all(math.isfinite(value) for value in (mean, std, boundary)):
        raise ValueError("gap moments and contact boundary must be finite")
    if std < 0.0:
        raise ValueError("signed_gap_std_m must be non-negative")
    if std == 0.0:
        return float(mean <= boundary)
    z = (mean - boundary) / std
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def bayesian_interaction_update(
    signed_gap_mean_m: float,
    signed_gap_std_m: float,
    *,
    response_log_likelihood_ratio: float = 0.0,
    contact_boundary_m: float = 0.0,
) -> InteractionProbabilityUpdate:
    """Fuse geometry and action-conditioned response evidence.

    The supplied likelihood ratio is

    ``log p(response_history | contact) - log p(response_history | no_contact)``.

    It may be produced by a calibrated analytical or learned observation
    model using command, measured robot motion, object-motion history, wrist
    wrench, and optional tactile data.  This function never inspects simulator
    contacts and never fabricates the likelihood ratio from a threshold.
    """

    log_lr = float(response_log_likelihood_ratio)
    if not math.isfinite(log_lr):
        raise ValueError("response_log_likelihood_ratio must be finite")
    prior = gaussian_contact_probability(
        signed_gap_mean_m,
        signed_gap_std_m,
        contact_boundary_m=contact_boundary_m,
    )

    # A deterministic geometry model assigns an exact event probability.  Do
    # not hide an arbitrary numerical probability floor in the research
    # interface.  In normal deployment, pose/shape uncertainty makes the prior
    # non-degenerate.
    if prior == 0.0 or prior == 1.0:
        posterior = prior
    else:
        log_odds = math.log(prior) - math.log1p(-prior) + log_lr
        if log_odds >= 0.0:
            posterior = 1.0 / (1.0 + math.exp(-log_odds))
        else:
            exponential = math.exp(log_odds)
            posterior = exponential / (1.0 + exponential)

    return InteractionProbabilityUpdate(
        geometry_contact_prior=prior,
        response_log_likelihood_ratio=log_lr,
        posterior_contact_probability=posterior,
    )
