import math

import numpy as np
import pytest

from precision_layer.geometry_patch_belief import (
    PairGeometryMeasurement,
    estimate_geometry_patch_moments,
)
from precision_layer.interaction_posterior import bayesian_interaction_update


def _pose(x, *, variance_x=0.0, weight=1.0):
    return {
        "translation_m": [x, 0.0, 0.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "covariance_diagonal": [variance_x, 0.0, 0.0, 0.0, 0.0, 0.0],
        "weight": weight,
    }


def _unit_sphere_query(pose_a, pose_b):
    center_a = np.asarray(pose_a["translation_m"], dtype=float)
    center_b = np.asarray(pose_b["translation_m"], dtype=float)
    direction = center_b - center_a
    distance = float(np.linalg.norm(direction))
    if distance <= 1e-12:
        raise ValueError("sphere centers coincide")
    normal = direction / distance
    return PairGeometryMeasurement(
        signed_gap_m=distance - 2.0,
        point_on_a_world_m=center_a + normal,
        normal_on_a_world=normal,
    )


def test_known_geometry_maps_pose_uncertainty_to_gap_uncertainty():
    result = estimate_geometry_patch_moments(
        [_pose(0.0)], [_pose(3.0, variance_x=0.1 ** 2)],
        _unit_sphere_query)

    assert result.signed_gap_mean_m == pytest.approx(1.0)
    assert result.signed_gap_std_m == pytest.approx(0.1)
    assert result.entity_a_local_centroid_mean_m == pytest.approx((1, 0, 0))
    assert result.normal_on_entity_a_world_mean == pytest.approx((1, 0, 0))


def test_discrete_pose_mixture_uses_total_variance():
    result = estimate_geometry_patch_moments(
        [_pose(0.0)],
        [_pose(3.0, weight=0.5), _pose(4.0, weight=0.5)],
        _unit_sphere_query)

    assert result.signed_gap_mean_m == pytest.approx(1.5)
    assert result.signed_gap_std_m == pytest.approx(0.5)
    assert result.entity_a_local_centroid_covariance_diagonal_m2 == (
        pytest.approx((0.0, 0.0, 0.0)))


def test_geometry_patch_moments_feed_binary_bayesian_update():
    result = estimate_geometry_patch_moments(
        [_pose(0.0)], [_pose(2.0, variance_x=0.002 ** 2)],
        _unit_sphere_query)
    update = bayesian_interaction_update(
        result.signed_gap_mean_m,
        result.signed_gap_std_m,
        response_log_likelihood_ratio=math.log(3.0),
    )

    assert update.geometry_contact_prior == pytest.approx(0.5)
    assert update.posterior_contact_probability == pytest.approx(0.75)


def test_opposing_normals_are_not_averaged_into_a_fake_patch():
    with pytest.raises(ValueError, match="opposing patch normals"):
        estimate_geometry_patch_moments(
            [_pose(0.0)],
            [_pose(3.0, weight=0.5), _pose(-3.0, weight=0.5)],
            _unit_sphere_query)


def test_invalid_mixture_weights_are_rejected():
    with pytest.raises(ValueError, match="weights must sum to one"):
        estimate_geometry_patch_moments(
            [_pose(0.0, weight=0.7)], [_pose(3.0)],
            _unit_sphere_query)
