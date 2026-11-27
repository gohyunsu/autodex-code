"""Propagate pose uncertainty into geometry-induced patch moments.

The implementation is backend independent: a CAD, SDF, MuJoCo, or collision
library supplies one closest-pair query at a time.  This module only propagates
the supplied entity-pose mixture through that query.  It never reads contact
forces and therefore produces a proximity/contact *candidate*, not a measured
contact.

Each pose covariance is interpreted as a diagonal covariance in a world-frame
local tangent ``[tx, ty, tz, rx, ry, rz]``.  Within each mixture component the
query is linearized by central differences; discrete pose hypotheses are then
combined exactly with the law of total variance.  Strongly multimodal opposing
normals must remain separate hypotheses and are rejected rather than averaged
into a physically meaningless zero normal.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class PairGeometryMeasurement:
    """One deterministic closest-pair query result at fixed poses."""

    signed_gap_m: float
    point_on_a_world_m: Sequence[float]
    normal_on_a_world: Sequence[float]


@dataclass(frozen=True)
class GeometryPatchMoments:
    """Moment representation accepted by the mechanics-belief schema."""

    signed_gap_mean_m: float
    signed_gap_std_m: float
    entity_a_local_centroid_mean_m: tuple[float, float, float]
    entity_a_local_centroid_covariance_diagonal_m2: tuple[float, float, float]
    normal_on_entity_a_world_mean: tuple[float, float, float]

    def as_patch_moments(self) -> dict:
        return {
            "entity_a_local_centroid_mean_m": list(
                self.entity_a_local_centroid_mean_m),
            "entity_a_local_centroid_covariance_diagonal_m2": list(
                self.entity_a_local_centroid_covariance_diagonal_m2),
            "normal_on_entity_a_world_mean": list(
                self.normal_on_entity_a_world_mean),
            "signed_gap_mean_m": self.signed_gap_mean_m,
            "signed_gap_std_m": self.signed_gap_std_m,
        }


GeometryQuery = Callable[
    [Mapping[str, Sequence[float]], Mapping[str, Sequence[float]]],
    PairGeometryMeasurement,
]


def _unit_quaternion(value: object, name: str) -> np.ndarray:
    quaternion = np.asarray(value, dtype=float)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError(f"{name} must be a finite wxyz quaternion")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 0.0:
        raise ValueError(f"{name} cannot be zero")
    return quaternion / norm


def _quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.asarray([
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    ], dtype=float)


def _rotation_vector_quaternion(value: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(value))
    if angle <= 1e-15:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=float)
    half = 0.5 * angle
    return np.concatenate((
        np.asarray([math.cos(half)]),
        math.sin(half) * value / angle,
    ))


def _rotation_matrix(quaternion_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion_wxyz
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
         2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
         2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w),
         1 - 2 * (x * x + y * y)],
    ], dtype=float)


def _pose(hypothesis: Mapping) -> tuple[dict, np.ndarray, float]:
    translation = np.asarray(hypothesis.get("translation_m"), dtype=float)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("translation_m must be a finite XYZ vector")
    quaternion = _unit_quaternion(
        hypothesis.get("quaternion_wxyz"), "quaternion_wxyz")
    covariance_raw = hypothesis.get("covariance_diagonal")
    covariance = (
        np.zeros(6, dtype=float) if covariance_raw is None
        else np.asarray(covariance_raw, dtype=float))
    if (covariance.shape != (6,) or not np.isfinite(covariance).all()
            or np.any(covariance < 0.0)):
        raise ValueError(
            "covariance_diagonal must be null or a non-negative six-vector")
    weight = float(hypothesis.get("weight"))
    if not math.isfinite(weight) or not 0.0 < weight <= 1.0:
        raise ValueError("pose-hypothesis weight must be in (0, 1]")
    return {
        "translation_m": translation,
        "quaternion_wxyz": quaternion,
    }, covariance, weight


def _perturb_pose(pose: Mapping, axis: int, delta: float) -> dict:
    translation = np.asarray(pose["translation_m"], dtype=float).copy()
    quaternion = np.asarray(pose["quaternion_wxyz"], dtype=float).copy()
    if axis < 3:
        translation[axis] += delta
    else:
        rotation = np.zeros(3, dtype=float)
        rotation[axis - 3] = delta
        quaternion = _unit_quaternion(
            _quaternion_multiply(
                _rotation_vector_quaternion(rotation), quaternion),
            "perturbed quaternion",
        )
    return {
        "translation_m": translation,
        "quaternion_wxyz": quaternion,
    }


def _query_vector(
    query: GeometryQuery,
    pose_a: Mapping,
    pose_b: Mapping,
) -> np.ndarray:
    measurement = query(pose_a, pose_b)
    gap = float(measurement.signed_gap_m)
    point = np.asarray(measurement.point_on_a_world_m, dtype=float)
    normal = np.asarray(measurement.normal_on_a_world, dtype=float)
    if (not math.isfinite(gap) or point.shape != (3,)
            or not np.isfinite(point).all() or normal.shape != (3,)
            or not np.isfinite(normal).all()):
        raise ValueError("geometry query returned non-finite data")
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-12:
        raise ValueError("geometry query returned a zero normal")
    translation = np.asarray(pose_a["translation_m"], dtype=float)
    rotation = _rotation_matrix(np.asarray(
        pose_a["quaternion_wxyz"], dtype=float))
    point_local = rotation.T @ (point - translation)
    return np.concatenate((
        np.asarray([gap], dtype=float), point_local, normal / normal_norm))


def _linearized_component(
    query: GeometryQuery,
    pose_a: Mapping,
    covariance_a: np.ndarray,
    pose_b: Mapping,
    covariance_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = _query_vector(query, pose_a, pose_b)
    variance = np.zeros(4, dtype=float)  # gap plus local centroid XYZ
    for entity_index, (pose, covariance) in enumerate((
            (pose_a, covariance_a), (pose_b, covariance_b))):
        for axis, axis_variance in enumerate(covariance):
            if axis_variance <= 0.0:
                continue
            minimum_step = 1e-6 if axis < 3 else 1e-5
            step = max(math.sqrt(float(axis_variance)), minimum_step)
            plus_pose = _perturb_pose(pose, axis, step)
            minus_pose = _perturb_pose(pose, axis, -step)
            plus = _query_vector(
                query,
                plus_pose if entity_index == 0 else pose_a,
                plus_pose if entity_index == 1 else pose_b,
            )
            minus = _query_vector(
                query,
                minus_pose if entity_index == 0 else pose_a,
                minus_pose if entity_index == 1 else pose_b,
            )
            derivative = (plus[:4] - minus[:4]) / (2.0 * step)
            variance += derivative ** 2 * float(axis_variance)
    return mean, variance


def estimate_geometry_patch_moments(
    entity_a_pose_hypotheses: Sequence[Mapping],
    entity_b_pose_hypotheses: Sequence[Mapping],
    query: GeometryQuery,
) -> GeometryPatchMoments:
    """Moment-match one entity-pair patch candidate from pose mixtures."""

    if not entity_a_pose_hypotheses or not entity_b_pose_hypotheses:
        raise ValueError("both entities require at least one pose hypothesis")
    poses_a = [_pose(item) for item in entity_a_pose_hypotheses]
    poses_b = [_pose(item) for item in entity_b_pose_hypotheses]
    if not math.isclose(
            sum(item[2] for item in poses_a), 1.0,
            rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("entity A pose weights must sum to one")
    if not math.isclose(
            sum(item[2] for item in poses_b), 1.0,
            rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("entity B pose weights must sum to one")

    components = []
    for pose_a, covariance_a, weight_a in poses_a:
        for pose_b, covariance_b, weight_b in poses_b:
            mean, variance = _linearized_component(
                query, pose_a, covariance_a, pose_b, covariance_b)
            components.append((weight_a * weight_b, mean, variance))

    weights = np.asarray([item[0] for item in components], dtype=float)
    weights /= weights.sum()
    means = np.stack([item[1] for item in components])
    variances = np.stack([item[2] for item in components])
    combined = np.sum(weights[:, None] * means, axis=0)
    combined_variance = np.sum(
        weights[:, None] * (variances + (means[:, :4] - combined[:4]) ** 2),
        axis=0,
    )
    normal = combined[4:]
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm <= 1e-8:
        raise ValueError(
            "pose mixture has opposing patch normals; keep separate "
            "interaction hypotheses")
    normal /= normal_norm
    return GeometryPatchMoments(
        signed_gap_mean_m=float(combined[0]),
        signed_gap_std_m=math.sqrt(max(float(combined_variance[0]), 0.0)),
        entity_a_local_centroid_mean_m=tuple(map(float, combined[1:4])),
        entity_a_local_centroid_covariance_diagonal_m2=tuple(
            map(float, np.maximum(combined_variance[1:4], 0.0))),
        normal_on_entity_a_world_mean=tuple(map(float, normal)),
    )
