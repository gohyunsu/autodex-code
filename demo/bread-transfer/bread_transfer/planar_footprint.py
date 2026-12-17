"""Metric object footprints from calibrated multiview silhouettes.

All Capture4 cameras observe the tabletop from the same half-space. A full
visual hull is consequently weakly constrained along depth. At the measured
ChArUco plane, however, the intersection of the silhouette cones is metric and
well constrained. Broad-face captures recover the bread outline; upright
captures recover its thickness.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .board_pose import BoardPoseEstimate


@dataclass(frozen=True)
class PlanarFootprint:
    contour_board_m: np.ndarray
    contour_canonical_m: np.ndarray
    board_from_canonical: np.ndarray
    pca_extents_m: np.ndarray
    area_m2: float
    grid_step_m: float
    occupied_cells: int

    def as_dict(self) -> dict:
        return {
            "pca_extents_m": self.pca_extents_m.tolist(),
            "area_m2": self.area_m2,
            "grid_step_m": self.grid_step_m,
            "occupied_cells": self.occupied_cells,
            "board_from_canonical": self.board_from_canonical.tolist(),
            "contour_canonical_m": self.contour_canonical_m.tolist(),
        }


def _load_masks(mask_paths: dict[str, str | Path]) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {}
    for camera, path in mask_paths.items():
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"missing segmentation mask: {path}")
        mask = mask > 0
        if int(np.count_nonzero(mask)) < 100:
            raise ValueError(f"implausibly small mask for {camera}: {path}")
        masks[camera] = mask
    return masks


def _project_board_points(
    points_board: np.ndarray,
    *,
    camera: str,
    estimate: BoardPoseEstimate,
) -> tuple[np.ndarray, np.ndarray]:
    camera_from_board = (
        estimate.camera_from_world[camera] @ estimate.world_from_board
    )
    points_camera = (
        camera_from_board[:3, :3] @ points_board.T
        + camera_from_board[:3, 3:4]
    ).T
    projected = (estimate.intrinsics_undistorted[camera] @ points_camera.T).T
    pixels = projected[:, :2] / projected[:, 2:3]
    return pixels, points_camera[:, 2]


def _largest_contour(
    occupancy: np.ndarray,
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> np.ndarray:
    contours, _ = cv2.findContours(
        occupancy.astype(np.uint8), cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        raise RuntimeError("multiview plane intersection has no contour")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    board = np.column_stack(
        (x_values[contour[:, 0]], y_values[contour[:, 1]])
    )
    polygon = Polygon(board).buffer(0)
    if polygon.is_empty:
        raise RuntimeError("plane-intersection contour is not a valid polygon")
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda item: item.area)
    polygon = polygon.simplify(0.001, preserve_topology=True)
    return np.asarray(polygon.exterior.coords[:-1], dtype=np.float64)


def _canonicalize_contour(
    contour_board: np.ndarray,
    occupied_board: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.mean(occupied_board, axis=0)
    values, vectors = np.linalg.eigh(np.cov((occupied_board - center).T))
    width_axis = vectors[:, int(np.argmin(values))]
    height_axis = vectors[:, int(np.argmax(values))]
    coordinates = np.column_stack(
        ((contour_board - center) @ width_axis,
         (contour_board - center) @ height_axis)
    )
    height_span = float(np.ptp(coordinates[:, 1]))
    band = max(0.003, 0.06 * height_span)
    low = coordinates[:, 1] <= coordinates[:, 1].min() + band
    high = coordinates[:, 1] >= coordinates[:, 1].max() - band
    low_chord = float(np.ptp(coordinates[low, 0])) if np.any(low) else 0.0
    high_chord = float(np.ptp(coordinates[high, 0])) if np.any(high) else 0.0
    if high_chord > low_chord:
        height_axis *= -1.0
        coordinates[:, 1] *= -1.0
    if width_axis[0] < 0.0:
        width_axis *= -1.0
        coordinates[:, 0] *= -1.0
    coordinates[:, 0] -= 0.5 * (
        coordinates[:, 0].min() + coordinates[:, 0].max()
    )
    coordinates[:, 1] -= coordinates[:, 1].min()
    basis = np.column_stack((width_axis, height_axis))
    board_from_canonical = np.eye(3, dtype=np.float64)
    board_from_canonical[:2, :2] = basis
    board_from_canonical[:2, 2] = (
        center - basis @ np.mean(coordinates, axis=0)
    )
    extents = np.ptp(coordinates, axis=0)
    return coordinates, board_from_canonical, extents


def reconstruct_planar_footprint(
    *,
    estimate: BoardPoseEstimate,
    mask_paths: dict[str, str | Path],
    grid_step_m: float = 0.0005,
    board_bounds_m: tuple[tuple[float, float], tuple[float, float]] = (
        (-0.08, 0.58), (-0.08, 0.43)
    ),
) -> PlanarFootprint:
    """Intersect all silhouette cones at board z=0 and metricize the result."""
    masks = _load_masks(mask_paths)
    missing = set(masks) - set(estimate.camera_from_world)
    if missing:
        raise ValueError(f"masks lack calibrated cameras: {sorted(missing)}")
    x_values = np.arange(
        board_bounds_m[0][0], board_bounds_m[0][1] + 0.5 * grid_step_m,
        grid_step_m,
    )
    y_values = np.arange(
        board_bounds_m[1][0], board_bounds_m[1][1] + 0.5 * grid_step_m,
        grid_step_m,
    )
    xx, yy = np.meshgrid(x_values, y_values, indexing="xy")
    points = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    keep = np.ones(len(points), dtype=bool)
    for camera, mask in masks.items():
        pixels, depth = _project_board_points(
            points, camera=camera, estimate=estimate
        )
        cols = np.rint(pixels[:, 0]).astype(np.int64)
        rows = np.rint(pixels[:, 1]).astype(np.int64)
        valid = depth > 1e-6
        valid &= (cols >= 0) & (cols < mask.shape[1])
        valid &= (rows >= 0) & (rows < mask.shape[0])
        camera_keep = np.zeros(len(points), dtype=bool)
        indices = np.flatnonzero(valid)
        camera_keep[indices] = mask[rows[indices], cols[indices]]
        keep &= camera_keep
    occupancy = keep.reshape(xx.shape)
    if int(np.count_nonzero(occupancy)) < 100:
        raise RuntimeError("multiview plane intersection is implausibly small")
    contour_board = _largest_contour(occupancy, x_values, y_values)
    occupied_board = points[keep, :2]
    canonical, transform, extents = _canonicalize_contour(
        contour_board, occupied_board
    )
    return PlanarFootprint(
        contour_board_m=contour_board,
        contour_canonical_m=canonical,
        board_from_canonical=transform,
        pca_extents_m=extents,
        area_m2=float(np.count_nonzero(occupancy) * grid_step_m ** 2),
        grid_step_m=float(grid_step_m),
        occupied_cells=int(np.count_nonzero(occupancy)),
    )
