"""Metric multiview ChArUco-board pose estimation for captured object views.

ZeroDex capture images are already undistorted. Camera extrinsics map the
shared camera world into each camera. One PnP proposal is generated per view,
then a single SE(3) board pose is optimized over all detected corners.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from calibration.charuco import detect, load_board


def _transform(value: np.ndarray | list) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape == (3, 4):
        array = np.vstack((array, [0.0, 0.0, 0.0, 1.0]))
    if array.shape != (4, 4):
        raise ValueError(f"expected 3x4 or 4x4 transform, got {array.shape}")
    return array


def _from_vector(vector: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = Rotation.from_rotvec(vector[:3]).as_matrix()
    result[:3, 3] = vector[3:]
    return result


def _to_vector(transform: np.ndarray) -> np.ndarray:
    return np.r_[
        Rotation.from_matrix(transform[:3, :3]).as_rotvec(),
        transform[:3, 3],
    ]


def _mean_transform(transforms: list[np.ndarray]) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = Rotation.from_matrix(
        np.stack([value[:3, :3] for value in transforms])
    ).mean().as_matrix()
    result[:3, 3] = np.median(
        np.stack([value[:3, 3] for value in transforms]), axis=0
    )
    return result


@dataclass(frozen=True)
class BoardPoseEstimate:
    world_from_board: np.ndarray
    camera_from_world: dict[str, np.ndarray]
    intrinsics_undistorted: dict[str, np.ndarray]
    corner_counts: dict[str, int]
    mean_reprojection_px: float
    median_reprojection_px: float
    max_reprojection_px: float

    def as_dict(self) -> dict:
        return {
            "world_from_board": self.world_from_board.tolist(),
            "corner_counts": self.corner_counts,
            "mean_reprojection_px": self.mean_reprojection_px,
            "median_reprojection_px": self.median_reprojection_px,
            "max_reprojection_px": self.max_reprojection_px,
        }


def estimate_board_pose(
    *,
    image_dir: str | Path,
    board_config: str | Path,
    intrinsics_path: str | Path,
    extrinsics_path: str | Path,
    cameras: tuple[str, ...] | None = None,
    minimum_corners_per_view: int = 4,
) -> BoardPoseEstimate:
    """Estimate the single metric board pose shared by all camera views."""
    image_dir = Path(image_dir).expanduser().resolve()
    intrinsics = json.loads(
        Path(intrinsics_path).expanduser().read_text(encoding="utf-8")
    )
    extrinsics = json.loads(
        Path(extrinsics_path).expanduser().read_text(encoding="utf-8")
    )
    if cameras is None:
        cameras = tuple(sorted(set(intrinsics) & set(extrinsics)))
    _, board, detector = load_board(board_config)
    board_points = np.asarray(board.getChessboardCorners(), dtype=np.float64)

    camera_from_world = {
        camera: _transform(extrinsics[camera]) for camera in cameras
    }
    intrinsic_undistorted = {
        camera: np.asarray(
            intrinsics[camera]["intrinsics_undistort"], dtype=np.float64
        )
        for camera in cameras
    }
    observations: list[tuple[str, np.ndarray, np.ndarray]] = []
    proposals: list[np.ndarray] = []
    corner_counts: dict[str, int] = {}
    for camera in cameras:
        image_path = image_dir / f"{camera}.png"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"missing camera image: {image_path}")
        pixels, identifiers = detect(detector, image)
        corner_counts[camera] = int(len(identifiers))
        if len(identifiers) < minimum_corners_per_view:
            continue
        intrinsic = intrinsic_undistorted[camera]
        ok, rvec, tvec = cv2.solvePnP(
            board_points[identifiers], pixels, intrinsic,
            np.zeros(5, dtype=np.float64), flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            continue
        camera_from_board = np.eye(4, dtype=np.float64)
        camera_from_board[:3, :3] = cv2.Rodrigues(rvec)[0]
        camera_from_board[:3, 3] = tvec.reshape(3)
        proposals.append(
            np.linalg.inv(camera_from_world[camera]) @ camera_from_board
        )
        observations.append(
            (camera, pixels.astype(np.float64), identifiers.astype(np.int32))
        )
    if len(observations) < 2:
        raise RuntimeError(
            "multiview board pose needs at least two usable camera views; "
            f"corner counts were {corner_counts}"
        )

    initial = _to_vector(_mean_transform(proposals))

    def residual(vector: np.ndarray) -> np.ndarray:
        world_from_board = _from_vector(vector)
        chunks = []
        for camera, pixels, identifiers in observations:
            camera_from_board = camera_from_world[camera] @ world_from_board
            rvec = Rotation.from_matrix(
                camera_from_board[:3, :3]
            ).as_rotvec()
            predicted, _ = cv2.projectPoints(
                board_points[identifiers], rvec,
                camera_from_board[:3, 3], intrinsic_undistorted[camera],
                np.zeros(5, dtype=np.float64),
            )
            chunks.append((predicted.reshape(-1, 2) - pixels).ravel())
        return np.concatenate(chunks)

    solution = least_squares(
        residual, initial, loss="soft_l1", f_scale=1.0, max_nfev=300
    )
    errors = np.linalg.norm(residual(solution.x).reshape(-1, 2), axis=1)
    return BoardPoseEstimate(
        world_from_board=_from_vector(solution.x),
        camera_from_world=camera_from_world,
        intrinsics_undistorted=intrinsic_undistorted,
        corner_counts=corner_counts,
        mean_reprojection_px=float(np.mean(errors)),
        median_reprojection_px=float(np.median(errors)),
        max_reprojection_px=float(np.max(errors)),
    )
