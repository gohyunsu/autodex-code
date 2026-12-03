"""v8 object_processing axis symmetry for precision-key tabletop poses."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .geometry import validate_se3


@dataclass(frozen=True)
class AxialSymmetry:
    axis_local: np.ndarray
    end_exchange_axis_local: np.ndarray | None
    center_local: np.ndarray

    @property
    def end_exchange(self) -> bool:
        return self.end_exchange_axis_local is not None


@dataclass(frozen=True)
class ObjectSymmetry:
    """Machine-readable rotational symmetry declared by one CAD asset.

    ``fold=None`` denotes a continuous rotation.  The object centre is kept
    here because comparing raw SE(3) translations is wrong whenever a
    symmetry operation changes the asset-frame origin.
    """

    center_local: np.ndarray
    axes: tuple[tuple[np.ndarray, int | None], ...]
    symmetry_type: str

    @property
    def continuous_axis_local(self) -> np.ndarray | None:
        axes = [axis for axis, fold in self.axes if fold is None]
        return axes[0] if len(axes) == 1 else None

    @property
    def exchanges_continuous_axis_ends(self) -> bool:
        axis = self.continuous_axis_local
        if axis is None:
            return False
        return any(
            fold == 2 and abs(float(np.dot(axis, other))) < 1e-4
            for other, fold in self.axes)


def _axis(value, *, name: str) -> np.ndarray:
    axis = np.asarray(value, dtype=np.float64)
    if axis.shape != (3,) or not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} must be a finite 3-vector")
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12:
        raise ValueError(f"{name} must be non-zero")
    return axis / norm


def load_object_symmetry(
    object_root: Path, object_name: str,
) -> ObjectSymmetry | None:
    """Load any object_processing rotational symmetry declaration.

    This deliberately returns ``None`` when an asset declares no symmetry;
    identity is then the only equivalent pose.  It supports continuous and
    finite folds without assigning task semantics from an object-family name.
    """
    path = (Path(object_root) / object_name / "processed_data" / "info" /
            "symmetry.json")
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    axes_raw = data.get("axes")
    if not isinstance(axes_raw, list) or not axes_raw:
        return None
    axes = []
    for index, item in enumerate(axes_raw):
        if not isinstance(item, dict):
            raise ValueError(f"{object_name}: symmetry axis {index} is invalid")
        axis = _axis(item.get("axis"), name=f"symmetry axis {index}")
        raw_fold = item.get("fold")
        if raw_fold in ("inf", "Cinf", None):
            fold = None
        else:
            fold = int(raw_fold)
            if fold < 2:
                raise ValueError(
                    f"{object_name}: symmetry fold must be at least two")
        axes.append((axis, fold))
    center = np.asarray(data.get("center", [0., 0., 0.]), dtype=np.float64)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError(f"{object_name}: symmetry center must be finite")
    return ObjectSymmetry(
        center_local=center,
        axes=tuple(axes),
        symmetry_type=str(data.get("type", "declared")),
    )


def _axis_angle_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    skew = np.array([[0., -axis[2], axis[1]],
                     [axis[2], 0., -axis[0]],
                     [-axis[1], axis[0], 0.]])
    return (np.eye(3) + np.sin(angle) * skew
            + (1. - np.cos(angle)) * (skew @ skew))


def symmetry_aware_pose_residual(
    first: np.ndarray,
    second: np.ndarray,
    symmetry: ObjectSymmetry | None,
) -> tuple[float, float]:
    """Return centre distance (mm) and rotation error modulo symmetry.

    A single continuous axis is handled analytically.  Its direction remains
    directed for C∞ (e.g. an open socket), and becomes unoriented only when a
    declared perpendicular two-fold rotation exchanges the ends (D∞ key).
    Finite symmetries are enumerated exactly from the declared folds.
    """
    first = validate_se3(first, name="first object pose")
    second = validate_se3(second, name="second object pose")
    center = (np.zeros(3, dtype=np.float64) if symmetry is None else
              symmetry.center_local)
    first_center = first[:3, :3] @ center + first[:3, 3]
    second_center = second[:3, :3] @ center + second[:3, 3]
    distance_mm = float(np.linalg.norm(first_center - second_center) * 1000.)

    if symmetry is not None and symmetry.continuous_axis_local is not None:
        axis = symmetry.continuous_axis_local
        first_axis = first[:3, :3] @ axis
        second_axis = second[:3, :3] @ axis
        cosine = float(np.dot(first_axis, second_axis))
        if symmetry.exchanges_continuous_axis_ends:
            cosine = abs(cosine)
        angle_deg = float(np.degrees(np.arccos(np.clip(
            cosine, -1., 1.))))
        return distance_mm, angle_deg

    rotations = [np.eye(3)]
    if symmetry is not None:
        for axis, fold in symmetry.axes:
            if fold is None:
                continue
            steps = [_axis_angle_rotation(axis, 2. * np.pi * index / fold)
                     for index in range(fold)]
            rotations = [base @ step for base in rotations for step in steps]
    relative = first[:3, :3].T @ second[:3, :3]
    angle_deg = min(float(np.degrees(np.arccos(np.clip(
        (np.trace(relative @ rotation) - 1.) / 2., -1., 1.))))
                    for rotation in rotations)
    return distance_mm, angle_deg


def load_axial_symmetry(object_root: Path, object_name: str) -> AxialSymmetry:
    """Read the cylinder's local axis from its own v8 asset, not legacy IDs."""
    root = Path(object_root) / object_name / "processed_data" / "info"
    path = root / "symmetry.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("type") not in ("Cinf", "Dinf"):
        raise ValueError(f"{object_name}: expected Cinf or Dinf symmetry")
    axes = data.get("axes")
    if not isinstance(axes, list):
        raise ValueError(f"{object_name}: symmetry axes missing")
    continuous = [_axis(item.get("axis"), name="continuous axis")
                  for item in axes if item.get("fold") in ("inf", "Cinf")]
    if len(continuous) != 1:
        raise ValueError(f"{object_name}: expected one continuous symmetry axis")
    axis = continuous[0]
    flips = [_axis(item.get("axis"), name="end-exchange axis")
             for item in axes if item.get("fold") == 2]
    perpendicular = [value for value in flips
                     if abs(float(np.dot(value, axis))) < 1e-4]
    if data["type"] == "Dinf" and not perpendicular:
        raise ValueError(f"{object_name}: Dinf end-exchange axis missing")
    if data["type"] == "Cinf" and flips:
        raise ValueError(f"{object_name}: Cinf must not exchange open and closed ends")
    if data["type"] == "Dinf" and "center" not in data:
        raise ValueError(f"{object_name}: Dinf symmetry center is missing")
    center = np.asarray(data.get("center", [0., 0., 0.]), dtype=np.float64)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError(f"{object_name}: symmetry center must be finite")
    return AxialSymmetry(axis, perpendicular[0] if perpendicular else None,
                         center)


def snap_axisymmetric_tabletop_pose(
    pose_robot: np.ndarray,
    *,
    object_root: Path,
    object_name: str,
    max_axis_error_deg: float = 20.0,
) -> np.ndarray:
    """Express a cylinder pose in its v8 tabletop frame about its CAD center.

    Both the small axis snap and a D∞ end exchange change the local origin.
    Preserve the observed physical center while choosing the v8 orientation;
    the stock scene builder separately raises a key that penetrates the table.
    """
    observed = validate_se3(pose_robot, name="observed cylinder pose")
    snapped, stem, _ = match_axisymmetric_tabletop_pose(
        observed, object_root=object_root, object_name=object_name,
        max_axis_error_deg=max_axis_error_deg)
    symmetry = load_axial_symmetry(object_root, object_name)
    center = symmetry.center_local
    center_robot = observed[:3, :3] @ center + observed[:3, 3]
    tabletop = validate_se3(np.load(
        Path(object_root) / object_name / "processed_data" / "info" /
        "tabletop" / f"{stem}.npy"), name=f"tabletop {stem}")
    if (symmetry.end_exchange and
            np.dot(snapped[:3, :3] @ symmetry.axis_local,
                   tabletop[:3, :3] @ symmetry.axis_local) < 0):
        axis = symmetry.end_exchange_axis_local
        flip = 2.0 * np.outer(axis, axis) - np.eye(3)
        snapped[:3, :3] = snapped[:3, :3] @ flip
    snapped[:3, 3] = center_robot - snapped[:3, :3] @ center
    return validate_se3(snapped, name="center-preserving v8 cylinder pose")


def match_axisymmetric_tabletop_pose(
    pose_robot: np.ndarray,
    *,
    object_root: Path,
    object_name: str,
    max_axis_error_deg: float = 20.0,
) -> tuple[np.ndarray, str, float]:
    """Return snapped D∞ key pose, selected v8 stem and axis residual."""
    pose = validate_se3(pose_robot)
    if not np.isfinite(max_axis_error_deg) or not 0 < max_axis_error_deg < 180:
        raise ValueError("max_axis_error_deg must be in (0, 180)")
    symmetry = load_axial_symmetry(object_root, object_name)
    tabletop_dir = (Path(object_root) / object_name / "processed_data" /
                    "info" / "tabletop")
    tabletop_files = sorted(tabletop_dir.glob("*.npy"))
    if not tabletop_files:
        raise FileNotFoundError(f"{object_name}: v8 tabletop poses missing")

    estimated_axis = pose[:3, :3] @ symmetry.axis_local
    best_rotation = None
    best_stem = None
    best_error = float("inf")
    for path in tabletop_files:
        tabletop = validate_se3(np.load(path), name=f"tabletop {path.name}")
        rotation = tabletop[:3, :3].copy()
        table_axis = rotation @ symmetry.axis_local
        if symmetry.end_exchange and np.dot(estimated_axis, table_axis) < 0:
            flip_axis = symmetry.end_exchange_axis_local
            flip_rotation = 2.0 * np.outer(flip_axis, flip_axis) - np.eye(3)
            rotation = rotation @ flip_rotation
            table_axis = rotation @ symmetry.axis_local

        estimated_xy = np.linalg.norm(estimated_axis[:2])
        table_xy = np.linalg.norm(table_axis[:2])
        yaw = (0.0 if min(estimated_xy, table_xy) < 1e-8 else
               np.arctan2(estimated_axis[1], estimated_axis[0])
               - np.arctan2(table_axis[1], table_axis[0]))
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ rotation
        snapped_axis = rotation @ symmetry.axis_local
        error = float(np.degrees(np.arccos(np.clip(
            np.dot(estimated_axis, snapped_axis), -1.0, 1.0))))
        if error < best_error:
            best_error = error
            best_rotation = rotation
            best_stem = path.stem

    if best_rotation is None or best_error > max_axis_error_deg:
        raise ValueError(
            f"{object_name}: axis does not match a v8 tabletop pose "
            f"(error {best_error:.2f} deg)")
    result = pose.copy()
    result[:3, :3] = best_rotation
    return result, best_stem, best_error
