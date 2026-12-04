"""ZeroDex entrypoint for the task xArm6 + Robotiq side.

The Franka/Inspire side is intentionally untouched. Camera/perception stages
remain shared; only the robot core selected by PRECISION_ROBOT_ARM changes.
"""
from __future__ import annotations

import os
import json
from pathlib import Path

import numpy as np

from .end_effector import end_effector_spec, normalize_robot_arm
from .franka_integration import factory as shared_factory
from .live_runtime import LiveRuntimeIntegration, RunLiveOptions


def _verify_selected_handeye() -> dict:
    raw = os.environ.get("PRECISION_C2R_NPY")
    if not raw:
        raise ValueError("xArm profile must select PRECISION_C2R_NPY")
    path = Path(raw).expanduser().resolve()
    matrix = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)):
        raise ValueError(f"invalid xArm hand-eye transform: {path}")
    meta_path = path.parent / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"xArm hand-eye metadata is missing: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (meta.get("arm") != "xarm" or meta.get("status") != "solved" or
            meta.get("selected_for_runtime") is not True):
        raise ValueError("selected hand-eye run is not the solved xArm runtime calibration")
    calib_dir = Path(os.environ.get("PRECISION_CALIB_DIR", "")).expanduser().resolve()
    intrinsics = json.loads((calib_dir / "intrinsics.json").read_text(encoding="utf-8"))
    extrinsics = json.loads((calib_dir / "extrinsics.json").read_text(encoding="utf-8"))
    cameras = tuple(filter(None, os.environ.get(
        "PRECISION_CAPTURE4_CAMERA_IDS", "").split(",")))
    if not cameras or not set(cameras) <= (set(intrinsics) & set(extrinsics)):
        raise ValueError("active xArm cameras are not covered by the selected calibration")
    return {
        "path": str(path), "matrix": matrix.tolist(),
        "metadata_path": str(meta_path), "camera_ids": list(cameras),
        "repeatability_translation_delta_mm": meta.get(
            "repeatability_translation_delta_mm"),
        "repeatability_rotation_delta_deg": meta.get(
            "repeatability_rotation_delta_deg"),
    }


def factory(options: RunLiveOptions) -> LiveRuntimeIntegration:
    if normalize_robot_arm() != "xarm":
        raise ValueError("ZeroDex xArm integration requires PRECISION_ROBOT_ARM=xarm")
    spec = end_effector_spec()
    if (spec.name, spec.arm_dof) != ("robotiq_2f85", 6):
        raise ValueError("ZeroDex task arm must be xArm6 + Robotiq 2F-85")
    _verify_selected_handeye()
    return shared_factory(options)
