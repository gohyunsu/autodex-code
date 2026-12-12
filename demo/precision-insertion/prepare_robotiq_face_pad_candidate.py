#!/usr/bin/env python3
"""Export the fixed upright Robotiq top-down asset as table/0/008.

Candidate 008 is retained only as a shared-data compatibility identifier.
Runtime geometry comes from the repository-owned top-down grasp asset, and
008 wraps to its symmetry-equivalent yaw 000. It is never a side approach.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from precision_insertion.analytic_gripper import (
    analytic_franka_gripper_grasp_for_candidate,
    load_fixed_top_down_grasp_asset,
)
from precision_insertion.config import select_mode
from precision_insertion.end_effector import end_effector_spec
from precision_insertion.geometry import validate_se3

COMPATIBILITY_VARIANT = 8



def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) +
            "\n").encode("utf-8")




def _write_exact(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"different asset already exists: {path}")
        return
    path.write_bytes(payload)


def _save_npy_exact(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(value)
    if path.exists():
        saved = np.load(path, allow_pickle=False)
        if saved.dtype != array.dtype or not np.array_equal(saved, array):
            raise FileExistsError(f"different asset already exists: {path}")
        return
    with path.open("xb") as stream:
        np.save(stream, array, allow_pickle=False)


def build(shared_root: Path) -> dict:
    spec = end_effector_spec()
    if spec.name != "robotiq_2f85":
        raise ValueError("face-pad candidate is defined for robotiq_2f85")
    root = shared_root.expanduser().resolve()
    mode = select_mode("cylinder", 1)
    tabletop = (root / "object_processing" / mode.key_object /
                "processed_data" / "info" / "tabletop" / "000.npy")
    key_pose = validate_se3(np.load(tabletop, allow_pickle=False),
                            name="upright tabletop pose")
    asset_path, asset = load_fixed_top_down_grasp_asset(
        "upright_tabletop_pickup")
    identifier = ("table", "0", f"{COMPATIBILITY_VARIANT:03d}")
    grasp = analytic_franka_gripper_grasp_for_candidate(
        key_pose, table_normal_robot=np.asarray([0.0, 0.0, 1.0]),
        identifier=identifier, end_effector=spec.name)
    candidate = (root / "AutoDex" / "candidates" / spec.asset_namespace /
                 "v8" / mode.key_object / "table" / "0" /
                 f"{COMPATIBILITY_VARIANT:03d}")
    _save_npy_exact(candidate / "wrist_se3.npy",
                    grasp.T_key_hand.astype(np.float64))
    _save_npy_exact(candidate / "pregrasp_pose.npy",
                    grasp.pregrasp_q.astype(np.float64))
    _save_npy_exact(candidate / "grasp_pose.npy",
                    grasp.grasp_q.astype(np.float64))
    contract = {
        "schema": "precision_insertion_fixed_top_down_grasp_export_v3",
        "key_object": mode.key_object,
        "gripper": spec.name,
        "end_effector": spec.name,
        "tabletop_pose_stem": "000",
        "tabletop_class": grasp.tabletop_class,
        "variant_index": COMPATIBILITY_VARIANT,
        "symmetry_equivalent_variant": 0,
        "variant_count": asset["yaw_variant_count"],
        "construction": "repository_fixed_top_down_grasp_asset",
        "grasp_profile": "upright_top_down_opposed_fingertip_pad_faces",
        "fixed_grasp_asset_id": asset["asset_id"],
        "fixed_grasp_asset_path": str(asset_path),
        "contact_above_key_center_m": asset["contact_above_key_center_m"],
        "palm_to_contact_center_m": asset["palm_to_contact_center_m"],
        "contact_contract": "closing_axis_perpendicular_to_key_axis",
        "runtime_contract": (
            "candidate ID instantiates the fixed top-down asset from the "
            "fresh measured T_robot_key and support axis"),
        "symmetry": {
            "axial_roll": "continuous_equivalence",
            "end_exchange": "equivalent",
            "tabletop_classes": ["end_down", "side_down"],
        },
        "physical_validation": False,
        "robot_ready": False,
    }
    _write_exact(candidate / "analytic_grasp.json", _json_bytes(contract))
    return {
        "schema": "precision_insertion_fixed_top_down_candidate_export_v1",
        "candidate_id": "/".join(identifier),
        "candidate_dir": str(candidate),
        "contract": contract,
        "T_key_hand": grasp.T_key_hand.tolist(),
        "pregrasp_q": grasp.pregrasp_q.tolist(),
        "grasp_q": grasp.grasp_q.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-root", type=Path, default=Path(os.environ.get(
        "PRECISION_SHARED_ROOT",
        "/home/hyunsu/precision_insertion_project/runtime/active_shared_data")))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = build(args.shared_root)
    payload = _json_bytes(result)
    if args.output is not None:
        _write_exact(args.output.expanduser().resolve(), payload)
    print(payload.decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
