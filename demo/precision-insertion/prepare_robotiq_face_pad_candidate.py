#!/usr/bin/env python3
"""Add the upright Robotiq fingertip-face candidate as table/0/008.

This is deliberately additive. Historical candidates 000--007 and their
physical evidence remain byte-identical. Candidate 008 reuses candidate
001's 45-degree radial approach and shifts the cylinder centre 20 mm away
from the palm so force closing acts on the opposed flat fingertip pads.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from precision_insertion.analytic_gripper import (
    ROBOTIQ_PALM_TO_KEY_CENTER_M,
    ROBOTIQ_UPRIGHT_FACE_PAD_APPROACH_VARIANT,
    ROBOTIQ_UPRIGHT_FACE_PAD_PALM_TO_KEY_CENTER_M,
    ROBOTIQ_UPRIGHT_FACE_PAD_VARIANT,
    analytic_franka_gripper_grasp_for_candidate,
)
from precision_insertion.config import select_mode
from precision_insertion.end_effector import end_effector_spec
from precision_insertion.geometry import validate_se3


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
    identifier = ("table", "0", f"{ROBOTIQ_UPRIGHT_FACE_PAD_VARIANT:03d}")
    grasp = analytic_franka_gripper_grasp_for_candidate(
        key_pose, table_normal_robot=np.asarray([0.0, 0.0, 1.0]),
        identifier=identifier, end_effector=spec.name)
    candidate = (root / "AutoDex" / "candidates" / spec.asset_namespace /
                 "v8" / mode.key_object / "table" / "0" /
                 f"{ROBOTIQ_UPRIGHT_FACE_PAD_VARIANT:03d}")
    _save_npy_exact(candidate / "wrist_se3.npy",
                    grasp.T_key_hand.astype(np.float64))
    _save_npy_exact(candidate / "pregrasp_pose.npy",
                    grasp.pregrasp_q.astype(np.float64))
    _save_npy_exact(candidate / "grasp_pose.npy",
                    grasp.grasp_q.astype(np.float64))
    contract = {
        "schema": "precision_insertion_parallel_gripper_analytic_grasp_v2",
        "key_object": mode.key_object,
        "gripper": spec.name,
        "end_effector": spec.name,
        "tabletop_pose_stem": "000",
        "tabletop_class": grasp.tabletop_class,
        "variant_index": ROBOTIQ_UPRIGHT_FACE_PAD_VARIANT,
        "variant_count": 9,
        "construction": "measured_6d_pose_deterministic_parallel_jaw",
        "grasp_profile": "upright_opposed_fingertip_pad_faces",
        "approach_variant_equivalent": (
            ROBOTIQ_UPRIGHT_FACE_PAD_APPROACH_VARIANT),
        "palm_to_key_center_m": (
            ROBOTIQ_UPRIGHT_FACE_PAD_PALM_TO_KEY_CENTER_M),
        "legacy_palm_to_key_center_m": ROBOTIQ_PALM_TO_KEY_CENTER_M,
        "distal_shift_m": (ROBOTIQ_UPRIGHT_FACE_PAD_PALM_TO_KEY_CENTER_M -
                           ROBOTIQ_PALM_TO_KEY_CENTER_M),
        "contact_contract": "opposed_flat_fingertip_pad_faces_only",
        "runtime_contract": (
            "candidate ID reconstructs the distal face-pad grasp from the "
            "fresh measured T_robot_key"),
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
        "schema": "precision_insertion_robotiq_face_pad_candidate_v1",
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
