"""Export real tracker/controller logs into deployment-visible observations.

The exporter is intentionally offline.  It does not authorize motion, score a
tracker, or add a runtime failure condition.  Its only job is to preserve what
the physical system actually recorded in the task-agnostic estimator contract.

MV-GoTrack publishes a fused CAD-frame pose but currently publishes no pose
covariance.  The exported hypothesis therefore carries ``null`` covariance.
This is preferable to manufacturing confidence and makes uncertainty
calibration an explicit research requirement.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .estimator_corpus import validate_observation_sequence
from .program import validate_program


TRACKED_POSE_SCHEMA = "forgehand.tracked_pose.v1"


@dataclass(frozen=True)
class PhysicalObservationExport:
    observation: dict
    manifest: dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(
                    f"expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def _finite_vector(value: object, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain {size} finite values")
    return array


def _pose_matrix(value: object) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)) or
            not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8,
                            rtol=0.0)):
        raise ValueError("tracker T must be one finite homogeneous transform")
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4,
                        rtol=0.0) or
            not math.isclose(float(np.linalg.det(rotation)), 1.0,
                             abs_tol=1e-4)):
        raise ValueError("tracker T rotation is not in SO(3)")
    return matrix


def _quaternion_wxyz(rotation: np.ndarray) -> list[float]:
    """Convert a proper rotation matrix without depending on SciPy."""

    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.array([
            0.25 * scale,
            (rotation[2, 1] - rotation[1, 2]) / scale,
            (rotation[0, 2] - rotation[2, 0]) / scale,
            (rotation[1, 0] - rotation[0, 1]) / scale,
        ])
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = math.sqrt(
                1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            quaternion = np.array([
                (rotation[2, 1] - rotation[1, 2]) / scale,
                0.25 * scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
            ])
        elif index == 1:
            scale = math.sqrt(
                1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            quaternion = np.array([
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                0.25 * scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
            ])
        else:
            scale = math.sqrt(
                1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            quaternion = np.array([
                (rotation[1, 0] - rotation[0, 1]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
                0.25 * scale,
            ])
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion *= -1.0
    return quaternion.tolist()


def _tracker_rows(path: Path, object_name: str | None) -> tuple[list[dict], dict]:
    accepted = []
    counts = {
        "total": 0,
        "wrong_schema": 0,
        "wrong_object": 0,
        "invalid_native_pose": 0,
        "accepted_valid_pose": 0,
    }
    previous_received = -1
    for row in _jsonl(path):
        counts["total"] += 1
        if row.get("schema") != TRACKED_POSE_SCHEMA:
            counts["wrong_schema"] += 1
            continue
        if object_name is not None and row.get("object") != object_name:
            counts["wrong_object"] += 1
            continue
        received = row.get("received_unix_ns")
        if (type(received) is not int or received <= previous_received or
                not isinstance(row.get("frame_ids"), dict)):
            raise ValueError(
                "tracker rows require strictly increasing received_unix_ns "
                "and frame_ids")
        previous_received = received
        if row.get("valid") is not True:
            counts["invalid_native_pose"] += 1
            continue
        pose = _pose_matrix(row.get("T"))
        accepted.append({**row, "_pose": pose})
        counts["accepted_valid_pose"] += 1
    if not accepted:
        raise ValueError("tracker journal contains no native-valid pose")
    return accepted, counts


def _controller_samples(paths: Iterable[Path]) -> tuple[list[dict], list[dict]]:
    samples = []
    sources = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        value = _json(path)
        rows = value.get("samples")
        if not isinstance(rows, list):
            raise ValueError(f"controller trace has no samples: {path}")
        accepted = 0
        wrench_samples = 0
        action_samples = 0
        for row in rows:
            if not isinstance(row, dict):
                continue
            timestamp = row.get("receipt_time_s")
            if timestamp is None:
                continue
            timestamp = float(timestamp)
            q = _finite_vector(row.get("arm_q"), 7, "controller arm_q")
            dq = _finite_vector(row.get("arm_qvel"), 7, "controller arm_qvel")
            wrench_raw = row.get("wrench")
            wrench = (None if wrench_raw is None else
                      _finite_vector(wrench_raw, 6, "controller wrench"))
            action_raw = row.get("base_action")
            action = None
            if action_raw is not None:
                if not isinstance(action_raw, Mapping):
                    raise ValueError("controller base_action must be an object")
                kind = action_raw.get("kind")
                if kind not in {
                        "cartesian_delta", "joint_delta", "cartesian_twist",
                        "joint_velocity", "other"}:
                    raise ValueError("controller base_action kind is invalid")
                values = np.asarray(action_raw.get("values"), dtype=float)
                if values.ndim != 1 or values.size == 0 or not np.isfinite(
                        values).all():
                    raise ValueError(
                        "controller base_action values must be finite and non-empty")
                action = {"kind": str(kind), "values": values.tolist()}
            if not math.isfinite(timestamp) or timestamp <= 0.0:
                raise ValueError("controller receipt_time_s must be positive")
            samples.append({
                "timestamp_s": timestamp,
                "q": q,
                "dq": dq,
                "wrench": wrench,
                "base_action": action,
                "source": str(path),
            })
            accepted += 1
            wrench_samples += int(wrench is not None)
            action_samples += int(action is not None)
        sources.append({
            "path": str(path),
            "sha256": _sha256(path),
            "schema": value.get("schema"),
            "accepted_samples": accepted,
            "wrench_samples": wrench_samples,
            "action_samples": action_samples,
        })
    samples.sort(key=lambda item: item["timestamp_s"])
    deduplicated = []
    for sample in samples:
        if (deduplicated and
                sample["timestamp_s"] == deduplicated[-1]["timestamp_s"]):
            deduplicated[-1] = sample
        else:
            deduplicated.append(sample)
    return deduplicated, sources


def _nearest_controller(samples: Sequence[dict], timestamp_s: float) -> tuple[dict, float] | None:
    if not samples:
        return None
    # Controller traces are short enough that deterministic linear search is
    # preferable to introducing another timestamp index representation.
    sample = min(samples, key=lambda item: abs(item["timestamp_s"] - timestamp_s))
    return sample, float(sample["timestamp_s"] - timestamp_s)


def build_physical_observation(
    *,
    tracker_journal: Path,
    program: Mapping,
    case_id: str,
    partition: str,
    entity_id: str,
    object_name: str | None = None,
    controller_traces: Sequence[Path] = (),
) -> PhysicalObservationExport:
    """Build one observation sequence and a provenance/audit manifest."""

    validate_program(program)
    if partition not in {"train", "validation", "test"}:
        raise ValueError("partition must be train, validation or test")
    entities = {item["entity_id"] for item in program["entities"]}
    if entity_id not in entities:
        raise ValueError(f"unknown program entity: {entity_id}")
    tracker_path = Path(tracker_journal).expanduser().resolve()
    tracker, tracker_counts = _tracker_rows(tracker_path, object_name)
    controller, controller_sources = _controller_samples(controller_traces)
    start_ns = tracker[0]["received_unix_ns"]
    samples = []
    alignment_skews = []
    calibration_sessions = set()
    for index, row in enumerate(tracker):
        pose = row["_pose"]
        received_s = row["received_unix_ns"] / 1e9
        nearest = _nearest_controller(controller, received_s)
        proprioception = None
        base_action = None
        if nearest is not None:
            state, skew = nearest
            alignment_skews.append(skew)
            q = state["q"]
            proprioception = {
                "q": q.tolist(),
                "dq": state["dq"].tolist(),
                "tracking_error": None,
                "joint_torque": None,
                "wrench": (None if state["wrench"] is None else
                            state["wrench"].tolist()),
            }
            # An observed joint displacement is a response, not a command.
            # Preserve an action only when the source explicitly logged it.
            base_action = state["base_action"]
        frame_ids = row["frame_ids"]
        source_ids = [
            f"{camera}:frame:{int(frame_id)}"
            for camera, frame_id in sorted(frame_ids.items())
        ]
        samples.append({
            "sample_index": index,
            "timestamp_s": (row["received_unix_ns"] - start_ns) / 1e9,
            "base_action": base_action,
            "vision": {
                "frames": [],
                "entity_hypotheses": [{
                    "entity_id": entity_id,
                    "hypotheses": [{
                        "translation_m": pose[:3, 3].tolist(),
                        "quaternion_wxyz": _quaternion_wxyz(pose[:3, :3]),
                        "covariance_diagonal": None,
                        "source_ids": source_ids,
                        "weight": 1.0,
                    }],
                }],
                # Frame IDs prove association in one tracker packet, not a
                # calibrated exposure-time synchronization bound.
                "synchronized": False,
            },
            "proprioception": proprioception,
        })
        if row.get("calib_session") is not None:
            calibration_sessions.add(str(row["calib_session"]))
    observation = {
        "schema": "precision_estimator_observation_sequence_v1",
        "case_id": case_id,
        "partition": partition,
        "program_id": program["program_id"],
        "geometry_known_at_test": bool(
            program["generalization_contract"]["known_geometry_at_test"]),
        "samples": samples,
    }
    validate_observation_sequence(observation, program)
    missing = ["pose_covariance"]
    if not controller:
        missing.extend(["base_action", "proprioception", "wrench"])
    else:
        if not all(sample["base_action"] is not None for sample in controller):
            missing.append("base_action")
        if not all(sample["wrench"] is not None for sample in controller):
            missing.append("wrench")
    manifest = {
        "schema": "precision_physical_observation_export_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "case_id": case_id,
        "program_id": program["program_id"],
        "partition": partition,
        "entity_id": entity_id,
        "object_name_filter": object_name,
        "tracker_source": {
            "path": str(tracker_path),
            "sha256": _sha256(tracker_path),
            "clock": "main_pc_received_unix_ns",
            "counts": tracker_counts,
            "calibration_sessions": sorted(calibration_sessions),
        },
        "controller_sources": controller_sources,
        "time_alignment": {
            "method": "nearest_main_pc_receipt_time" if controller else "unavailable",
            "paired_samples": len(alignment_skews),
            "absolute_skew_s": ({
                "minimum": min(map(abs, alignment_skews)),
                "median": float(np.median(np.abs(alignment_skews))),
                "maximum": max(map(abs, alignment_skews)),
            } if alignment_skews else None),
            "acceptance_threshold_s": None,
        },
        "missing_modalities": missing,
        "symmetry_handling": (
            "preserve_native_CAD_frame_pose; downstream geometry and "
            "constraint evaluators own equivalence classes"),
        "claim_scope": (
            "offline_observation_export_only_not_tracker_accuracy_"
            "or_continuity_or_robot_success_evidence"),
    }
    return PhysicalObservationExport(observation=observation, manifest=manifest)


def export_physical_observation(
    *,
    tracker_journal: Path,
    program_path: Path,
    output_directory: Path,
    case_id: str,
    partition: str,
    entity_id: str,
    object_name: str | None = None,
    controller_traces: Sequence[Path] = (),
) -> tuple[Path, Path]:
    """Write an immutable observation/manifest pair with source hashes."""

    program_path = Path(program_path).expanduser().resolve()
    program = _json(program_path)
    result = build_physical_observation(
        tracker_journal=tracker_journal,
        program=program,
        case_id=case_id,
        partition=partition,
        entity_id=entity_id,
        object_name=object_name,
        controller_traces=controller_traces,
    )
    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    observation_path = output / "observation.json"
    manifest_path = output / "physical_export_manifest.json"
    if observation_path.exists() or manifest_path.exists():
        raise FileExistsError("physical export output already exists")
    observation_bytes = (
        json.dumps(result.observation, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    observation_path.write_bytes(observation_bytes)
    manifest = {
        **result.manifest,
        "program_source": {
            "path": str(program_path),
            "sha256": _sha256(program_path),
        },
        "observation": {
            "path": str(observation_path),
            "sha256": hashlib.sha256(observation_bytes).hexdigest(),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return observation_path, manifest_path
