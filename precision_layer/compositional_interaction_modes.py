"""Evaluation-only factored interaction-mode labels for compositional worlds.

The base estimator corpus intentionally hides privileged contact state.  This
module derives a separate sidecar from its already-privileged MuJoCo labels;
it never edits observations or makes mode labels available to deployment
inputs.  Modes are factored rather than collapsed into task-specific names:

* contact phase: separation, onset, sustained;
* relative motion: not_applicable, sticking, sliding; and
* counterpart response: static, no_transfer, transfer.

The factors apply to insertion, narrow passage, dense extraction and other
rigid-body manifestations without encoding a task label.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np


CONTACT_PHASES = ("separation", "onset", "sustained")
RELATIVE_MOTION_MODES = ("not_applicable", "sticking", "sliding")
COUNTERPART_RESPONSES = (
    "not_applicable", "static", "no_transfer", "transfer")


def _json(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class InteractionModeThresholds:
    relative_motion_epsilon_m: float = 1e-5
    transfer_motion_epsilon_m: float = 1e-5

    def validate(self) -> None:
        for name, value in (
            ("relative_motion_epsilon_m", self.relative_motion_epsilon_m),
            ("transfer_motion_epsilon_m", self.transfer_motion_epsilon_m),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


def _entity_contract(scene: Mapping) -> Dict[str, dict]:
    result = {
        "goal": {
            "movable": False,
            "initial_position_m": list(map(float, scene["goal_position"])),
        }
    }
    for item in scene["environment_entities"]:
        entity_id = str(item["entity_id"])
        if entity_id in result:
            raise ValueError(f"duplicate scene entity: {entity_id}")
        result[entity_id] = {
            "movable": bool(item["movable"]),
            "initial_position_m": list(map(float, item["position"])),
        }
    return result


def derive_interaction_mode_sequence(
    scene: Mapping,
    privileged_waypoints: Sequence[Mapping],
    *,
    thresholds: InteractionModeThresholds = InteractionModeThresholds(),
) -> list[dict]:
    """Derive factored modes from privileged pose/contact trajectories."""

    thresholds.validate()
    if not privileged_waypoints:
        raise ValueError("interaction-mode sequence cannot be empty")
    entities = _entity_contract(scene)
    previous_payload = None
    previous_positions = {
        entity_id: np.asarray(item["initial_position_m"], dtype=float)
        for entity_id, item in entities.items()}
    previous_contact = "none"
    result = []
    for sequence_index, waypoint in enumerate(privileged_waypoints):
        waypoint_index = int(waypoint["waypoint_index"])
        if waypoint_index != sequence_index:
            raise ValueError("waypoint indices must be contiguous and ordered")
        payload = np.asarray(waypoint["payload_position_m"], dtype=float)
        if payload.shape != (3,) or not np.isfinite(payload).all():
            raise ValueError("payload position must be a finite XYZ vector")
        contact = str(waypoint["native_contact"]["identity"])
        if contact != "none" and contact not in entities:
            raise ValueError(f"unknown contact counterpart: {contact}")
        current_positions = dict(previous_positions)
        for entity_id, position in waypoint.get(
                "environment_entity_positions_m", {}).items():
            if entity_id not in entities or not entities[entity_id]["movable"]:
                raise ValueError(
                    f"unexpected movable-entity position: {entity_id}")
            value = np.asarray(position, dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError("entity position must be a finite XYZ vector")
            current_positions[entity_id] = value

        if contact == "none":
            phase = "separation"
            relative_mode = "not_applicable"
            response = "not_applicable"
            payload_motion = 0.0 if previous_payload is None else float(
                np.linalg.norm(payload - previous_payload))
            counterpart_motion = 0.0
            relative_motion = 0.0
            counterpart_movable = False
        else:
            phase = "onset" if contact != previous_contact else "sustained"
            counterpart_movable = bool(entities[contact]["movable"])
            payload_delta = (
                np.zeros(3, dtype=float) if previous_payload is None
                else payload - previous_payload)
            counterpart_delta = (
                current_positions[contact] - previous_positions[contact])
            relative_delta = payload_delta - counterpart_delta
            payload_motion = float(np.linalg.norm(payload_delta))
            counterpart_motion = float(np.linalg.norm(counterpart_delta))
            relative_motion = float(np.linalg.norm(relative_delta))
            relative_mode = (
                "sticking"
                if relative_motion <= thresholds.relative_motion_epsilon_m
                else "sliding")
            if not counterpart_movable:
                response = "static"
            elif counterpart_motion <= thresholds.transfer_motion_epsilon_m:
                response = "no_transfer"
            else:
                response = "transfer"
        result.append({
            "waypoint_index": waypoint_index,
            "contact_identity": contact,
            "contact_phase": phase,
            "relative_motion_mode": relative_mode,
            "counterpart_response": response,
            "counterpart_movable": counterpart_movable,
            "privileged_motion_m": {
                "payload": payload_motion,
                "counterpart": counterpart_motion,
                "relative": relative_motion,
            },
        })
        previous_payload = payload
        previous_positions = current_positions
        previous_contact = contact
    return result


def validate_interaction_mode_sidecar(value: Mapping) -> list[str]:
    errors = []
    labels = value.get("waypoints")
    if not isinstance(labels, list) or not labels:
        return ["waypoints must be a non-empty list"]
    for index, row in enumerate(labels):
        if row.get("waypoint_index") != index:
            errors.append(f"waypoint {index}: non-contiguous index")
        if row.get("contact_phase") not in CONTACT_PHASES:
            errors.append(f"waypoint {index}: invalid contact phase")
        if row.get("relative_motion_mode") not in RELATIVE_MOTION_MODES:
            errors.append(f"waypoint {index}: invalid relative motion")
        if row.get("counterpart_response") not in COUNTERPART_RESPONSES:
            errors.append(f"waypoint {index}: invalid counterpart response")
        contact = row.get("contact_identity")
        if row.get("contact_phase") == "separation" and contact != "none":
            errors.append(f"waypoint {index}: separation has a counterpart")
        if row.get("relative_motion_mode") == "not_applicable" and contact != "none":
            errors.append(f"waypoint {index}: contact has no relative mode")
        response = row.get("counterpart_response")
        movable = bool(row.get("counterpart_movable"))
        if contact == "none" and response != "not_applicable":
            errors.append(f"waypoint {index}: separation has a response")
        if contact != "none" and response == "not_applicable":
            errors.append(f"waypoint {index}: contact has no response")
        if contact != "none" and not movable and response != "static":
            errors.append(f"waypoint {index}: fixed counterpart is not static")
        if movable and response not in {"no_transfer", "transfer"}:
            errors.append(f"waypoint {index}: movable counterpart response invalid")
        motion = row.get("privileged_motion_m")
        if not isinstance(motion, Mapping) or any(
                not math.isfinite(float(motion.get(key, math.nan)))
                or float(motion.get(key, -1.0)) < 0.0
                for key in ("payload", "counterpart", "relative")):
            errors.append(f"waypoint {index}: invalid privileged motion")
    return errors


def export_interaction_mode_sidecars(
    estimator_corpus_root: Path,
    output_dir: Path,
    *,
    thresholds: InteractionModeThresholds = InteractionModeThresholds(),
) -> Path:
    """Write immutable evaluation-only mode labels and a support audit."""

    thresholds.validate()
    root = Path(estimator_corpus_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    labels_dir = output / "labels"
    labels_dir.mkdir()
    manifest = _json(root / "estimator_manifest.json")
    if manifest.get("observation_model", {}).get("variable_entity_graph") is not True:
        raise ValueError("mode sidecars require a variable-entity corpus")
    counts = defaultdict(lambda: {
        "contact_phase": Counter(),
        "relative_motion_mode": Counter(),
        "counterpart_response": Counter(),
    })
    cases = []
    for item in manifest["cases"]:
        case_id = str(item["case_id"])
        source_label = root / item["privileged_labels_path"]
        source_scene = root / item["scene_path"]
        label_payload = _json(source_label)
        sequence = derive_interaction_mode_sequence(
            _json(source_scene), label_payload["waypoints"],
            thresholds=thresholds)
        sidecar = {
            "schema": "precision_factored_interaction_mode_labels_v1",
            "case_id": case_id,
            "partition": str(item["partition"]),
            "privileged_evaluation_only": True,
            "source_privileged_labels_sha256": _sha256(source_label),
            "source_scene_sha256": _sha256(source_scene),
            "thresholds_m": {
                "relative_motion": thresholds.relative_motion_epsilon_m,
                "transfer_motion": thresholds.transfer_motion_epsilon_m,
            },
            "waypoints": sequence,
        }
        errors = validate_interaction_mode_sidecar(sidecar)
        if errors:
            raise RuntimeError(
                f"invalid interaction-mode sidecar {case_id}: {errors}")
        target = labels_dir / f"{case_id}.json"
        _write_json(target, sidecar)
        partition = str(item["partition"])
        for row in sequence:
            for key in counts[partition]:
                counts[partition][key][row[key]] += 1
        cases.append({
            "case_id": case_id,
            "partition": partition,
            "interaction_mode_labels_path": str(target.relative_to(output)),
            "interaction_mode_labels_sha256": _sha256(target),
            "source_privileged_labels_path": item["privileged_labels_path"],
            "source_privileged_labels_sha256": _sha256(source_label),
        })
    serialized_counts = {
        partition: {
            factor: dict(sorted(values.items()))
            for factor, values in factors.items()}
        for partition, factors in sorted(counts.items())}
    train_support = counts.get("train", {})
    required_nontrivial = {
        "contact_phase": {"onset", "sustained"},
        "relative_motion_mode": {"sticking", "sliding"},
        "counterpart_response": {"no_transfer", "transfer"},
    }
    missing_train_support = {
        factor: sorted(value for value in required
                       if train_support.get(factor, Counter())[value] == 0)
        for factor, required in required_nontrivial.items()}
    missing_train_support = {
        key: value for key, value in missing_train_support.items() if value}
    result = output / "interaction_mode_manifest.json"
    _write_json(result, {
        "schema": "precision_factored_interaction_mode_manifest_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_estimator_manifest": str(root / "estimator_manifest.json"),
        "source_estimator_manifest_sha256": _sha256(
            root / "estimator_manifest.json"),
        "privileged_evaluation_only": True,
        "factor_vocabulary": {
            "contact_phase": CONTACT_PHASES,
            "relative_motion_mode": RELATIVE_MOTION_MODES,
            "counterpart_response": COUNTERPART_RESPONSES,
        },
        "thresholds_m": {
            "relative_motion": thresholds.relative_motion_epsilon_m,
            "transfer_motion": thresholds.transfer_motion_epsilon_m,
        },
        "support_counts": serialized_counts,
        "missing_nontrivial_train_support": missing_train_support,
        "train_support_sufficient_for_all_declared_factors": (
            not missing_train_support),
        "passes_R2": False,
        "claim_scope": (
            "privileged_mode_label_and_support_audit_only_not_an_"
            "observable_mode_estimator"),
        "cases": cases,
    })
    return result
