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


def program_translation_precision_scale_m(program: Mapping) -> float:
    """Return the finest declared metric tolerance in a program.

    Counterpart response is meaningful only relative to the precision that
    the current program asks the executor to preserve.  The previous fixed
    10 um threshold was neither deployment-visible nor commensurate with the
    0.5--5 mm programs and therefore converted numerical motion into almost
    universal ``transfer`` labels.  This scale is part of the frozen program,
    not a task or case identifier.
    """

    values = []
    for stage in program.get("stages", ()):  # validation below is explicit
        for predicate in stage.get("predicates", ()):
            tolerance = predicate.get("tolerance", {})
            if tolerance.get("unit") == "m":
                value = float(tolerance.get("value", math.nan))
                if math.isfinite(value) and value > 0.0:
                    values.append(value)
    if not values:
        raise ValueError(
            "interaction response requires a positive metre-valued program "
            "tolerance")
    return min(values)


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
    program: Mapping,
    privileged_waypoints: Sequence[Mapping],
) -> list[dict]:
    """Derive factored modes from privileged pose/contact trajectories."""

    if not privileged_waypoints:
        raise ValueError("interaction-mode sequence cannot be empty")
    entities = _entity_contract(scene)
    response_threshold_m = program_translation_precision_scale_m(program)
    previous_payload = None
    previous_positions = {
        entity_id: np.asarray(item["initial_position_m"], dtype=float)
        for entity_id, item in entities.items()}
    previous_contact = "none"
    relative_episode_contact = "none"
    relative_episode_origin = None
    relative_sliding_latched = False
    response_episode_contact = "none"
    response_episode_origin = None
    response_transfer_latched = False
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
            counterpart_accumulated_motion = 0.0
            relative_motion = 0.0
            relative_accumulated_motion = 0.0
            counterpart_movable = False
            relative_episode_contact = "none"
            relative_episode_origin = None
            relative_sliding_latched = False
            response_episode_contact = "none"
            response_episode_origin = None
            response_transfer_latched = False
            response_threshold = None
            response_normalized_displacement = 0.0
            relative_threshold = None
            relative_normalized_displacement = 0.0
        else:
            phase = "onset" if contact != previous_contact else "sustained"
            if contact != previous_contact:
                response_episode_contact = "none"
                response_episode_origin = None
                response_transfer_latched = False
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
            relative_position = payload - current_positions[contact]
            if contact != relative_episode_contact:
                relative_episode_contact = contact
                relative_episode_origin = relative_position.copy()
                relative_sliding_latched = False
            relative_accumulated_motion = float(np.linalg.norm(
                relative_position - relative_episode_origin))
            relative_threshold = response_threshold_m
            relative_normalized_displacement = (
                relative_accumulated_motion / relative_threshold)
            relative_sliding_latched = (
                relative_sliding_latched
                or relative_normalized_displacement > 1.0)
            relative_mode = (
                "sliding" if relative_sliding_latched else "sticking")
            if not counterpart_movable:
                response = "static"
                response_threshold = None
                response_normalized_displacement = 0.0
            else:
                if contact != response_episode_contact:
                    response_episode_contact = contact
                    response_episode_origin = previous_positions[contact].copy()
                    response_transfer_latched = False
                counterpart_accumulated_motion = float(np.linalg.norm(
                    current_positions[contact] - response_episode_origin))
                response_threshold = response_threshold_m
                response_normalized_displacement = (
                    counterpart_accumulated_motion / response_threshold_m)
                response_transfer_latched = (
                    response_transfer_latched
                    or response_normalized_displacement > 1.0)
                response = (
                    "transfer" if response_transfer_latched
                    else "no_transfer")
            if not counterpart_movable:
                counterpart_accumulated_motion = 0.0
        result.append({
            "waypoint_index": waypoint_index,
            "contact_identity": contact,
            "contact_phase": phase,
            "relative_motion_mode": relative_mode,
            "relative_motion_threshold_m": relative_threshold,
            "relative_motion_normalized_displacement": (
                relative_normalized_displacement),
            "counterpart_response": response,
            "counterpart_movable": counterpart_movable,
            "counterpart_response_threshold_m": response_threshold,
            "counterpart_response_normalized_displacement": (
                response_normalized_displacement),
            "privileged_motion_m": {
                "payload": payload_motion,
                "counterpart": counterpart_motion,
                "counterpart_accumulated": counterpart_accumulated_motion,
                "relative": relative_motion,
                "relative_accumulated": relative_accumulated_motion,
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
                for key in (
                    "payload", "counterpart", "relative",
                    "relative_accumulated")):
            errors.append(f"waypoint {index}: invalid privileged motion")
        relative_threshold = row.get("relative_motion_threshold_m")
        relative_normalized = float(row.get(
            "relative_motion_normalized_displacement", math.nan))
        if contact == "none":
            if relative_threshold is not None or relative_normalized != 0.0:
                errors.append(
                    f"waypoint {index}: separation has relative threshold")
        else:
            if (relative_threshold is None
                    or not math.isfinite(float(relative_threshold))
                    or float(relative_threshold) <= 0.0):
                errors.append(
                    f"waypoint {index}: relative threshold invalid")
            if not math.isfinite(relative_normalized) or relative_normalized < 0.0:
                errors.append(
                    f"waypoint {index}: normalized relative motion invalid")
        threshold = row.get("counterpart_response_threshold_m")
        normalized = float(row.get(
            "counterpart_response_normalized_displacement", math.nan))
        if movable:
            if (threshold is None or not math.isfinite(float(threshold))
                    or float(threshold) <= 0.0):
                errors.append(
                    f"waypoint {index}: movable response threshold invalid")
            if not math.isfinite(normalized) or normalized < 0.0:
                errors.append(
                    f"waypoint {index}: normalized response invalid")
        elif threshold is not None or normalized != 0.0:
            errors.append(
                f"waypoint {index}: non-movable response has a threshold")
    return errors


def _response_episode_support(sequence: Sequence[Mapping]) -> Counter:
    """Count final outcomes of contiguous movable-contact intervals."""

    support = Counter()
    current_contact = None
    current_response = None

    def close() -> None:
        if current_response in {"no_transfer", "transfer"}:
            support[current_response] += 1

    for row in sequence:
        contact = str(row["contact_identity"])
        movable = bool(row["counterpart_movable"])
        if not movable or contact == "none":
            close()
            current_contact = None
            current_response = None
            continue
        if contact != current_contact:
            close()
            current_contact = contact
            current_response = "no_transfer"
        if row["counterpart_response"] == "transfer":
            current_response = "transfer"
    close()
    return support


def _relative_episode_support(sequence: Sequence[Mapping]) -> Counter:
    """Count final states of contiguous contact intervals."""

    support = Counter()
    current_contact = None
    current_mode = None

    def close() -> None:
        if current_mode in {"sticking", "sliding"}:
            support[current_mode] += 1

    for row in sequence:
        contact = str(row["contact_identity"])
        if contact == "none":
            close()
            current_contact = None
            current_mode = None
            continue
        if contact != current_contact:
            close()
            current_contact = contact
            current_mode = "sticking"
        if row["relative_motion_mode"] == "sliding":
            current_mode = "sliding"
    close()
    return support


def export_interaction_mode_sidecars(
    estimator_corpus_root: Path,
    output_dir: Path,
) -> Path:
    """Write immutable evaluation-only mode labels and a support audit."""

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
    relative_episode_counts = defaultdict(Counter)
    response_episode_counts = defaultdict(Counter)
    cases = []
    for item in manifest["cases"]:
        case_id = str(item["case_id"])
        source_label = root / item["privileged_labels_path"]
        source_scene = root / item["scene_path"]
        source_program = root / item["program_path"]
        label_payload = _json(source_label)
        sequence = derive_interaction_mode_sequence(
            _json(source_scene), _json(source_program),
            label_payload["waypoints"])
        response_scale_m = program_translation_precision_scale_m(
            _json(source_program))
        sidecar = {
            "schema": "precision_factored_interaction_mode_labels_v3",
            "case_id": case_id,
            "partition": str(item["partition"]),
            "privileged_evaluation_only": True,
            "source_privileged_labels_sha256": _sha256(source_label),
            "source_scene_sha256": _sha256(source_scene),
            "source_program_sha256": _sha256(source_program),
            "thresholds_m": {
                "relative_motion_program_scale": response_scale_m,
                "counterpart_response_program_scale": response_scale_m,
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
        response_episode_counts[partition].update(
            _response_episode_support(sequence))
        relative_episode_counts[partition].update(
            _relative_episode_support(sequence))
        cases.append({
            "case_id": case_id,
            "partition": partition,
            "interaction_mode_labels_path": str(target.relative_to(output)),
            "interaction_mode_labels_sha256": _sha256(target),
            "source_privileged_labels_path": item["privileged_labels_path"],
            "source_privileged_labels_sha256": _sha256(source_label),
            "source_program_path": item["program_path"],
            "source_program_sha256": _sha256(source_program),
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
    response_episode_minimums = {
        "train": 10, "validation": 5, "test": 5}
    relative_episode_support = {
        partition: dict(sorted(relative_episode_counts[partition].items()))
        for partition in ("train", "validation", "test")}
    insufficient_relative_episode_support = {
        partition: {
            label: {
                "observed": int(relative_episode_counts[partition][label]),
                "required": minimum,
            }
            for label in ("sticking", "sliding")
            if relative_episode_counts[partition][label] < minimum}
        for partition, minimum in response_episode_minimums.items()}
    insufficient_relative_episode_support = {
        partition: values
        for partition, values in insufficient_relative_episode_support.items()
        if values}
    relative_episode_support_by_partition = {
        partition: partition not in insufficient_relative_episode_support
        for partition in response_episode_minimums}
    response_episode_support = {
        partition: dict(sorted(response_episode_counts[partition].items()))
        for partition in ("train", "validation", "test")}
    insufficient_response_episode_support = {
        partition: {
            label: {
                "observed": int(response_episode_counts[partition][label]),
                "required": minimum,
            }
            for label in ("no_transfer", "transfer")
            if response_episode_counts[partition][label] < minimum}
        for partition, minimum in response_episode_minimums.items()}
    insufficient_response_episode_support = {
        partition: values
        for partition, values in insufficient_response_episode_support.items()
        if values}
    response_episode_support_by_partition = {
        partition: partition not in insufficient_response_episode_support
        for partition in response_episode_minimums}
    result = output / "interaction_mode_manifest.json"
    _write_json(result, {
        "schema": "precision_factored_interaction_mode_manifest_v3",
        "relative_motion_semantics": (
            "contact_interval_latched_accumulated_relative_displacement_"
            "exceeds_minimum_declared_metric_program_tolerance"),
        "counterpart_response_semantics": (
            "contact_interval_latched_accumulated_displacement_exceeds_"
            "minimum_declared_metric_program_tolerance"),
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
            "relative_motion": (
                "per_case_minimum_declared_metric_program_tolerance"),
            "counterpart_response": (
                "per_case_minimum_declared_metric_program_tolerance"),
        },
        "support_counts": serialized_counts,
        "relative_episode_support_counts": relative_episode_support,
        "relative_episode_support_minimums": response_episode_minimums,
        "insufficient_relative_episode_support": (
            insufficient_relative_episode_support),
        "relative_episode_support_sufficient_by_partition": (
            relative_episode_support_by_partition),
        "relative_episode_support_sufficient": (
            not insufficient_relative_episode_support),
        "response_episode_support_counts": response_episode_support,
        "response_episode_support_minimums": response_episode_minimums,
        "insufficient_response_episode_support": (
            insufficient_response_episode_support),
        "response_episode_support_sufficient_by_partition": (
            response_episode_support_by_partition),
        "response_episode_support_sufficient": (
            not insufficient_response_episode_support),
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
