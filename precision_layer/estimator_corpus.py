"""Leakage-resistant corpus contract for active-constraint estimators.

Observation sequences contain only deployment-visible visual estimates, raw
frame references, base actions and proprioception.  Privileged constraint
margins remain in a physically separate label file referenced by the manifest.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from .program import validate_program


FORBIDDEN_OBSERVATION_KEYS = {
    "active",
    "contact_identity",
    "labels",
    "margins",
    "normalized_margin",
    "privileged",
    "satisfied",
    "truth",
    "violated",
}


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _finite_sequence(value: object, name: str, *, nonempty: bool = True) -> list[float]:
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f"{name} must be a{' non-empty' if nonempty else ''} list")
    result = [float(item) for item in value]
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} must contain finite values")
    return result


def _reject_privileged_keys(value: object, path: str = "observation") -> None:
    if isinstance(value, dict):
        overlap = set(value) & FORBIDDEN_OBSERVATION_KEYS
        if overlap:
            raise ValueError(
                f"{path} contains privileged keys: {sorted(overlap)}")
        for key, item in value.items():
            _reject_privileged_keys(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_privileged_keys(item, f"{path}[{index}]")


def validate_observation_sequence(sequence: Mapping, program: Mapping) -> None:
    """Validate semantic invariants beyond the companion JSON schema."""

    if sequence.get("schema") != "precision_estimator_observation_sequence_v1":
        raise ValueError("unsupported estimator observation sequence")
    validate_program(program)
    if sequence.get("program_id") != program.get("program_id"):
        raise ValueError("observation program_id does not match its program")
    _reject_privileged_keys(sequence)
    entity_ids = {entity["entity_id"] for entity in program["entities"]}
    samples = sequence.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("observation sequence requires samples")
    previous_index = -1
    previous_timestamp = -math.inf
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("observation sample must be an object")
        index = sample.get("sample_index")
        timestamp = float(sample.get("timestamp_s"))
        if not isinstance(index, int) or index <= previous_index:
            raise ValueError("sample_index must be strictly increasing")
        if not math.isfinite(timestamp) or timestamp <= previous_timestamp:
            raise ValueError("timestamp_s must be finite and strictly increasing")
        previous_index = index
        previous_timestamp = timestamp
        action = sample.get("base_action")
        if action is not None:
            if not isinstance(action, dict):
                raise ValueError("base_action must be an object or null")
            _finite_sequence(action.get("values"), "base_action.values")
        vision = sample.get("vision")
        proprioception = sample.get("proprioception")
        if vision is None and proprioception is None:
            raise ValueError("every sample requires vision or proprioception")
        if vision is not None:
            if not isinstance(vision, dict):
                raise ValueError("vision must be an object or null")
            for entity in vision.get("entity_hypotheses", []):
                entity_id = entity.get("entity_id")
                if entity_id not in entity_ids:
                    raise ValueError(
                        f"vision references unknown entity: {entity_id}")
                hypotheses = entity.get("hypotheses")
                if not isinstance(hypotheses, list) or not hypotheses:
                    raise ValueError("entity_hypotheses requires hypotheses")
                weights = 0.0
                for hypothesis in hypotheses:
                    translation = _finite_sequence(
                        hypothesis.get("translation_m"), "translation_m")
                    quaternion = _finite_sequence(
                        hypothesis.get("quaternion_wxyz"), "quaternion_wxyz")
                    covariance_raw = hypothesis.get("covariance_diagonal")
                    covariance = (None if covariance_raw is None else
                                  _finite_sequence(
                                      covariance_raw,
                                      "covariance_diagonal"))
                    if (len(translation) != 3 or len(quaternion) != 4 or
                            (covariance is not None and len(covariance) != 6)):
                        raise ValueError("pose hypothesis has invalid dimensions")
                    if (covariance is not None and
                            any(value < 0 for value in covariance)):
                        raise ValueError("pose covariance must be non-negative")
                    norm = math.sqrt(sum(value * value for value in quaternion))
                    if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
                        raise ValueError("pose quaternion must be normalized")
                    weight = float(hypothesis.get("weight"))
                    if not math.isfinite(weight) or not 0.0 < weight <= 1.0:
                        raise ValueError("hypothesis weight must be in (0, 1]")
                    weights += weight
                if not math.isclose(weights, 1.0, rel_tol=1e-5, abs_tol=1e-5):
                    raise ValueError("hypothesis weights must sum to one per entity")
        if proprioception is not None:
            if not isinstance(proprioception, dict):
                raise ValueError("proprioception must be an object or null")
            q = _finite_sequence(proprioception.get("q"), "q")
            dq = _finite_sequence(proprioception.get("dq"), "dq")
            if len(q) != len(dq):
                raise ValueError("q and dq dimensions differ")
            tracking_error = proprioception.get("tracking_error")
            if tracking_error is not None:
                _finite_sequence(tracking_error, "tracking_error")
            torque = proprioception.get("joint_torque")
            if torque is not None and len(_finite_sequence(torque, "joint_torque")) != len(q):
                raise ValueError("joint_torque and q dimensions differ")
            wrench = proprioception.get("wrench")
            if wrench is not None and len(_finite_sequence(wrench, "wrench")) != 6:
                raise ValueError("wrench must have six force/torque values")


def audit_estimator_corpus(root: Path) -> list[str]:
    """Return deterministic corpus errors without consuming privileged labels."""

    root = Path(root).expanduser().resolve()
    errors: list[str] = []
    try:
        manifest = _json(root / "estimator_manifest.json")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return [f"manifest: {error}"]
    if manifest.get("schema") != "precision_estimator_corpus_manifest_v1":
        return ["manifest: unsupported estimator corpus schema"]
    seen: set[str] = set()
    for item in manifest.get("cases", []):
        case_id = item.get("case_id", "<missing>")
        if case_id in seen:
            errors.append(f"{case_id}: duplicate case_id")
            continue
        seen.add(case_id)
        try:
            program_path = (root / item["program_path"]).resolve()
            scene_path = (root / item["scene_path"]).resolve()
            observation_path = (root / item["observation_path"]).resolve()
            label_path = (root / item["privileged_labels_path"]).resolve()
            if observation_path == label_path:
                raise ValueError("observation and privileged label paths are identical")
            program = _json(program_path)
            observation = _json(observation_path)
            if observation.get("case_id") != case_id:
                raise ValueError("observation case_id mismatch")
            if observation.get("partition") != item.get("partition"):
                raise ValueError("observation partition mismatch")
            validate_observation_sequence(observation, program)
            if not scene_path.is_file():
                raise ValueError("known-geometry scene file is missing")
            if not label_path.is_file():
                raise ValueError("privileged label file is missing")
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"{case_id}: {error}")
    if not seen:
        errors.append("manifest contains no cases")
    return errors
