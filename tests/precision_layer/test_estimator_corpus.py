import copy
from datetime import datetime, timezone
import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from precision_layer.estimator_corpus import (
    audit_estimator_corpus,
    validate_observation_sequence,
)
from precision_layer.generator import GeneratorConfig, generate_cases


REPOSITORY = Path(__file__).resolve().parents[2]
SEQUENCE_SCHEMA = json.loads((
    REPOSITORY
    / "demo/precision-insertion/config/precision_estimator_observation_sequence.schema.json"
).read_text(encoding="utf-8"))
MANIFEST_SCHEMA = json.loads((
    REPOSITORY
    / "demo/precision-insertion/config/precision_estimator_corpus_manifest.schema.json"
).read_text(encoding="utf-8"))


def _program() -> dict:
    return generate_cases(GeneratorConfig(
        seed=5, train_count=3, validation_count=1, test_count=1))[0]["program"]


def _sequence(program: dict) -> dict:
    return {
        "schema": "precision_estimator_observation_sequence_v1",
        "case_id": "train_0000",
        "partition": "train",
        "program_id": program["program_id"],
        "geometry_known_at_test": True,
        "samples": [{
            "sample_index": 0,
            "timestamp_s": 0.01,
            "base_action": {"kind": "cartesian_delta", "values": [0.001, 0.0, 0.0]},
            "vision": {
                "frames": [],
                "entity_hypotheses": [{
                    "entity_id": "payload",
                    "hypotheses": [{
                        "translation_m": [0.1, 0.0, 0.2],
                        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                        "covariance_diagonal": [1e-6] * 6,
                        "source_ids": ["camera_0", "camera_1"],
                        "weight": 1.0,
                    }],
                }],
                "synchronized": True,
            },
            "proprioception": {
                "q": [0.0] * 7,
                "dq": [0.0] * 7,
                "tracking_error": [0.0] * 7,
                "joint_torque": None,
            },
        }],
    }


def test_valid_sequence_passes_schema_and_semantics():
    program = _program()
    sequence = _sequence(program)
    Draft202012Validator(SEQUENCE_SCHEMA).validate(sequence)
    validate_observation_sequence(sequence, program)


def test_privileged_margin_is_rejected_even_if_nested():
    program = _program()
    sequence = _sequence(program)
    sequence["samples"][0]["vision"]["normalized_margin"] = 1.0
    with pytest.raises(ValueError, match="privileged keys"):
        validate_observation_sequence(sequence, program)


def test_unknown_entity_and_bad_quaternion_are_rejected():
    program = _program()
    sequence = _sequence(program)
    sequence["samples"][0]["vision"]["entity_hypotheses"][0]["entity_id"] = "unknown"
    with pytest.raises(ValueError, match="unknown entity"):
        validate_observation_sequence(sequence, program)
    sequence = _sequence(program)
    sequence["samples"][0]["vision"]["entity_hypotheses"][0]["hypotheses"][0][
        "quaternion_wxyz"] = [2.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="normalized"):
        validate_observation_sequence(sequence, program)


def test_non_monotonic_sequence_is_rejected():
    program = _program()
    sequence = _sequence(program)
    duplicate = copy.deepcopy(sequence["samples"][0])
    duplicate["timestamp_s"] = 0.02
    sequence["samples"].append(duplicate)
    with pytest.raises(ValueError, match="sample_index"):
        validate_observation_sequence(sequence, program)


def test_cartesian_wrench_must_have_six_values():
    program = _program()
    sequence = _sequence(program)
    sequence["samples"][0]["proprioception"]["wrench"] = [0.0] * 5
    with pytest.raises(ValueError, match="wrench must have six"):
        validate_observation_sequence(sequence, program)


def test_manifest_audit_separates_observation_and_truth(tmp_path):
    program = _program()
    sequence = _sequence(program)
    labels = {"case_id": "train_0000", "privileged_evaluation_only": True}
    (tmp_path / "program.json").write_text(json.dumps(program), encoding="utf-8")
    (tmp_path / "observation.json").write_text(json.dumps(sequence), encoding="utf-8")
    (tmp_path / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    manifest = {
        "schema": "precision_estimator_corpus_manifest_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generator_seed": 0,
        "observation_model": {
            "kind": "synthetic_pose_hypothesis_alpha",
            "view_count": 2,
            "translation_noise_std_m": 0.001,
            "rotation_noise_std_rad": 0.01,
            "view_dropout_probability": 0.1,
            "sample_period_s": 0.02,
        },
        "claim_scope": "synthetic_pose_hypothesis_smoke_only",
        "passes_R2": False,
        "R2_missing": ["raw_images"],
        "cases": [{
            "case_id": "train_0000",
            "partition": "train",
            "program_path": "program.json",
            "scene_path": "scene.json",
            "observation_path": "observation.json",
            "privileged_labels_path": "labels.json",
        }],
    }
    Draft202012Validator(MANIFEST_SCHEMA).validate(manifest)
    (tmp_path / "scene.json").write_text("{}", encoding="utf-8")
    (tmp_path / "estimator_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8")
    assert audit_estimator_corpus(tmp_path) == []

    manifest["cases"][0]["privileged_labels_path"] = "observation.json"
    (tmp_path / "estimator_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8")
    errors = audit_estimator_corpus(tmp_path)
    assert len(errors) == 1
    assert "paths are identical" in errors[0]
