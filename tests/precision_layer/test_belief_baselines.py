import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from precision_layer.belief_baselines import (
    export_baseline_samples,
    fit_primitive_priors,
)


SCHEMA = json.loads((Path(__file__).resolve().parents[2] /
                     "demo/precision-insertion/config/active_constraint_belief_sample.schema.json").read_text())


def _program(case_id: str, evaluator: str = "mesh_signed_distance") -> dict:
    return {
        "schema": "precision_constraint_program_v1",
        "program_id": f"program_{case_id}",
        "stages": [{"stage_id": "motion", "predicates": [{
            "predicate_id": "clearance", "type": "signed_clearance",
            "evaluator": evaluator,
        }]}],
    }


def _make_corpus(tmp_path: Path, *, unseen_test_evaluator=False) -> Path:
    root = tmp_path / "corpus"
    (root / "programs").mkdir(parents=True)
    (root / "labels").mkdir()
    cases = []
    physics = []
    specifications = (
        ("train_0", "train", [(True, -1.0), (False, 2.0)]),
        ("validation_0", "validation", [(True, -0.5)]),
        ("test_0", "test", [(True, 0.5)]),
    )
    for case_id, partition, labels in specifications:
        evaluator = ("new_evaluator" if unseen_test_evaluator and partition == "test"
                     else "mesh_signed_distance")
        program_path = root / "programs" / f"{case_id}.json"
        program_path.write_text(json.dumps(_program(case_id, evaluator)))
        label_path = root / "labels" / f"{case_id}.json"
        label_path.write_text(json.dumps({
            "case_id": case_id,
            "waypoints": [{
                "waypoint_index": index,
                "active_stage_ids": ["motion"],
                "margins": {"clearance": {
                    "active": active,
                    "normalized_margin": margin,
                }},
            } for index, (active, margin) in enumerate(labels)],
        }))
        cases.append({
            "case_id": case_id, "partition": partition,
            "program_path": str(program_path.relative_to(root)),
        })
        physics.append({
            "case_id": case_id,
            "privileged_labels_path": str(label_path.relative_to(root)),
        })
    (root / "index.json").write_text(json.dumps({
        "schema": "precision_benchmark_index_v1", "cases": cases}))
    (root / "physics_manifest.json").write_text(json.dumps({
        "schema": "precision_physics_corpus_alpha_v1", "cases": physics}))
    return root


def test_prior_is_fit_only_from_training_partition(tmp_path):
    root = _make_corpus(tmp_path)
    priors = fit_primitive_priors(root, margin_std_floor=0.1)
    prior = priors[("signed_clearance", "mesh_signed_distance")]

    assert prior.training_observations == 2
    assert prior.probability_active == 0.5
    assert prior.probability_violation == 0.5
    assert prior.normalized_margin_mean == 0.5
    assert prior.normalized_margin_std == 1.5


def test_prior_export_preserves_test_truth_and_frozen_prediction(tmp_path):
    root = _make_corpus(tmp_path)
    samples, _ = export_baseline_samples(
        root, baseline="primitive_prior", partitions=("test",))

    assert len(samples) == 1
    Draft202012Validator(SCHEMA).validate(samples[0])
    prediction = samples[0]["prediction"]["predicate_beliefs"][0]
    truth = samples[0]["truth"]["predicates"][0]
    assert prediction["normalized_margin_mean"] == 0.5
    assert truth["normalized_margin"] == 0.5
    assert truth["violated"] is False


def test_privileged_oracle_is_explicit_and_exact(tmp_path):
    samples, _ = export_baseline_samples(
        _make_corpus(tmp_path), baseline="privileged_oracle",
        partitions=("validation",), margin_std_floor=0.2)
    prediction = samples[0]["prediction"]["predicate_beliefs"][0]
    assert prediction == {
        "predicate_id": "clearance",
        "probability_active": 1.0,
        "probability_violation": 1.0,
        "normalized_margin_mean": -0.5,
        "normalized_margin_std": 0.2,
    }


def test_export_rejects_test_primitive_absent_from_train(tmp_path):
    with pytest.raises(ValueError, match="unseen in train"):
        export_baseline_samples(
            _make_corpus(tmp_path, unseen_test_evaluator=True),
            baseline="primitive_prior", partitions=("test",))
