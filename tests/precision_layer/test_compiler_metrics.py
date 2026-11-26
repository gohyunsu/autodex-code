import copy
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from precision_layer.compiler_metrics import load_samples, score_compiler_samples
from precision_layer.generator import GeneratorConfig, generate_cases


REPOSITORY = Path(__file__).resolve().parents[2]
SAMPLE_SCHEMA = json.loads((
    REPOSITORY
    / "demo/precision-insertion/config/constraint_compiler_sample.schema.json"
).read_text(encoding="utf-8"))


def _oracle() -> dict:
    cases = generate_cases(GeneratorConfig(
        seed=3, train_count=3, validation_count=1, test_count=1))
    return copy.deepcopy(cases[0]["program"])


def _oracle_with_repeated_roles() -> dict:
    cases = generate_cases(GeneratorConfig(
        seed=3, train_count=3, validation_count=1, test_count=1))
    return copy.deepcopy(cases[-1]["program"])


def _sample(tmp_path: Path, oracle: dict, predicted: dict) -> dict:
    oracle_path = tmp_path / "oracle.json"
    predicted_path = tmp_path / "predicted.json"
    oracle_path.write_text(json.dumps(oracle), encoding="utf-8")
    predicted_path.write_text(json.dumps(predicted), encoding="utf-8")
    sample = {
        "schema": "precision_constraint_compiler_sample_v1",
        "sample_id": "sample_000",
        "instruction": "Move the payload to the goal while preserving clearance, then establish contact.",
        "scene_entities": [
            {"entity_id": entity["entity_id"], "role": entity["role"]}
            for entity in oracle["entities"]
        ],
        "oracle_program_path": oracle_path.name,
        "predicted_program_path": predicted_path.name,
    }
    Draft202012Validator(SAMPLE_SCHEMA).validate(sample)
    manifest = tmp_path / "samples.jsonl"
    manifest.write_text(json.dumps(sample) + "\n", encoding="utf-8")
    return {"manifest": manifest, "sample": sample}


def test_identical_program_scores_perfectly(tmp_path):
    oracle = _oracle()
    fixture = _sample(tmp_path, oracle, copy.deepcopy(oracle))

    loaded = load_samples(fixture["manifest"])
    assert Path(loaded[0]["oracle_program_path"]).is_absolute()
    metrics = score_compiler_samples(loaded)

    assert metrics["valid_program_rate"] == 1.0
    assert metrics["exact_graph_isomorphism_rate"] == 1.0
    assert metrics["exact_grounded_program_rate"] == 1.0
    assert metrics["predicate_primitive"]["f1"] == 1.0
    assert metrics["predicate_entity_grounding"]["f1"] == 1.0
    assert metrics["entity_mention"]["f1"] == 1.0
    assert metrics["stage_count_mae"] == 0.0


def test_valid_partial_graph_is_scored_without_becoming_exact(tmp_path):
    oracle = _oracle()
    predicted = copy.deepcopy(oracle)
    predicted["stages"] = [predicted["stages"][0]]
    fixture = _sample(tmp_path, oracle, predicted)

    metrics = score_compiler_samples(load_samples(fixture["manifest"]))

    assert metrics["valid_program_rate"] == 1.0
    assert metrics["exact_graph_isomorphism_rate"] == 0.0
    assert metrics["exact_grounded_program_rate"] == 0.0
    assert 0.0 < metrics["predicate_primitive"]["f1"] < 1.0
    assert metrics["stage_count_mae"] == 1.0


def test_invented_scene_entity_invalidates_prediction(tmp_path):
    oracle = _oracle()
    predicted = copy.deepcopy(oracle)
    predicted["entities"].append({
        "entity_id": "invented_socket",
        "role": "target",
        "geometry": None,
        "state_source": "online_estimate",
    })
    predicted["stages"][0]["predicates"][0]["entities"][1] = "invented_socket"
    fixture = _sample(tmp_path, oracle, predicted)

    metrics = score_compiler_samples(load_samples(fixture["manifest"]))

    assert metrics["valid_program_rate"] == 0.0
    assert metrics["exact_graph_isomorphism_rate"] == 0.0
    assert metrics["exact_grounded_program_rate"] == 0.0
    assert metrics["stage_count_mae"] is None
    assert metrics["invalid_error_types"] == {"ProgramValidationError": 1}


def test_unfrozen_evaluator_invalidates_prediction(tmp_path):
    oracle = _oracle()
    predicted = copy.deepcopy(oracle)
    predicted["stages"][0]["predicates"][0]["evaluator"] = "task_specific_magic"
    fixture = _sample(tmp_path, oracle, predicted)

    metrics = score_compiler_samples(load_samples(fixture["manifest"]))

    assert metrics["valid_program_rate"] == 0.0
    assert metrics["invalid_error_types"] == {"ProgramValidationError": 1}


def test_same_role_entity_swap_is_detected_as_bad_grounding(tmp_path):
    oracle = _oracle_with_repeated_roles()
    predicted = copy.deepcopy(oracle)
    for stage in predicted["stages"]:
        for predicate in stage["predicates"]:
            predicate["entities"] = [
                "movable_neighbour" if entity_id == "boundary"
                else "boundary" if entity_id == "movable_neighbour"
                else entity_id
                for entity_id in predicate["entities"]
            ]
            if predicate["reference_frame"] == "boundary":
                predicate["reference_frame"] = "movable_neighbour"
            elif predicate["reference_frame"] == "movable_neighbour":
                predicate["reference_frame"] = "boundary"
    fixture = _sample(tmp_path, oracle, predicted)

    metrics = score_compiler_samples(load_samples(fixture["manifest"]))

    assert metrics["valid_program_rate"] == 1.0
    assert metrics["exact_graph_isomorphism_rate"] == 1.0
    assert metrics["exact_grounded_program_rate"] == 0.0
    assert metrics["predicate_primitive"]["f1"] == 1.0
    assert metrics["predicate_entity_grounding"]["f1"] < 1.0
    assert metrics["entity_mention"]["f1"] == 1.0


def test_changed_scene_role_invalidates_prediction(tmp_path):
    oracle = _oracle()
    predicted = copy.deepcopy(oracle)
    predicted["entities"][0]["role"] = "target"
    fixture = _sample(tmp_path, oracle, predicted)

    metrics = score_compiler_samples(load_samples(fixture["manifest"]))

    assert metrics["valid_program_rate"] == 0.0
    assert metrics["invalid_error_types"] == {"ProgramValidationError": 1}


def test_sample_schema_is_required(tmp_path):
    manifest = tmp_path / "samples.jsonl"
    manifest.write_text(json.dumps({
        "schema": "unknown",
        "oracle_program_path": "oracle.json",
        "predicted_program_path": "prediction.json",
    }) + "\n", encoding="utf-8")

    try:
        load_samples(manifest)
    except ValueError as error:
        assert "unsupported schema" in str(error)
    else:
        raise AssertionError("load_samples accepted an unsupported schema")
