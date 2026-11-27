"""Metrics for language/scene to constraint-program compilation.

Compiler evaluation is deliberately separated from metric execution.  A
prediction must reuse supplied scene entity IDs and the frozen primitive
vocabulary; it cannot hide a task-specific controller behind a task name.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from .program import ProgramValidationError, are_programs_isomorphic, validate_program


ALLOWED_PRIMITIVES = {
    ("pose_equality", "relative_pose_residual"),
    ("signed_clearance", "mesh_signed_distance"),
    ("required_contact", "pair_contact_state"),
    ("forbidden_contact", "pair_contact_state"),
    ("disturbance_budget", "entity_pose_displacement"),
    ("path_manifold", "manifold_distance"),
}


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def load_samples(path: Path) -> List[dict]:
    source = Path(path).expanduser().resolve()
    samples: List[dict] = []
    for line_number, line in enumerate(
            source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"compiler sample line {line_number} is not an object")
        if value.get("schema") != "precision_constraint_compiler_sample_v1":
            raise ValueError(
                f"compiler sample line {line_number} has an unsupported schema")
        value = dict(value)
        for key in ("oracle_program_path", "predicted_program_path"):
            if not isinstance(value.get(key), str) or not value[key]:
                raise ValueError(
                    f"compiler sample line {line_number} requires {key}")
            candidate = Path(value[key])
            value[key] = str(candidate if candidate.is_absolute()
                             else (source.parent / candidate).resolve())
        samples.append(value)
    if not samples:
        raise ValueError("compiler sample file is empty")
    return samples


def _entity_roles(program: Mapping) -> Dict[str, str]:
    return {entity["entity_id"]: entity["role"] for entity in program["entities"]}


def _predicate_signatures(program: Mapping) -> Counter:
    roles = _entity_roles(program)
    signatures = []
    for stage in program["stages"]:
        for predicate in stage["predicates"]:
            signatures.append((
                predicate["type"],
                predicate["evaluator"],
                tuple(roles[entity_id] for entity_id in predicate["entities"]),
                bool(predicate["hard"]),
                predicate["terminal_role"],
            ))
    return Counter(signatures)


def _grounded_predicate_signatures(program: Mapping) -> Counter:
    return Counter(
        (
            predicate["type"],
            predicate["evaluator"],
            tuple(predicate["entities"]),
            bool(predicate["hard"]),
            predicate["terminal_role"],
        )
        for stage in program["stages"]
        for predicate in stage["predicates"]
    )


def _used_entities(program: Mapping) -> set[str]:
    return {
        entity_id
        for stage in program["stages"]
        for predicate in stage["predicates"]
        for entity_id in predicate["entities"]
    }


def validate_compiled_program(
    program: Mapping,
    scene_entity_roles: Mapping[str, str],
) -> None:
    """Validate a compiler output against the frozen scene/vocabulary contract.

    This is intentionally public so the online request/response boundary and
    the offline scorer apply the same semantic checks.  JSON-Schema validation
    remains the caller's responsibility; this function enforces graph,
    grounding and frozen-vocabulary invariants that the schema cannot express.
    """

    validate_program(program)
    if program.get("vocabulary_version") != "v1":
        raise ProgramValidationError("compiler must use frozen vocabulary v1")
    declared_roles = _entity_roles(program)
    if not set(declared_roles) <= set(scene_entity_roles):
        raise ProgramValidationError(
            "compiler invented entity IDs absent from the supplied scene")
    for entity_id, role in declared_roles.items():
        if scene_entity_roles[entity_id] != role:
            raise ProgramValidationError(
                f"compiler changed the supplied role of entity {entity_id}")
    for stage in program["stages"]:
        for predicate in stage["predicates"]:
            primitive = (predicate["type"], predicate["evaluator"])
            if primitive not in ALLOWED_PRIMITIVES:
                raise ProgramValidationError(
                    f"unsupported frozen primitive: {primitive}")


def _f1_counts(predicted: Counter, actual: Counter) -> tuple[int, int, int]:
    true_positive = sum((predicted & actual).values())
    return true_positive, sum(predicted.values()), sum(actual.values())


def score_compiler_samples(samples: Sequence[Mapping]) -> dict:
    if not samples:
        raise ValueError("at least one compiler sample is required")
    valid = 0
    exact_structure = 0
    exact_grounded = 0
    predicate_tp = predicate_predicted = predicate_actual = 0
    grounding_tp = grounding_predicted = grounding_actual = 0
    entity_tp = entity_predicted = entity_actual = 0
    stage_absolute_errors: List[int] = []
    errors: Counter = Counter()

    for sample in samples:
        scene_entities = sample.get("scene_entities")
        if not isinstance(scene_entities, list) or not scene_entities:
            raise ValueError("compiler sample requires scene_entities")
        scene_roles = {
            item["entity_id"]: item.get("role") for item in scene_entities
            if isinstance(item, dict) and isinstance(item.get("entity_id"), str)
        }
        if len(scene_roles) != len(scene_entities):
            raise ValueError("scene entity IDs must be unique and non-empty")
        if any(not isinstance(role, str) or not role for role in scene_roles.values()):
            raise ValueError("scene entity roles must be non-empty strings")
        oracle = _json(Path(sample["oracle_program_path"]))
        validate_compiled_program(oracle, scene_roles)
        try:
            predicted = _json(Path(sample["predicted_program_path"]))
            validate_compiled_program(predicted, scene_roles)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            errors[type(error).__name__] += 1
            actual_signatures = _predicate_signatures(oracle)
            predicate_actual += sum(actual_signatures.values())
            actual_grounding = _grounded_predicate_signatures(oracle)
            grounding_actual += sum(actual_grounding.values())
            entity_actual += len(_used_entities(oracle))
            continue

        valid += 1
        structure_matches = are_programs_isomorphic(predicted, oracle)
        grounding_matches = (
            _grounded_predicate_signatures(predicted)
            == _grounded_predicate_signatures(oracle))
        exact_structure += int(structure_matches)
        exact_grounded += int(structure_matches and grounding_matches)
        tp, pred_count, actual_count = _f1_counts(
            _predicate_signatures(predicted), _predicate_signatures(oracle))
        predicate_tp += tp
        predicate_predicted += pred_count
        predicate_actual += actual_count
        tp, pred_count, actual_count = _f1_counts(
            _grounded_predicate_signatures(predicted),
            _grounded_predicate_signatures(oracle))
        grounding_tp += tp
        grounding_predicted += pred_count
        grounding_actual += actual_count
        predicted_entities = _used_entities(predicted)
        actual_entities = _used_entities(oracle)
        entity_tp += len(predicted_entities & actual_entities)
        entity_predicted += len(predicted_entities)
        entity_actual += len(actual_entities)
        stage_absolute_errors.append(
            abs(len(predicted["stages"]) - len(oracle["stages"])))

    def precision_recall_f1(tp: int, predicted: int, actual: int) -> dict:
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        return {"precision": precision, "recall": recall, "f1": f1}

    return {
        "schema": "precision_constraint_compiler_metrics_v1",
        "samples": len(samples),
        "valid_program_rate": valid / len(samples),
        "exact_graph_isomorphism_rate": exact_structure / len(samples),
        "exact_grounded_program_rate": exact_grounded / len(samples),
        "predicate_primitive": precision_recall_f1(
            predicate_tp, predicate_predicted, predicate_actual),
        "predicate_entity_grounding": precision_recall_f1(
            grounding_tp, grounding_predicted, grounding_actual),
        "entity_mention": precision_recall_f1(
            entity_tp, entity_predicted, entity_actual),
        "stage_count_mae": (
            sum(stage_absolute_errors) / len(stage_absolute_errors)
            if stage_absolute_errors else None),
        "invalid_error_types": dict(sorted(errors.items())),
        "frozen_vocabulary": [
            {"type": kind, "evaluator": evaluator}
            for kind, evaluator in sorted(ALLOWED_PRIMITIVES)
        ],
    }
