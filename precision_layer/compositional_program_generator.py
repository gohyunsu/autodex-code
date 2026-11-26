"""Generate variable-size, task-name-free constraint-program corpora.

This structural-v3 generator is the data-contract successor to the original
fixed primitive programs.  It varies entity count and constraint composition,
holds out complete graph topologies, and declares a frozen interaction-mode
vocabulary in predicate parameters.  It deliberately does not generate
physics, observations or labels; its manifest therefore cannot pass R1/R2.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from .audit import audit_cases
from .generator import _predicate
from .program import are_programs_isomorphic, validate_program


GENERATOR_REVISION = "structural_v3_variable_constraint_graph"
CONTACT_MODES = (
    "separation",
    "impact",
    "sticking",
    "sliding",
    "transfer",
)


@dataclass(frozen=True)
class CompositionalGeneratorConfig:
    seed: int = 0
    train_count: int = 48
    validation_count: int = 12
    test_count: int = 24
    max_boundary_entities: int = 3
    max_movable_entities: int = 3

    def validate(self) -> None:
        if min(self.train_count, self.validation_count, self.test_count) < 1:
            raise ValueError("every partition must contain at least one case")
        if self.train_count < 6:
            raise ValueError("train_count must cover six development compositions")
        if self.max_boundary_entities < 2 or self.max_movable_entities < 2:
            raise ValueError("variable graph generator requires at least two entities")


def _entity(entity_id: str, role: str, state_source: str) -> dict:
    return {
        "entity_id": entity_id,
        "role": role,
        "geometry": None,
        "state_source": state_source,
    }


def _with_parameters(predicate: dict, **parameters: Any) -> dict:
    result = dict(predicate)
    result["parameters"] = parameters
    return result


def _contact_predicate(
    predicate_id: str,
    predicate_type: str,
    entities: Sequence[str],
    *,
    tolerance_m: float,
    terminal_role: str,
    activation: Mapping[str, Any] | None = None,
) -> dict:
    return _with_parameters(_predicate(
        predicate_id, predicate_type, entities,
        evaluator="pair_contact_state", tolerance_value=tolerance_m,
        terminal_role=terminal_role, activation=activation),
        allowed_modes=list(CONTACT_MODES),
        latent_mode_required=True)


def _program(
    *,
    program_id: str,
    composition: str,
    tolerance_m: float,
    boundary_count: int,
    movable_count: int,
    held_out: bool,
    created_at: str,
) -> dict:
    entities = [
        _entity("payload", "manipulated", "robot_kinematics"),
        _entity("goal", "target", "online_estimate"),
    ]
    boundaries = [f"boundary_{index}" for index in range(boundary_count)]
    neighbours = [f"movable_{index}" for index in range(movable_count)]
    entities += [
        _entity(value, "environment", "online_estimate")
        for value in boundaries + neighbours]

    goal = _predicate(
        "goal_relation", "pose_equality", ["payload", "goal"],
        evaluator="relative_pose_residual", tolerance_value=tolerance_m,
        hard=False)
    clearances = [_predicate(
        f"clearance_{index}", "signed_clearance", ["payload", entity_id],
        evaluator="mesh_signed_distance", tolerance_value=tolerance_m,
        terminal_role="failure")
        for index, entity_id in enumerate(boundaries)]
    disturbances = [_with_parameters(_predicate(
        f"disturbance_{index}", "disturbance_budget", [entity_id],
        evaluator="entity_pose_displacement",
        tolerance_value=2.0 * tolerance_m, terminal_role="failure"),
        response_modes=[
            "contact_without_transfer", "sticking_transfer",
            "sliding_transfer"],
        latent_mode_required=True)
        for index, entity_id in enumerate(neighbours)]
    forbidden = [_contact_predicate(
        f"forbidden_{index}", "forbidden_contact", ["payload", entity_id],
        tolerance_m=tolerance_m, terminal_role="failure")
        for index, entity_id in enumerate(neighbours)]
    guide = _predicate(
        "guide_relation", "path_manifold", ["payload", boundaries[0]],
        evaluator="manifold_distance", tolerance_value=tolerance_m,
        terminal_role="failure")
    target_contact = _contact_predicate(
        "target_contact", "required_contact", ["payload", "goal"],
        tolerance_m=tolerance_m, terminal_role="success", activation={
            "mode": "after_predicate", "depends_on": ["goal_relation"]})

    if composition == "clearance_goal":
        stages = [{
            "stage_id": "stage_0", "predecessors": [],
            "available_action_primitives": ["cartesian_delta"],
            "predicates": [*clearances, goal],
            "terminal_success": ["goal_relation"],
        }]
    elif composition == "forbidden_goal":
        stages = [{
            "stage_id": "stage_0", "predecessors": [],
            "available_action_primitives": ["cartesian_delta"],
            "predicates": [*forbidden, goal],
            "terminal_success": ["goal_relation"],
        }]
    elif composition == "manifold_goal":
        stages = [{
            "stage_id": "stage_0", "predecessors": [],
            "available_action_primitives": ["tangent_delta"],
            "predicates": [guide, goal],
            "terminal_success": ["goal_relation"],
        }]
    elif composition == "disturbance_goal":
        stages = [{
            "stage_id": "stage_0", "predecessors": [],
            "available_action_primitives": ["cartesian_delta"],
            "predicates": [*disturbances, goal],
            "terminal_success": ["goal_relation"],
        }]
    elif composition == "alignment_contact":
        stages = [
            {
                "stage_id": "stage_0", "predecessors": [],
                "available_action_primitives": ["cartesian_delta"],
                "predicates": [goal],
                "terminal_success": ["goal_relation"],
            },
            {
                "stage_id": "stage_1", "predecessors": ["stage_0"],
                "available_action_primitives": ["guarded_delta"],
                "predicates": [target_contact],
                "terminal_success": ["target_contact"],
            },
        ]
    elif composition == "clearance_disturbance_goal":
        stages = [{
            "stage_id": "stage_0", "predecessors": [],
            "available_action_primitives": ["cartesian_delta"],
            "predicates": [*clearances, *disturbances, goal],
            "terminal_success": ["goal_relation"],
        }]
    elif composition == "guided_clearance_disturbance_contact":
        stages = [
            {
                "stage_id": "stage_0", "predecessors": [],
                "available_action_primitives": [
                    "cartesian_delta", "tangent_delta"],
                "predicates": [
                    guide, *clearances, *disturbances, goal],
                "terminal_success": ["goal_relation"],
            },
            {
                "stage_id": "stage_1", "predecessors": ["stage_0"],
                "available_action_primitives": ["guarded_delta"],
                "predicates": [target_contact],
                "terminal_success": ["target_contact"],
            },
        ]
    elif composition == "clearance_forbidden_then_contact":
        stages = [
            {
                "stage_id": "stage_0", "predecessors": [],
                "available_action_primitives": ["cartesian_delta"],
                "predicates": [*clearances, *forbidden, goal],
                "terminal_success": ["goal_relation"],
            },
            {
                "stage_id": "stage_1", "predecessors": ["stage_0"],
                "available_action_primitives": ["guarded_delta"],
                "predicates": [target_contact],
                "terminal_success": ["target_contact"],
            },
        ]
    elif composition == "contact_then_guided_goal":
        early_contact = _contact_predicate(
            "initial_contact", "required_contact",
            ["payload", boundaries[0]], tolerance_m=tolerance_m,
            terminal_role="success")
        stages = [
            {
                "stage_id": "stage_0", "predecessors": [],
                "available_action_primitives": ["guarded_delta"],
                "predicates": [early_contact],
                "terminal_success": ["initial_contact"],
            },
            {
                "stage_id": "stage_1", "predecessors": ["stage_0"],
                "available_action_primitives": ["tangent_delta"],
                "predicates": [guide, *disturbances, goal],
                "terminal_success": ["goal_relation"],
            },
        ]
    else:
        raise ValueError(f"unknown composition: {composition}")

    program = {
        "schema": "precision_constraint_program_v1",
        "program_id": program_id,
        "vocabulary_version": "v1",
        "entities": entities,
        "stages": stages,
        "generalization_contract": {
            "geometry": "held_out_family" if held_out else "seen_instance",
            "layout": "held_out_generator" if held_out else "seen_instance",
            "composition": "held_out_topology" if held_out else "seen_graph",
            "upstream_policy": (
                "held_out_policy_class" if held_out else "seen_policy"),
            "allowed_test_time_operations": [
                "state_estimation", "deterministic_geometry_processing",
                "deterministic_action_optimization"],
            "known_geometry_at_test": True,
            "test_specific_demonstrations": 0,
            "test_specific_gradient_updates": 0,
        },
        "provenance": {
            "created_at": created_at,
            "program_revision": "1",
            "generator_revision": GENERATOR_REVISION,
            "notes": (
                "variable-size structural graph only; no task label, physics, "
                "observation or privileged label generated"),
        },
    }
    validate_program(program)
    return program


def generate_compositional_cases(
    config: CompositionalGeneratorConfig,
    *,
    created_at: str = "1970-01-01T00:00:00+00:00",
) -> list[dict]:
    config.validate()
    rng = random.Random(config.seed)
    development = (
        "clearance_goal", "forbidden_goal", "manifold_goal",
        "disturbance_goal", "alignment_contact",
        "clearance_disturbance_goal")
    heldout = (
        "guided_clearance_disturbance_contact",
        "clearance_forbidden_then_contact",
        "contact_then_guided_goal")
    cases = []

    def add(partition: str, count: int, pool: Sequence[str], test: bool) -> None:
        for index in range(count):
            composition = pool[index % len(pool)]
            # Test programs use at least two entities of each relevant class;
            # development still covers variable cardinality up to the same
            # maximum, so cardinality itself is not the Z4 shortcut.
            boundary_count = rng.randint(
                2 if test else 1, config.max_boundary_entities)
            movable_count = rng.randint(
                2 if test else 1, config.max_movable_entities)
            case_id = f"{partition}_{index:04d}"
            cases.append({
                "case_id": case_id,
                "partition": partition,
                "geometry_family": (
                    f"heldout_mesh_family_{index % 4}" if test else
                    f"development_mesh_family_{index % 6}"),
                "layout_family": (
                    f"heldout_layout_generator_{index % 3}" if test else
                    f"development_layout_generator_{index % 4}"),
                "base_policy_class": (
                    "language_conditioned" if test else
                    rng.choice(("model_based", "imitation"))),
                "program": _program(
                    program_id=f"program_{case_id}",
                    composition=composition,
                    tolerance_m=rng.choice((0.0005, 0.001, 0.002, 0.005)),
                    boundary_count=boundary_count,
                    movable_count=movable_count,
                    held_out=test,
                    created_at=created_at),
            })

    add("train", config.train_count, development, False)
    add("validation", config.validation_count, development, False)
    add("test", config.test_count, heldout, True)
    violations = audit_cases(cases)
    if violations:
        raise RuntimeError(f"compositional split audit failed: {violations}")
    return cases


def _unique_graph_count(programs: Sequence[Mapping]) -> int:
    representatives = []
    for program in programs:
        if not any(are_programs_isomorphic(program, other)
                   for other in representatives):
            representatives.append(program)
    return len(representatives)


def _partition_summary(cases: Sequence[Mapping], partition: str) -> dict:
    selected = [case for case in cases if case["partition"] == partition]
    entity_counts = [len(case["program"]["entities"]) for case in selected]
    predicate_counts = [sum(
        len(stage["predicates"]) for stage in case["program"]["stages"])
        for case in selected]
    primitive_counts = Counter(
        f"{predicate['type']}:{predicate['evaluator']}"
        for case in selected for stage in case["program"]["stages"]
        for predicate in stage["predicates"])
    return {
        "case_count": len(selected),
        "entity_count_min": min(entity_counts),
        "entity_count_max": max(entity_counts),
        "predicate_count_min": min(predicate_counts),
        "predicate_count_max": max(predicate_counts),
        "unique_graph_isomorphism_classes": _unique_graph_count([
            case["program"] for case in selected]),
        "predicate_primitive_counts": dict(sorted(primitive_counts.items())),
    }


def write_compositional_corpus(
    output_dir: Path,
    config: CompositionalGeneratorConfig,
) -> Path:
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    programs = output / "programs"
    programs.mkdir()
    created_at = datetime.now(timezone.utc).isoformat()
    cases = generate_compositional_cases(config, created_at=created_at)
    index_cases = []
    for case in cases:
        path = programs / f"{case['case_id']}.json"
        path.write_text(
            json.dumps(case["program"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        row = {key: value for key, value in case.items() if key != "program"}
        row["program_path"] = str(path.relative_to(output))
        index_cases.append(row)
    index = output / "index.json"
    index.write_text(json.dumps({
        "schema": "precision_benchmark_index_v1", "cases": index_cases,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = output / "structure_manifest.json"
    manifest.write_text(json.dumps({
        "schema": "precision_compositional_structure_corpus_v1",
        "created_at": created_at,
        "generator_revision": GENERATOR_REVISION,
        "generator_seed": config.seed,
        "contact_mode_vocabulary": CONTACT_MODES,
        "task_or_archetype_label_emitted": False,
        "split_leakage_audit_passed": True,
        "partitions": {
            partition: _partition_summary(cases, partition)
            for partition in ("train", "validation", "test")},
        "passes_R0": True,
        "passes_R1": False,
        "R1_missing": [
            "validated_mesh_geometry_instances",
            "physics_worlds_and_trajectories",
            "privileged_constraint_and_contact_mode_labels",
            "deployment_visible_observation_sequences",
            "independent_upstream_policy_implementations",
        ],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
