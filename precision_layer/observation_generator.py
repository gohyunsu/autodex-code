"""Synthetic pose-hypothesis observations for R2 interface smoke tests.

This generator intentionally never opens privileged label files.  It perturbs
simulator trajectory state into a multi-source pose distribution so estimator
plumbing can be exercised before raw-image and proprioceptive simulators exist.
It is not evidence that multi-view perception or R2 has been solved.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Mapping, Sequence

from .estimator_corpus import audit_estimator_corpus
from .program import validate_program


@dataclass(frozen=True)
class ObservationGeneratorConfig:
    seed: int = 0
    view_count: int = 4
    translation_noise_std_m: float = 0.0015
    rotation_noise_std_rad: float = 0.015
    view_dropout_probability: float = 0.1
    include_environment_entities: bool = False
    environment_entity_dropout_probability: float = 0.0
    environment_entity_blackout_count: int = 0
    environment_entity_blackout_length_samples: int = 0
    sample_period_s: float = 0.02

    def validate(self) -> None:
        if self.view_count < 1:
            raise ValueError("view_count must be positive")
        if not math.isfinite(self.translation_noise_std_m) or self.translation_noise_std_m <= 0:
            raise ValueError("translation_noise_std_m must be finite and positive")
        if not math.isfinite(self.rotation_noise_std_rad) or self.rotation_noise_std_rad < 0:
            raise ValueError("rotation_noise_std_rad must be finite and non-negative")
        if not 0.0 <= self.view_dropout_probability <= 1.0:
            raise ValueError("view_dropout_probability must be in [0, 1]")
        if type(self.include_environment_entities) is not bool:
            raise ValueError("include_environment_entities must be boolean")
        if not 0.0 <= self.environment_entity_dropout_probability <= 1.0:
            raise ValueError(
                "environment_entity_dropout_probability must be in [0, 1]")
        if (type(self.environment_entity_blackout_count) is not int or
                self.environment_entity_blackout_count < 0):
            raise ValueError(
                "environment_entity_blackout_count must be a non-negative integer")
        if (type(self.environment_entity_blackout_length_samples) is not int or
                self.environment_entity_blackout_length_samples < 0):
            raise ValueError(
                "environment_entity_blackout_length_samples must be a "
                "non-negative integer")
        if ((self.environment_entity_blackout_count == 0) !=
                (self.environment_entity_blackout_length_samples == 0)):
            raise ValueError(
                "environment entity blackout count and length must both be "
                "zero or both be positive")
        if not math.isfinite(self.sample_period_s) or self.sample_period_s <= 0:
            raise ValueError("sample_period_s must be finite and positive")


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _case_seed(seed: int, case_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{case_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _contiguous_blackout_indices(
    *,
    sample_count: int,
    interval_count: int,
    interval_length: int,
    seed: int,
) -> frozenset[int]:
    """Sample non-overlapping blackouts without reading physical labels."""

    if interval_count == 0 and interval_length == 0:
        return frozenset()
    if (sample_count < 1 or interval_count < 1 or interval_length < 1 or
            interval_count * interval_length >= sample_count):
        raise ValueError(
            "contiguous blackouts must leave at least one visible sample")
    candidates = list(range(sample_count - interval_length + 1))
    random.Random(seed).shuffle(candidates)
    selected: list[range] = []
    for start in candidates:
        candidate = range(start, start + interval_length)
        if any(set(candidate) & set(existing) for existing in selected):
            continue
        selected.append(candidate)
        if len(selected) == interval_count:
            return frozenset(index for span in selected for index in span)
    raise ValueError(
        "cannot place the requested non-overlapping contiguous blackouts")


def _quaternion_from_rotation_vector(vector: Sequence[float]) -> list[float]:
    angle = math.sqrt(sum(value * value for value in vector))
    if angle <= 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    scale = math.sin(0.5 * angle) / angle
    return [math.cos(0.5 * angle), *(scale * value for value in vector)]


def _hypothesis(
    rng: random.Random,
    position: Sequence[float],
    config: ObservationGeneratorConfig,
    source_id: str,
) -> dict:
    translation = [
        float(value) + rng.gauss(0.0, config.translation_noise_std_m)
        for value in position
    ]
    rotation_vector = [
        rng.gauss(0.0, config.rotation_noise_std_rad)
        for _ in range(3)
    ]
    return {
        "translation_m": translation,
        "quaternion_wxyz": _quaternion_from_rotation_vector(rotation_vector),
        "covariance_diagonal": [
            config.translation_noise_std_m ** 2,
            config.translation_noise_std_m ** 2,
            config.translation_noise_std_m ** 2,
            config.rotation_noise_std_rad ** 2,
            config.rotation_noise_std_rad ** 2,
            config.rotation_noise_std_rad ** 2,
        ],
        "source_ids": [source_id],
        "weight": 1.0,
    }


def _entity_hypotheses(
    rng: random.Random,
    entity_id: str,
    position: Sequence[float],
    config: ObservationGeneratorConfig,
    *,
    allow_dropout: bool,
) -> dict | None:
    values = []
    for index in range(config.view_count):
        if allow_dropout and rng.random() < config.view_dropout_probability:
            continue
        values.append(_hypothesis(rng, position, config, f"synthetic_view_{index:02d}"))
    if not values:
        return None
    weight = 1.0 / len(values)
    for value in values:
        value["weight"] = weight
    return {"entity_id": entity_id, "hypotheses": values}


def build_observation_sequence(
    *,
    case: Mapping,
    scene: Mapping,
    trajectory: Mapping,
    program: Mapping,
    config: ObservationGeneratorConfig,
    proprioception_trace: Sequence[Mapping] | None = None,
    environment_trace: Sequence[Mapping] | None = None,
) -> dict:
    """Build one deterministic observation sequence without label access."""

    config.validate()
    validate_program(program)
    case_id = case["case_id"]
    if scene.get("case_id") != case_id or trajectory.get("case_id") != case_id:
        raise ValueError("case, scene and trajectory IDs differ")
    positions = trajectory.get("positions_m")
    if not isinstance(positions, list) or not positions:
        raise ValueError("trajectory requires positions_m")
    goal = scene.get("goal_position")
    if not isinstance(goal, list) or len(goal) != 3:
        raise ValueError("scene requires a 3D goal_position")
    if (proprioception_trace is not None and
            len(proprioception_trace) != len(positions)):
        raise ValueError("proprioception trace length differs from trajectory")
    if (environment_trace is not None and
            len(environment_trace) != len(positions)):
        raise ValueError("environment trace length differs from trajectory")
    if config.include_environment_entities and environment_trace is None:
        raise ValueError(
            "environment entity observations require an environment trace")
    rng = random.Random(_case_seed(config.seed, case_id))
    declared_entities = {
        entity["entity_id"] for entity in program["entities"]}
    blackout_by_entity: dict[str, frozenset[int]] = {}
    if config.include_environment_entities:
        observed_environment_entities = sorted({
            str(entity_id)
            for row in environment_trace
            for entity_id in row.get("entity_positions_m", {})
            if entity_id in declared_entities
        })
        for entity_id in observed_environment_entities:
            blackout_by_entity[entity_id] = _contiguous_blackout_indices(
                sample_count=len(positions),
                interval_count=config.environment_entity_blackout_count,
                interval_length=(
                    config.environment_entity_blackout_length_samples),
                seed=_case_seed(
                    config.seed, f"{case_id}:blackout:{entity_id}"),
            )
    samples = []
    previous = list(map(float, positions[0]))
    for index, raw_position in enumerate(positions):
        position = list(map(float, raw_position))
        if len(position) != 3 or not all(math.isfinite(value) for value in position):
            raise ValueError("trajectory positions must be finite 3-vectors")
        action = [position[axis] - previous[axis] for axis in range(3)]
        payload = _entity_hypotheses(
            rng, "payload", position, config, allow_dropout=True)
        calibrated_goal = _entity_hypotheses(
            rng, "goal", goal, config, allow_dropout=False)
        entities = [item for item in (payload, calibrated_goal) if item is not None]
        if config.include_environment_entities:
            state = environment_trace[index].get("entity_positions_m", {})
            if not isinstance(state, dict):
                raise ValueError(
                    "environment trace entity_positions_m must be an object")
            for entity_id, entity_position in sorted(state.items()):
                if entity_id not in declared_entities:
                    continue
                if index in blackout_by_entity.get(entity_id, frozenset()):
                    continue
                if rng.random() < config.environment_entity_dropout_probability:
                    continue
                hypothesis = _entity_hypotheses(
                    rng, str(entity_id), entity_position, config,
                    allow_dropout=True)
                if hypothesis is not None:
                    entities.append(hypothesis)
        samples.append({
            "sample_index": index,
            "timestamp_s": index * config.sample_period_s,
            "base_action": {"kind": "cartesian_delta", "values": action},
            "vision": {
                "frames": [],
                "entity_hypotheses": entities,
                "synchronized": True,
            },
            "proprioception": (
                None if proprioception_trace is None
                else dict(proprioception_trace[index])),
        })
        previous = position
    return {
        "schema": "precision_estimator_observation_sequence_v1",
        "case_id": case_id,
        "partition": case["partition"],
        "program_id": program["program_id"],
        "geometry_known_at_test": bool(
            program["generalization_contract"]["known_geometry_at_test"]),
        "samples": samples,
    }


def generate_observation_corpus(
    physics_root: Path,
    output_root: Path,
    *,
    config: ObservationGeneratorConfig,
) -> Path:
    """Generate and audit pose-hypothesis observations for a physics corpus."""

    config.validate()
    physics_root = Path(physics_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    index = _json(physics_root / "index.json")
    physics = _json(physics_root / "physics_manifest.json")
    if index.get("schema") != "precision_benchmark_index_v1":
        raise ValueError("unsupported benchmark index")
    if physics.get("schema") not in {
            "precision_physics_corpus_alpha_v1",
            "precision_physics_corpus_beta_v1",
            "precision_physics_corpus_gamma_v1",
            "precision_physics_corpus_epsilon_v1"}:
        raise ValueError("unsupported physics corpus")
    physical_by_id = {item["case_id"]: item for item in physics["cases"]}
    contact_rich = physics.get("schema") in {
        "precision_physics_corpus_beta_v1",
        "precision_physics_corpus_gamma_v1",
        "precision_physics_corpus_epsilon_v1",
    }
    joint_support = (
        physics.get("schema") in {
            "precision_physics_corpus_gamma_v1",
            "precision_physics_corpus_epsilon_v1"})
    physics_steps = int(physics.get("physics_steps_per_waypoint", 5))
    manifest_cases = []
    for case in index["cases"]:
        case_id = case["case_id"]
        physical = physical_by_id[case_id]
        program = _json(physics_root / case["program_path"])
        scene = _json(physics_root / physical["scene_path"])
        trajectory = _json(physics_root / physical["trajectory_path"])
        proprioception_trace = None
        environment_trace = None
        if contact_rich:
            from .point_state_baseline import _scene
            from .procedural_mujoco import (
                simulate_observable_environment_trace,
                simulate_payload_sensor_trace,
            )
            procedural_scene = _scene(scene, program)
            proprioception_trace = simulate_payload_sensor_trace(
                procedural_scene,
                physics_steps_per_waypoint=physics_steps)
            if config.include_environment_entities:
                environment_trace = simulate_observable_environment_trace(
                    procedural_scene,
                    physics_steps_per_waypoint=physics_steps)
        observation = build_observation_sequence(
            case=case, scene=scene, trajectory=trajectory,
            program=program, config=config,
            proprioception_trace=proprioception_trace,
            environment_trace=environment_trace)
        program_target = output_root / "programs" / f"{case_id}.json"
        scene_target = output_root / "scenes" / f"{case_id}.json"
        observation_target = output_root / "observations" / f"{case_id}.json"
        labels_target = output_root / "labels" / f"{case_id}.json"
        _write_json(program_target, program)
        _write_json(scene_target, scene)
        _write_json(observation_target, observation)
        # Preserve separation without reading or copying privileged contents:
        # the manifest points to the existing evaluation-only label artifact.
        labels_target.parent.mkdir(parents=True, exist_ok=True)
        labels_target.symlink_to(
            (physics_root / physical["privileged_labels_path"]).resolve())
        manifest_cases.append({
            "case_id": case_id,
            "partition": case["partition"],
            "program_path": str(program_target.relative_to(output_root)),
            "scene_path": str(scene_target.relative_to(output_root)),
            "observation_path": str(observation_target.relative_to(output_root)),
            "privileged_labels_path": str(labels_target.relative_to(output_root)),
        })
    manifest = {
        "schema": "precision_estimator_corpus_manifest_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generator_seed": config.seed,
        "observation_model": {
            "kind": (
                "synthetic_multientity_pose_with_progressive_contact_epsilon"
                if (physics.get("schema") ==
                    "precision_physics_corpus_epsilon_v1" and
                    config.include_environment_entities) else
                "synthetic_multientity_pose_with_joint_support_delta"
                if joint_support and config.include_environment_entities else
                "synthetic_pose_hypothesis_with_joint_support_gamma"
                if joint_support else
                "synthetic_pose_hypothesis_with_native_contact_wrench_beta"
                if contact_rich else "synthetic_pose_hypothesis_alpha"),
            "view_count": config.view_count,
            "translation_noise_std_m": config.translation_noise_std_m,
            "rotation_noise_std_rad": config.rotation_noise_std_rad,
            "view_dropout_probability": config.view_dropout_probability,
            "include_environment_entities": (
                config.include_environment_entities),
            "environment_entity_dropout_probability": (
                config.environment_entity_dropout_probability),
            "environment_entity_blackout_count": (
                config.environment_entity_blackout_count),
            "environment_entity_blackout_length_samples": (
                config.environment_entity_blackout_length_samples),
            "sample_period_s": config.sample_period_s,
            "native_contact_wrench": contact_rich,
        },
        "claim_scope": (
            "synthetic_pose_hypothesis_and_native_contact_wrench_smoke_only"
            if contact_rich else "synthetic_pose_hypothesis_smoke_only"),
        "passes_R2": False,
        "R2_missing": (
            [
                "raw_multiview_image_observation_model",
                "calibrated_robot_dynamics_and_force_torque_sensor_model",
                "contact_identity_observation_model",
                "trained_point_history_and_explicit_belief_estimators",
            ] if contact_rich else [
                "raw_multiview_image_observation_model",
                "robot_dynamics_and_proprioceptive_history",
                "contact_identity_observation_model",
                "trained_point_history_and_explicit_belief_estimators",
            ]),
        "cases": manifest_cases,
    }
    _write_json(output_root / "estimator_manifest.json", manifest)
    errors = audit_estimator_corpus(output_root)
    if errors:
        raise RuntimeError("generated estimator corpus failed audit: " + "; ".join(errors))
    return output_root / "estimator_manifest.json"
