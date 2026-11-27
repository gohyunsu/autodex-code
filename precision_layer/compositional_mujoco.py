"""MuJoCo binding for variable-size precision constraint programs.

This module is the physics bridge for structural-v3 programs.  Unlike the
legacy primitive diagnostic it does not collapse every environment to one
``boundary`` and one ``movable_neighbour``.  Entity IDs in predicate scopes
are compiled directly into MuJoCo bodies/geometries and evidence bindings.

The generated worlds remain primitive and uncalibrated.  They exercise the
complete declarative interface but are not an R1 benchmark by themselves.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from .audit import audit_cases
from .compositional_program_generator import (
    CONTACT_MODES,
    GENERATOR_REVISION as STRUCTURAL_GENERATOR_REVISION,
    CompositionalGeneratorConfig,
    generate_compositional_cases,
)
from .evaluator import evaluate_predicate
from .mujoco_adapter import (
    DisplacementBinding,
    FrameBinding,
    ManifoldBinding,
    MuJoCoEvidenceSpec,
    PairDistanceBinding,
    RelativeTransformBinding,
    extract_mujoco_evidence,
)
from .procedural_mujoco import Primitive, set_payload_pose
from .program import validate_program


PHYSICS_GENERATOR_REVISION = "compositional_mujoco_v4_sparse_contact_patches"
SIMULATOR_TIMESTEP_S = 0.002
CONTACT_PENETRATION_M = 0.0005
GENTLE_TOUCH_PENETRATION_M = 0.0001


@dataclass(frozen=True)
class EntityInstance:
    entity_id: str
    role: str
    geometry_kind: str
    geometry_size: Tuple[float, ...]
    position: Tuple[float, float, float]
    movable: bool


@dataclass(frozen=True)
class CompositionalPhysicsScene:
    case_id: str
    partition: str
    geometry_family: str
    layout_family: str
    base_policy_class: str
    payload_primitive: Primitive
    start_position: Tuple[float, float, float]
    goal_position: Tuple[float, float, float]
    environment_entities: Tuple[EntityInstance, ...]
    goal_contact_offset_m: float
    trajectory_positions: Tuple[Tuple[float, float, float], ...]
    trajectory_quaternions_wxyz: Tuple[Tuple[float, float, float, float], ...]
    program: Mapping[str, Any]


def _values(values: Iterable[float]) -> str:
    return " ".join(f"{float(value):.10g}" for value in values)


def _seed(case_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{case_id}:{seed}:compositional".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _family_index(value: str) -> int:
    try:
        return int(value.rsplit("_", 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"family must end in an integer: {value}") from error


def _payload_primitive(case: Mapping[str, Any], rng: np.random.Generator) -> Primitive:
    scale = float(rng.uniform(0.9, 1.1))
    index = _family_index(case["geometry_family"]) % 3
    if case["partition"] == "test":
        options = (
            Primitive("capsule", (0.015 * scale, 0.025 * scale)),
            Primitive("ellipsoid", (0.025 * scale, 0.014 * scale, 0.020 * scale)),
            Primitive("composite_cross", (0.027 * scale, 0.009 * scale, 0.018 * scale)),
        )
    else:
        options = (
            Primitive("sphere", (0.019 * scale,)),
            Primitive("box", (0.023 * scale, 0.016 * scale, 0.020 * scale)),
            Primitive("cylinder", (0.016 * scale, 0.024 * scale)),
        )
    primitive = options[index]
    primitive.validate()
    return primitive


def _minimum_tolerance(program: Mapping[str, Any]) -> float:
    return min(
        float(predicate["tolerance"]["value"])
        for stage in program["stages"]
        for predicate in stage["predicates"])


def _environment_instances(
    program: Mapping[str, Any],
    primitive: Primitive,
    layout_family: str,
) -> Tuple[EntityInstance, ...]:
    layout_phase = _family_index(layout_family) % 2
    boundaries = [
        entity for entity in program["entities"]
        if entity["entity_id"].startswith("boundary_")]
    movables = [
        entity for entity in program["entities"]
        if entity["entity_id"].startswith("movable_")]
    result: List[EntityInstance] = []
    payload_half_y = (
        max(primitive.size[0], primitive.size[1])
        if primitive.kind == "composite_cross" else primitive.half_extent_y)
    z = 0.12
    for index, entity in enumerate(boundaries):
        sign = 1.0 if (index + layout_phase) % 2 == 0 else -1.0
        half_size = (0.024 + 0.003 * (index % 2), 0.010, 0.050)
        x = 0.09 + 0.095 * index
        y = sign * (payload_half_y + half_size[1] + 0.004)
        result.append(EntityInstance(
            entity_id=entity["entity_id"], role=entity["role"],
            geometry_kind="box", geometry_size=half_size,
            position=(x, y, z), movable=False))
    for index, entity in enumerate(movables):
        sign = -1.0 if (index + layout_phase) % 2 == 0 else 1.0
        radius = 0.014 + 0.001 * (index % 2)
        x = 0.115 + 0.090 * index
        y = sign * (payload_half_y + radius + 0.006)
        result.append(EntityInstance(
            entity_id=entity["entity_id"], role=entity["role"],
            geometry_kind="cylinder", geometry_size=(radius, 0.035),
            position=(x, y, z), movable=True))
    return tuple(result)


def _axis_angle_quaternion(axis: Sequence[float], angle: float) -> Tuple[float, ...]:
    vector = np.asarray(axis, dtype=float)
    vector /= np.linalg.norm(vector)
    half = 0.5 * angle
    return tuple(map(float, np.concatenate((
        [math.cos(half)], vector * math.sin(half)))))


def _nominal_trajectory(
    start: np.ndarray,
    goal: np.ndarray,
    policy_class: str,
    tolerance_m: float,
    rng: np.random.Generator,
    count: int = 61,
) -> tuple[
    Tuple[Tuple[float, float, float], ...],
    Tuple[Tuple[float, float, float, float], ...],
]:
    phase = float(rng.uniform(-math.pi, math.pi))
    positions: List[Tuple[float, float, float]] = []
    quaternions: List[Tuple[float, float, float, float]] = []
    for index in range(count):
        fraction = index / (count - 1)
        position = (1.0 - fraction) * start + fraction * goal
        envelope = math.sin(math.pi * fraction)
        if policy_class == "model_based":
            lateral = 0.6 * tolerance_m * envelope
            angle = 0.04 * envelope
            axis = (0.0, 0.0, 1.0)
        elif policy_class == "imitation":
            lateral = tolerance_m * envelope * math.sin(
                3.0 * math.pi * fraction + phase)
            angle = 0.10 * envelope * math.sin(2.0 * math.pi * fraction)
            axis = (1.0, 0.0, 0.0)
        elif policy_class == "language_conditioned":
            lateral = 1.4 * tolerance_m * envelope * (
                1.0 if 0.25 <= fraction <= 0.75 else 0.0)
            angle = 0.16 * envelope
            axis = (0.0, 1.0, 0.0)
        else:
            raise ValueError(f"unsupported base policy class: {policy_class}")
        position[1] += lateral
        positions.append(tuple(map(float, position)))
        quaternions.append(_axis_angle_quaternion(axis, angle))
    return tuple(positions), tuple(quaternions)


def _add_contact_excursions(
    positions: Sequence[Sequence[float]],
    quaternions_wxyz: Sequence[Sequence[float]],
    program: Mapping[str, Any],
    primitive: Primitive,
    entities: Sequence[EntityInstance],
    *,
    goal: Sequence[float],
    goal_contact_offset_m: float,
    tolerance_m: float,
) -> tuple[
    Tuple[Tuple[float, float, float], ...],
    Tuple[Tuple[float, float, float, float], ...],
]:
    """Add physically distinct contact segments without a task label.

    A single grazing waypoint cannot distinguish contact onset, sustained
    sticking and sustained sliding.  Fixed counterparts therefore receive a
    short matched segment: approach into contact, an identical SE(3) dwell,
    then a tangential translation at the same normal penetration.  The
    resulting modes are consequences of the MuJoCo trajectory rather than a
    relabelled threshold.  Movable disturbance counterparts retain their
    push segment so that transfer remains represented.
    """

    result = np.asarray(positions, dtype=float).copy()
    orientations = np.asarray(quaternions_wxyz, dtype=float).copy()
    if result.ndim != 2 or result.shape[1] != 3:
        raise ValueError("positions must be an Nx3 sequence")
    if orientations.shape != (len(result), 4):
        raise ValueError("quaternions must be an Nx4 sequence")
    by_id = {entity.entity_id: entity for entity in entities}
    predicates = [
        predicate for stage in program["stages"]
        for predicate in stage["predicates"]]
    disturbance_ids = {
        predicate["entities"][0] for predicate in predicates
        if predicate["type"] == "disturbance_budget"}
    pair_counterparts = [
        predicate["entities"][1] for predicate in predicates
        if predicate["type"] in {
            "signed_clearance", "forbidden_contact", "required_contact"}
        and predicate["entities"][0] == "payload"]

    counterparts = [*pair_counterparts, *sorted(disturbance_ids)]
    for counterpart_id in dict.fromkeys(counterparts):
        if counterpart_id == "goal":
            goal_position = np.asarray(goal, dtype=float)
            # First satisfy pose equality without contact, then make the
            # successor's unsatisfied state visible.  The final three
            # samples then provide onset, sticking and tangential sliding
            # against the same fixed support while ending at the goal XY.
            result[-5] = goal_position
            result[-4] = goal_position
            contact = goal_position.copy()
            contact[2] -= goal_contact_offset_m + 0.0005
            result[-3] = contact
            result[-3, 0] -= 0.002
            result[-2] = result[-3]
            result[-1] = contact
            orientations[-5:] = np.asarray((1.0, 0.0, 0.0, 0.0))
            continue
        entity = by_id[counterpart_id]
        center = np.asarray(entity.position, dtype=float)
        waypoint = int(np.argmin(np.abs(result[:, 0] - center[0])))
        sign = 1.0 if center[1] >= 0.0 else -1.0
        if entity.geometry_kind == "box":
            counterpart_half_y = entity.geometry_size[1]
        else:
            counterpart_half_y = entity.geometry_size[0]
        payload_half_y = (
            max(primitive.size[0], primitive.size[1])
            if primitive.kind == "composite_cross" else primitive.half_extent_y)
        normal_penetration = (
            CONTACT_PENETRATION_M
            if counterpart_id in disturbance_ids or not entity.movable
            else GENTLE_TOUCH_PENETRATION_M)
        contact_y = sign * (
            abs(center[1]) - counterpart_half_y - payload_half_y +
            normal_penetration)
        if counterpart_id in disturbance_ids:
            push_distance = max(0.012, 5.0 * tolerance_m)
            contact_orientation = orientations[waypoint].copy()
            for offset in range(-2, 3):
                sample = max(0, min(len(result) - 1, waypoint + offset))
                fraction = (offset + 2) / 4.0
                result[sample, 0] = center[0]
                result[sample, 1] = (
                    contact_y + sign * push_distance * fraction)
                orientations[sample] = contact_orientation
        elif not entity.movable:
            # Use three non-overlapping samples so nearby movable-contact
            # excursions can still start at ``waypoint + 2``.  The first two
            # poses are identical, while the third moves tangentially along
            # the fixed surface.  This produces matched sticking and sliding
            # for the same geometry and contact identity.
            contact_orientation = orientations[waypoint].copy()
            for offset, tangent_x in ((-2, -0.002), (-1, -0.002), (0, 0.002)):
                sample = waypoint + offset
                if 0 <= sample < len(result):
                    result[sample, 0] = center[0] + tangent_x
                    result[sample, 1] = contact_y
                    orientations[sample] = contact_orientation
        else:
            for offset, weight in ((-1, 0.5), (0, 1.0), (1, 0.5)):
                sample = waypoint + offset
                if 0 <= sample < len(result):
                    result[sample, 1] = (
                        (1.0 - weight) * result[sample, 1] +
                        weight * contact_y)
    if any(predicate["type"] == "path_manifold" for predicate in predicates):
        result[len(result) // 2, 1] += 2.5 * tolerance_m
    return (
        tuple(tuple(map(float, row)) for row in result),
        tuple(tuple(map(float, row)) for row in orientations),
    )


def make_compositional_scene(
    case: Mapping[str, Any],
    *,
    seed: int = 0,
) -> CompositionalPhysicsScene:
    program = case["program"]
    validate_program(program)
    rng = np.random.default_rng(_seed(case["case_id"], seed))
    primitive = _payload_primitive(case, rng)
    start = np.asarray((0.0, 0.0, 0.12), dtype=float)
    goal = np.asarray((0.36, 0.0, 0.12), dtype=float)
    entities = _environment_instances(
        program, primitive, case["layout_family"])
    tolerance = _minimum_tolerance(program)
    goal_contact_required = any(
        predicate["type"] == "required_contact" and
        tuple(predicate["entities"]) == ("payload", "goal")
        for stage in program["stages"] for predicate in stage["predicates"])
    goal_contact_offset_m = (
        max(0.003, 2.0 * tolerance) if goal_contact_required else 0.0)
    positions, quaternions = _nominal_trajectory(
        start, goal, case["base_policy_class"],
        tolerance, rng)
    positions, quaternions = _add_contact_excursions(
        positions, quaternions, program, primitive, entities,
        goal=goal, goal_contact_offset_m=goal_contact_offset_m,
        tolerance_m=tolerance)
    return CompositionalPhysicsScene(
        case_id=case["case_id"], partition=case["partition"],
        geometry_family=case["geometry_family"],
        layout_family=case["layout_family"],
        base_policy_class=case["base_policy_class"],
        payload_primitive=primitive,
        start_position=tuple(start), goal_position=tuple(goal),
        environment_entities=entities,
        goal_contact_offset_m=goal_contact_offset_m,
        trajectory_positions=positions,
        trajectory_quaternions_wxyz=quaternions,
        program=program)


def _add_payload_geometry(body: ET.Element, primitive: Primitive) -> Tuple[str, ...]:
    common = {"density": "500", "friction": "0.8 0.02 0.001"}
    if primitive.kind != "composite_cross":
        ET.SubElement(
            body, "geom", name="payload_geom_00", type=primitive.kind,
            size=_values(primitive.size), **common)
        return ("payload_geom_00",)
    half_x, half_y, half_z = primitive.size
    ET.SubElement(
        body, "geom", name="payload_geom_00", type="box",
        size=_values((half_x, half_y, half_z)), **common)
    ET.SubElement(
        body, "geom", name="payload_geom_01", type="box",
        size=_values((half_y, half_x, half_z)), **common)
    return ("payload_geom_00", "payload_geom_01")


def build_compositional_model(scene: CompositionalPhysicsScene):
    """Compile all program-scoped entities and evidence bindings."""

    try:
        import mujoco
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("MuJoCo is required") from error

    root = ET.Element("mujoco", model=scene.case_id)
    ET.SubElement(
        root, "option", timestep=str(SIMULATOR_TIMESTEP_S), gravity="0 0 0")
    world = ET.SubElement(root, "worldbody")
    payload = ET.SubElement(
        world, "body", name="payload", pos=_values(scene.start_position))
    ET.SubElement(payload, "freejoint", name="payload_freejoint")
    payload_geoms = _add_payload_geometry(payload, scene.payload_primitive)
    ET.SubElement(payload, "site", name="payload_frame", size="0.002")

    goal = ET.SubElement(
        world, "body", name="goal", pos=_values(scene.goal_position))
    support_half_z = 0.008
    ET.SubElement(
        goal, "geom", name="goal_geom", type="box",
        pos=_values((
            0.0, 0.0,
            -scene.payload_primitive.half_extent_z - support_half_z -
            scene.goal_contact_offset_m)),
        size=_values((0.050, 0.050, support_half_z)),
        contype=("1" if scene.goal_contact_offset_m > 0.0 else "0"),
        conaffinity=("1" if scene.goal_contact_offset_m > 0.0 else "0"),
        friction="0.8 0.02 0.001")
    ET.SubElement(goal, "site", name="goal_frame", size="0.002")

    entity_geoms: Dict[str, Tuple[str, ...]] = {"goal": ("goal_geom",)}
    entity_frames: Dict[str, str] = {"goal": "goal_frame"}
    entity_references: Dict[str, Tuple[float, float, float]] = {}
    for entity in scene.environment_entities:
        geom_name = f"{entity.entity_id}_geom"
        site_name = f"{entity.entity_id}_frame"
        if entity.movable:
            body = ET.SubElement(
                world, "body", name=entity.entity_id,
                pos=_values(entity.position))
            ET.SubElement(body, "freejoint", name=f"{entity.entity_id}_joint")
            ET.SubElement(
                body, "geom", name=geom_name, type=entity.geometry_kind,
                size=_values(entity.geometry_size), density="450",
                friction="0.8 0.02 0.001")
            ET.SubElement(body, "site", name=site_name, size="0.002")
            entity_frames[entity.entity_id] = site_name
            entity_references[entity.entity_id] = entity.position
        else:
            ET.SubElement(
                world, "geom", name=geom_name, type=entity.geometry_kind,
                pos=_values(entity.position), size=_values(entity.geometry_size),
                friction="0.8 0.02 0.001")
        entity_geoms[entity.entity_id] = (geom_name,)

    relative: Dict[tuple[str, ...], RelativeTransformBinding] = {}
    pairs: Dict[tuple[str, ...], PairDistanceBinding] = {}
    displacements: Dict[tuple[str, ...], DisplacementBinding] = {}
    manifolds: Dict[tuple[str, ...], ManifoldBinding] = {}
    direction = tuple(
        np.asarray(scene.goal_position) - np.asarray(scene.start_position))
    for stage in scene.program["stages"]:
        for predicate in stage["predicates"]:
            scope = tuple(predicate["entities"])
            predicate_type = predicate["type"]
            if predicate_type == "pose_equality":
                relative[scope] = RelativeTransformBinding(
                    FrameBinding("site", "payload_frame"),
                    FrameBinding("site", entity_frames[scope[1]]))
            elif predicate_type in {
                    "signed_clearance", "forbidden_contact",
                    "required_contact"}:
                pairs[scope] = PairDistanceBinding(
                    payload_geoms, entity_geoms[scope[1]])
            elif predicate_type == "disturbance_budget":
                entity_id = scope[0]
                displacements[scope] = DisplacementBinding(
                    FrameBinding("site", entity_frames[entity_id]),
                    entity_references[entity_id])
            elif predicate_type == "path_manifold":
                manifolds[scope] = ManifoldBinding(
                    FrameBinding("site", "payload_frame"), "line",
                    scene.start_position, direction)
            else:  # validation should reject this before compilation
                raise ValueError(f"unsupported predicate: {predicate_type}")
    specification = MuJoCoEvidenceSpec(
        relative_transforms=relative, pair_distances=pairs,
        displacements=displacements, manifolds=manifolds)
    model = mujoco.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode"))
    return model, specification, entity_geoms, entity_frames


def _payload_contact_measurement(
    model,
    data,
    geom_to_entity: Mapping[int, str],
) -> dict:
    import mujoco

    payload_body = model.body("payload").id
    force_by_entity: Dict[str, float] = defaultdict(float)
    events_by_entity: Counter[str] = Counter()
    patch_events: Dict[str, List[dict]] = defaultdict(list)
    total_force = np.zeros(3, dtype=float)
    total_torque = np.zeros(3, dtype=float)
    payload_center = np.asarray(data.xpos[payload_body], dtype=float)
    payload_rotation = np.asarray(
        data.xmat[payload_body], dtype=float).reshape(3, 3)
    for index in range(data.ncon):
        contact = data.contact[index]
        first_payload = int(model.geom_bodyid[contact.geom1]) == payload_body
        second_payload = int(model.geom_bodyid[contact.geom2]) == payload_body
        if not (first_payload or second_payload):
            continue
        local = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(model, data, index, local)
        rotation = np.asarray(contact.frame, dtype=float).reshape(3, 3).T
        sign = 1.0 if second_payload else -1.0
        force = sign * (rotation @ local[:3])
        torque = sign * (rotation @ local[3:])
        position = np.asarray(contact.pos, dtype=float)
        moment_about_payload = torque + np.cross(
            position - payload_center, force)
        total_force += force
        total_torque += moment_about_payload
        counterpart = int(contact.geom1 if second_payload else contact.geom2)
        entity_id = geom_to_entity.get(counterpart, "other")
        counterpart_position = np.asarray(
            data.geom_xpos[counterpart], dtype=float)
        counterpart_rotation = np.asarray(
            data.geom_xmat[counterpart], dtype=float).reshape(3, 3)
        normal_on_payload = sign * rotation[:, 0]
        normal_norm = float(np.linalg.norm(normal_on_payload))
        if normal_norm <= np.finfo(float).eps:
            raise RuntimeError("MuJoCo contact frame has a zero normal")
        normal_on_payload /= normal_norm
        patch_events[entity_id].append({
            "position_world_m": position,
            "payload_local_position_m": (
                payload_rotation.T @ (position - payload_center)),
            "counterpart_local_position_m": (
                counterpart_rotation.T @ (
                    position - counterpart_position)),
            "normal_on_payload_world": normal_on_payload,
            "signed_gap_m": float(contact.dist),
            "force_on_payload_world_n": force,
            "torque_about_payload_center_world_nm": moment_about_payload,
        })
        force_by_entity[entity_id] += float(np.linalg.norm(force))
        events_by_entity[entity_id] += 1
    candidates = sorted(
        events_by_entity,
        key=lambda item: (-force_by_entity[item], -events_by_entity[item], item))
    patches = []
    for entity_id in sorted(patch_events):
        events = patch_events[entity_id]
        forces = np.asarray([
            event["force_on_payload_world_n"] for event in events])
        weights = np.linalg.norm(forces, axis=1)
        if float(weights.sum()) <= np.finfo(float).eps:
            weights = np.ones(len(events), dtype=float)
        weights /= weights.sum()
        world_positions = np.asarray([
            event["position_world_m"] for event in events])
        payload_positions = np.asarray([
            event["payload_local_position_m"] for event in events])
        counterpart_positions = np.asarray([
            event["counterpart_local_position_m"] for event in events])
        normals = np.asarray([
            event["normal_on_payload_world"] for event in events])
        world_centroid = weights @ world_positions
        payload_centroid = weights @ payload_positions
        counterpart_centroid = weights @ counterpart_positions
        centered = payload_positions - payload_centroid
        covariance = np.einsum(
            "n,ni,nj->ij", weights, centered, centered)
        normal = weights @ normals
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= np.finfo(float).eps:
            # Opposing normals are a real multi-patch configuration.  Keep
            # the strongest event normal rather than inventing a zero axis;
            # covariance and event count still expose the ambiguity.
            normal = normals[int(np.argmax(np.linalg.norm(forces, axis=1)))]
        else:
            normal /= normal_norm
        gaps = np.asarray([
            event["signed_gap_m"] for event in events], dtype=float)
        patches.append({
            "counterpart_entity_id": entity_id,
            "event_count": len(events),
            "centroid_world_m": list(map(float, world_centroid)),
            "payload_local_centroid_m": list(map(float, payload_centroid)),
            "counterpart_local_centroid_m": list(map(
                float, counterpart_centroid)),
            "payload_local_covariance_m2": covariance.tolist(),
            "normal_on_payload_world": list(map(float, normal)),
            "minimum_signed_gap_m": float(gaps.min()),
            "force_weighted_signed_gap_m": float(weights @ gaps),
            "integrated_force_on_payload_world_n": list(map(
                float, forces.sum(axis=0))),
            "integrated_torque_about_payload_center_world_nm": list(map(
                float, np.sum([
                    event["torque_about_payload_center_world_nm"]
                    for event in events], axis=0))),
        })
    return {
        "identity": candidates[0] if candidates else "none",
        "wrench": list(map(float, np.concatenate((total_force, total_torque)))),
        "force_sum_by_entity": dict(sorted(force_by_entity.items())),
        "event_count_by_entity": dict(sorted(events_by_entity.items())),
        "patches": patches,
    }


def _predicate_activity(
    program: Mapping[str, Any],
    margins: Mapping[str, Any],
    completed_stages: set[str],
    satisfied_once: set[str],
) -> tuple[set[str], Dict[str, bool]]:
    predicate_active = {
        predicate["predicate_id"]: False
        for stage in program["stages"] for predicate in stage["predicates"]}
    active_stages: set[str] = set()
    changed = True
    while changed:
        changed = False
        for stage in program["stages"]:
            stage_id = stage["stage_id"]
            if stage_id in completed_stages:
                continue
            if not set(stage.get("predecessors", ())) <= completed_stages:
                continue
            active_stages.add(stage_id)
            for predicate in stage["predicates"]:
                predicate_id = predicate["predicate_id"]
                activation = predicate.get("activation") or {"mode": "stage_active"}
                mode = activation.get("mode", "stage_active")
                active = mode != "belief_event"
                if mode == "after_predicate":
                    active = set(activation.get("depends_on", ())) <= satisfied_once
                if active:
                    predicate_active[predicate_id] = True
                    if margins[predicate_id].satisfied and predicate_id not in satisfied_once:
                        satisfied_once.add(predicate_id)
                        changed = True
            if all(predicate_active[item] and margins[item].satisfied
                   for item in stage["terminal_success"]):
                completed_stages.add(stage_id)
                changed = True
    return active_stages, predicate_active


def evaluate_compositional_scene(
    scene: CompositionalPhysicsScene,
    *,
    physics_steps_per_waypoint: int = 5,
) -> List[dict]:
    """Return privileged metric/contact evidence for every waypoint."""

    if type(physics_steps_per_waypoint) is not int or physics_steps_per_waypoint < 1:
        raise ValueError("physics_steps_per_waypoint must be positive")
    import mujoco

    model, specification, entity_geoms, entity_frames = (
        build_compositional_model(scene))
    data = mujoco.MjData(model)
    geom_to_entity = {
        model.geom(name).id: entity_id
        for entity_id, names in entity_geoms.items() for name in names}
    predicate_records = [
        (stage["stage_id"], predicate)
        for stage in scene.program["stages"]
        for predicate in stage["predicates"]]
    predicate_stage = {
        predicate["predicate_id"]: stage_id
        for stage_id, predicate in predicate_records}
    movable_sites = {
        entity.entity_id: model.site(entity_frames[entity.entity_id]).id
        for entity in scene.environment_entities if entity.movable}
    completed_stages: set[str] = set()
    satisfied_once: set[str] = set()
    labels: List[dict] = []
    for index, (position, quaternion) in enumerate(zip(
            scene.trajectory_positions, scene.trajectory_quaternions_wxyz)):
        set_payload_pose(model, data, position, quaternion)
        mujoco.mj_forward(model, data)
        contacts = [_payload_contact_measurement(model, data, geom_to_entity)]
        for _ in range(physics_steps_per_waypoint):
            mujoco.mj_step(model, data)
            contacts.append(_payload_contact_measurement(
                model, data, geom_to_entity))
        evidence = extract_mujoco_evidence(model, data, specification)
        margins = {
            predicate["predicate_id"]: evaluate_predicate(predicate, evidence)
            for _, predicate in predicate_records}
        active_stages, predicate_active = _predicate_activity(
            scene.program, margins, completed_stages, satisfied_once)
        strongest_contact = max(
            contacts,
            key=lambda item: float(np.linalg.norm(item["wrench"][:3])))
        labels.append({
            "waypoint_index": index,
            "sim_time_s": float(data.time),
            "payload_position_m": list(map(float, position)),
            "payload_quaternion_wxyz": list(map(float, quaternion)),
            "active_stage_ids": sorted(active_stages),
            "completed_stage_ids": sorted(completed_stages),
            "native_contact": strongest_contact,
            "environment_entity_positions_m": {
                entity_id: list(map(float, data.site_xpos[site_id]))
                for entity_id, site_id in movable_sites.items()},
            "margins": {
                predicate_id: {
                    "stage_id": predicate_stage[predicate_id],
                    "active": predicate_active[predicate_id],
                    "signed_margin_m": result.signed_margin,
                    "normalized_margin": result.normalized_margin,
                    "satisfied": result.satisfied,
                }
                for predicate_id, result in margins.items()},
        })
    return labels


def compositional_scene_from_mapping(
    value: Mapping[str, Any],
    program: Mapping[str, Any],
) -> CompositionalPhysicsScene:
    """Reconstruct a scene from its JSON representation."""

    primitive_value = value["payload_primitive"]
    primitive = Primitive(
        str(primitive_value["kind"]),
        tuple(map(float, primitive_value["size"])))
    entities = tuple(EntityInstance(
        entity_id=str(item["entity_id"]), role=str(item["role"]),
        geometry_kind=str(item["geometry_kind"]),
        geometry_size=tuple(map(float, item["geometry_size"])),
        position=tuple(map(float, item["position"])),
        movable=bool(item["movable"]))
        for item in value["environment_entities"])
    scene = CompositionalPhysicsScene(
        case_id=str(value["case_id"]), partition=str(value["partition"]),
        geometry_family=str(value["geometry_family"]),
        layout_family=str(value["layout_family"]),
        base_policy_class=str(value["base_policy_class"]),
        payload_primitive=primitive,
        start_position=tuple(map(float, value["start_position"])),
        goal_position=tuple(map(float, value["goal_position"])),
        environment_entities=entities,
        goal_contact_offset_m=float(value["goal_contact_offset_m"]),
        trajectory_positions=tuple(
            tuple(map(float, row)) for row in value["trajectory_positions"]),
        trajectory_quaternions_wxyz=tuple(
            tuple(map(float, row))
            for row in value["trajectory_quaternions_wxyz"]),
        program=program)
    validate_program(scene.program)
    return scene


def _matrix_quaternion_wxyz(mujoco_module, matrix: Sequence[float]) -> list[float]:
    quaternion = np.empty(4, dtype=float)
    mujoco_module.mju_mat2Quat(quaternion, np.asarray(matrix, dtype=float))
    if quaternion[0] < 0.0:
        quaternion *= -1.0
    return list(map(float, quaternion))


def _quaternion_multiply(first: Sequence[float], second: Sequence[float]) -> np.ndarray:
    w1, x1, y1, z1 = map(float, first)
    w2, x2, y2, z2 = map(float, second)
    return np.asarray((
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ), dtype=float)


def _quaternion_rotation_vector(quaternion: Sequence[float]) -> np.ndarray:
    value = np.asarray(quaternion, dtype=float)
    value /= np.linalg.norm(value)
    if value[0] < 0.0:
        value *= -1.0
    sine = float(np.linalg.norm(value[1:]))
    if sine <= 1e-12:
        return np.zeros(3, dtype=float)
    angle = 2.0 * math.atan2(sine, float(value[0]))
    return value[1:] * (angle / sine)


def simulate_compositional_observation_traces(
    scene: CompositionalPhysicsScene,
    *,
    physics_steps_per_waypoint: int = 5,
) -> tuple[List[dict], List[dict]]:
    """Generate deployment-visible generalized state and entity poses.

    The returned traces contain no predicate margins, activation, contact
    counterpart or interaction-mode label.  They are synthetic sensor inputs,
    not privileged evaluation records.
    """

    if (type(physics_steps_per_waypoint) is not int or
            physics_steps_per_waypoint < 1):
        raise ValueError("physics_steps_per_waypoint must be positive")
    import mujoco

    model, _, entity_geoms, entity_frames = build_compositional_model(scene)
    data = mujoco.MjData(model)
    geom_to_entity = {
        model.geom(name).id: entity_id
        for entity_id, names in entity_geoms.items() for name in names}
    payload_site = model.site("payload_frame").id
    goal_site = model.site("goal_frame").id
    sample_period = physics_steps_per_waypoint * float(model.opt.timestep)
    previous_generalized = None
    proprioception: List[dict] = []
    entity_poses: List[dict] = []
    for commanded_position, commanded_quaternion in zip(
            scene.trajectory_positions, scene.trajectory_quaternions_wxyz):
        set_payload_pose(
            model, data, commanded_position, commanded_quaternion)
        mujoco.mj_forward(model, data)
        measurements = [_payload_contact_measurement(
            model, data, geom_to_entity)]
        for _ in range(physics_steps_per_waypoint):
            mujoco.mj_step(model, data)
            measurements.append(_payload_contact_measurement(
                model, data, geom_to_entity))
        strongest = max(
            measurements,
            key=lambda item: float(np.linalg.norm(item["wrench"][:3])))

        payload_position = np.asarray(data.site_xpos[payload_site], dtype=float)
        payload_quaternion = _matrix_quaternion_wxyz(
            mujoco, data.site_xmat[payload_site])
        payload_rotation = _quaternion_rotation_vector(payload_quaternion)
        generalized = np.concatenate((payload_position, payload_rotation))
        velocity = (
            np.zeros(6, dtype=float) if previous_generalized is None else
            (generalized - previous_generalized) / sample_period)
        commanded_inverse = np.asarray(commanded_quaternion, dtype=float)
        commanded_inverse[1:] *= -1.0
        rotation_error = _quaternion_rotation_vector(_quaternion_multiply(
            payload_quaternion, commanded_inverse))
        proprioception.append({
            "q": list(map(float, generalized)),
            "dq": list(map(float, velocity)),
            "q_representation": "payload_position_m_rotation_vector_rad",
            "dq_representation": "payload_linear_mps_angular_radps",
            "tracking_error": list(map(float, np.concatenate((
                payload_position - np.asarray(commanded_position, dtype=float),
                rotation_error)))),
            "joint_torque": None,
            "wrench": strongest["wrench"],
            "wrench_frame": "world",
        })
        previous_generalized = generalized

        poses = {
            "payload": {
                "translation_m": list(map(float, payload_position)),
                "quaternion_wxyz": payload_quaternion,
            },
            "goal": {
                "translation_m": list(map(
                    float, data.site_xpos[goal_site])),
                "quaternion_wxyz": _matrix_quaternion_wxyz(
                    mujoco, data.site_xmat[goal_site]),
            },
        }
        for entity in scene.environment_entities:
            if entity.movable:
                site = model.site(entity_frames[entity.entity_id]).id
                position = data.site_xpos[site]
                matrix = data.site_xmat[site]
            else:
                geom = model.geom(entity_geoms[entity.entity_id][0]).id
                position = data.geom_xpos[geom]
                matrix = data.geom_xmat[geom]
            poses[entity.entity_id] = {
                "translation_m": list(map(float, position)),
                "quaternion_wxyz": _matrix_quaternion_wxyz(mujoco, matrix),
            }
        entity_poses.append({"entity_poses": poses})
    return proprioception, entity_poses


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")


def write_compositional_physics_corpus(
    output_dir: Path,
    config: CompositionalGeneratorConfig,
    *,
    physics_steps_per_waypoint: int = 5,
) -> Path:
    """Write programs, variable worlds, SE(3) trajectories and labels."""

    import mujoco

    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    directories = {
        name: output / name for name in (
            "programs", "scenes", "worlds", "trajectories", "labels")}
    for directory in directories.values():
        directory.mkdir()
    created_at = datetime.now(timezone.utc).isoformat()
    cases = generate_compositional_cases(config, created_at=created_at)
    violations = audit_cases(cases)
    if violations:
        raise RuntimeError(f"split leakage audit failed: {violations}")

    index_cases = []
    physics_cases = []
    total_native_contacts = Counter()
    predicate_support: Dict[str, Dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {
            "predicate_instances": 0,
            "active_satisfied_waypoints": 0,
            "active_violated_waypoints": 0,
            "cases_with_satisfied": set(),
            "cases_with_violation": set(),
        }))
    for case in cases:
        case_id = case["case_id"]
        scene = make_compositional_scene(case, seed=config.seed)
        model, _, _, _ = build_compositional_model(scene)
        labels = evaluate_compositional_scene(
            scene, physics_steps_per_waypoint=physics_steps_per_waypoint)
        paths = {
            "program": directories["programs"] / f"{case_id}.json",
            "scene": directories["scenes"] / f"{case_id}.json",
            "world": directories["worlds"] / f"{case_id}.xml",
            "trajectory": directories["trajectories"] / f"{case_id}.json",
            "labels": directories["labels"] / f"{case_id}.json",
        }
        _write_json(paths["program"], case["program"])
        scene_payload = asdict(scene)
        scene_payload.pop("program")
        _write_json(paths["scene"], scene_payload)
        mujoco.mj_saveLastXML(str(paths["world"]), model)
        _write_json(paths["trajectory"], {
            "case_id": case_id,
            "base_policy_class": case["base_policy_class"],
            "positions_m": scene.trajectory_positions,
            "quaternions_wxyz": scene.trajectory_quaternions_wxyz,
        })
        _write_json(paths["labels"], {
            "case_id": case_id,
            "privileged_evaluation_only": True,
            "waypoints": labels,
        })
        total_native_contacts.update(
            row["native_contact"]["identity"] for row in labels)
        predicate_types = {
            predicate["predicate_id"]: predicate["type"]
            for stage in case["program"]["stages"]
            for predicate in stage["predicates"]}
        for predicate_type in predicate_types.values():
            predicate_support[case["partition"]][predicate_type][
                "predicate_instances"] += 1
        for row in labels:
            for predicate_id, margin in row["margins"].items():
                if not margin["active"]:
                    continue
                record = predicate_support[case["partition"]][
                    predicate_types[predicate_id]]
                if margin["satisfied"]:
                    record["active_satisfied_waypoints"] += 1
                    record["cases_with_satisfied"].add(case_id)
                else:
                    record["active_violated_waypoints"] += 1
                    record["cases_with_violation"].add(case_id)
        index_cases.append({
            key: case[key] for key in (
                "case_id", "partition", "geometry_family",
                "layout_family", "base_policy_class")
        } | {"program_path": str(paths["program"].relative_to(output))})
        physics_cases.append({
            "case_id": case_id,
            "scene_path": str(paths["scene"].relative_to(output)),
            "world_path": str(paths["world"].relative_to(output)),
            "trajectory_path": str(paths["trajectory"].relative_to(output)),
            "privileged_labels_path": str(
                paths["labels"].relative_to(output)),
        })
    _write_json(output / "index.json", {
        "schema": "precision_benchmark_index_v1", "cases": index_cases})
    manifest = output / "physics_manifest.json"
    serialized_support = {
        partition: {
            predicate_type: {
                key: (
                    len(value) if isinstance(value, set) else value)
                for key, value in record.items()
            }
            for predicate_type, record in sorted(records.items())
        }
        for partition, records in sorted(predicate_support.items())
    }
    _write_json(manifest, {
        "schema": "precision_compositional_physics_corpus_v1",
        "created_at": created_at,
        "structural_generator_revision": STRUCTURAL_GENERATOR_REVISION,
        "physics_generator_revision": PHYSICS_GENERATOR_REVISION,
        "generator_seed": config.seed,
        "physics_steps_per_waypoint": physics_steps_per_waypoint,
        "simulator_timestep_s": SIMULATOR_TIMESTEP_S,
        "sample_period_s": (
            physics_steps_per_waypoint * SIMULATOR_TIMESTEP_S),
        "case_count": len(cases),
        "contact_mode_vocabulary": CONTACT_MODES,
        "variable_entity_physics_binding_complete": True,
        "split_leakage_audit_passed": True,
        "native_contact_waypoint_counts": dict(sorted(
            total_native_contacts.items())),
        "predicate_support_audit": serialized_support,
        "task_or_archetype_label_emitted": False,
        "interaction_trajectory_contract": {
            "fixed_contact_segment": [
                "onset", "sustained_sticking", "sustained_tangential_sliding"],
            "movable_disturbance_segment": "normal_push_with_transfer",
            "movable_forbidden_contact_segment": (
                "shallow_touch_without_intended_transfer"),
            "normal_penetration_m": {
                "fixed_or_transfer": CONTACT_PENETRATION_M,
                "gentle_movable_touch": GENTLE_TOUCH_PENETRATION_M,
            },
            "mode_labels_derived_from_privileged_physics": True,
            "privileged_sparse_contact_patch_state": {
                "frame_contract": (
                    "world normal plus payload/counterpart local centroids"),
                "aggregation": "force-weighted MuJoCo contact events per entity",
                "deployment_visible": False,
                "pointwise_force_claim": False,
            },
        },
        "passes_R1": False,
        "R1_missing": [
            "validated_mesh_geometry_generators",
            "calibrated_observation_and_dynamics_models",
            "validated_balanced_interaction_mode_support_audit",
            "independent_upstream_policy_implementations",
            "real_synchronized_cross_manifestation_sequences",
        ],
        "cases": physics_cases,
    })
    return manifest
