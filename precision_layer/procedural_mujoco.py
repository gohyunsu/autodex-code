"""Procedural MuJoCo worlds for task-agnostic precision-margin evidence.

This is an R1-alpha generator.  It converts structural benchmark cases into
primitive-geometry worlds and corrupted nominal Cartesian trajectories.  The
generator dispatches only on declared geometry/layout families and predicate
composition; it never consumes a human task name.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np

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
from .program import validate_program


@dataclass(frozen=True)
class Primitive:
    kind: str
    size: Tuple[float, ...]

    def validate(self) -> None:
        expected = {
            "sphere": 1,
            "box": 3,
            "cylinder": 2,
            "capsule": 2,
            "ellipsoid": 3,
            "composite_cross": 3,
        }
        if self.kind not in expected:
            raise ValueError(f"unsupported primitive: {self.kind}")
        if len(self.size) != expected[self.kind]:
            raise ValueError(f"{self.kind} requires {expected[self.kind]} size values")
        if not all(math.isfinite(value) and value > 0 for value in self.size):
            raise ValueError("primitive sizes must be finite and positive")

    @property
    def half_extent_y(self) -> float:
        if self.kind in {"sphere", "capsule"}:
            return self.size[0]
        if self.kind == "cylinder":
            return self.size[0]
        return self.size[1]

    @property
    def half_extent_z(self) -> float:
        if self.kind == "sphere":
            return self.size[0]
        if self.kind == "capsule":
            return self.size[0] + self.size[1]
        if self.kind == "cylinder":
            return self.size[1]
        return self.size[2]


@dataclass(frozen=True)
class ProceduralScene:
    case_id: str
    partition: str
    geometry_family: str
    layout_family: str
    base_policy_class: str
    primitive: Primitive
    start_position: Tuple[float, float, float]
    goal_position: Tuple[float, float, float]
    boundary_boxes: Tuple[Tuple[Tuple[float, float, float], Tuple[float, float, float]], ...]
    movable_neighbour_position: Tuple[float, float, float] | None
    trajectory_positions: Tuple[Tuple[float, float, float], ...]
    program: Mapping
    contact_role: str = "none"
    contact_profile: str = "alpha"
    contact_alignment_offset_m: float = 0.0
    contact_penetration_m: float = 0.0005
    movable_contact_dwell_steps: int = 7
    movable_contact_push_steps: int = 0
    movable_contact_push_distance_m: float = 0.0


def _index(family: str) -> int:
    try:
        return int(family.rsplit("_", 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"family must end in an integer: {family}") from error


def _seed(case_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{case_id}:{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _primitive(partition: str, family: str, rng: np.random.Generator) -> Primitive:
    scale = float(rng.uniform(0.9, 1.1))
    index = _index(family) % 3
    if partition == "test":
        choices = (
            Primitive("capsule", (0.018 * scale, 0.025 * scale)),
            Primitive("ellipsoid", (0.025 * scale, 0.017 * scale, 0.022 * scale)),
            Primitive("composite_cross", (0.028 * scale, 0.010 * scale, 0.018 * scale)),
        )
    else:
        choices = (
            Primitive("sphere", (0.022 * scale,)),
            Primitive("box", (0.024 * scale, 0.018 * scale, 0.020 * scale)),
            Primitive("cylinder", (0.018 * scale, 0.024 * scale)),
        )
    primitive = choices[index]
    primitive.validate()
    return primitive


def _minimum_tolerance(program: Mapping) -> float:
    values = [
        float(predicate["tolerance"]["value"])
        for stage in program["stages"]
        for predicate in stage["predicates"]
        if predicate.get("tolerance") is not None
    ]
    return min(values)


def _layout(
    partition: str,
    family: str,
    primitive: Primitive,
    tolerance_m: float,
    z: float,
) -> tuple[
    Tuple[Tuple[Tuple[float, float, float], Tuple[float, float, float]], ...],
    Tuple[float, float, float] | None,
]:
    clearance = max(0.002, 2.0 * tolerance_m)
    half_gap = primitive.half_extent_y + clearance
    index = _index(family) % 2
    if partition == "test":
        if index == 0:
            # A staggered aperture is not produced by development layouts.
            boxes = (
                ((0.12, half_gap + 0.012, z), (0.035, 0.012, 0.055)),
                ((0.20, -half_gap - 0.012, z), (0.035, 0.012, 0.055)),
                ((0.28, half_gap + 0.012, z), (0.035, 0.012, 0.055)),
            )
            neighbour = (0.235, -half_gap - 0.018, z)
        else:
            # A dense alternating layout with a movable neighbour.
            boxes = (
                ((0.13, half_gap + 0.010, z), (0.025, 0.010, 0.055)),
                ((0.22, -half_gap - 0.010, z), (0.025, 0.010, 0.055)),
                ((0.31, half_gap + 0.010, z), (0.025, 0.010, 0.055)),
            )
            neighbour = (0.27, -half_gap - 0.016, z)
    elif index == 0:
        boxes = (
            ((0.18, half_gap + 0.015, z), (0.18, 0.015, 0.055)),
            ((0.18, -half_gap - 0.015, z), (0.18, 0.015, 0.055)),
        )
        neighbour = (0.24, half_gap + 0.035, z)
    else:
        boxes = (
            ((0.18, half_gap + 0.020, z), (0.040, 0.020, 0.055)),
        )
        neighbour = (0.23, -half_gap - 0.020, z)
    return boxes, neighbour


def _trajectory(
    start: np.ndarray,
    goal: np.ndarray,
    policy_class: str,
    tolerance_m: float,
    rng: np.random.Generator,
    count: int = 41,
) -> Tuple[Tuple[float, float, float], ...]:
    positions: List[Tuple[float, float, float]] = []
    phase = float(rng.uniform(-math.pi, math.pi))
    for step in range(count):
        fraction = step / (count - 1)
        position = (1.0 - fraction) * start + fraction * goal
        if policy_class == "model_based":
            lateral = 0.75 * tolerance_m * math.sin(math.pi * fraction)
        elif policy_class == "imitation":
            # Corrupt the interior of a nominal trajectory while preserving
            # its declared start and goal endpoints.
            lateral = tolerance_m * math.sin(math.pi * fraction) * (
                0.8 * math.sin(2.0 * math.pi * fraction + phase)
                + 0.35 * math.sin(5.0 * math.pi * fraction))
        else:
            # Held-out policy class: piecewise local bias, not a new task.
            lateral = 1.5 * tolerance_m * (
                1.0 if 0.25 <= fraction <= 0.75 else 0.0)
        position[1] += lateral
        positions.append(tuple(float(value) for value in position))
    return tuple(positions)


def _contact_role(case_id: str) -> str:
    """Balance observable interaction roles independently in every split."""

    return ("goal", "boundary", "movable_neighbour")[_index(case_id) % 3]


def _contact_role_for_program(program: Mapping) -> str:
    """Choose an evidence-producing counterpart from constraint semantics."""

    predicate_types = {
        predicate["type"]
        for stage in program["stages"]
        for predicate in stage["predicates"]}
    if "disturbance_budget" in predicate_types:
        return "movable_neighbour"
    if "required_contact" in predicate_types:
        return "goal"
    return "boundary"


def _tolerances_for_type(program: Mapping, predicate_type: str) -> list[float]:
    return [
        float(predicate["tolerance"]["value"])
        for stage in program["stages"]
        for predicate in stage["predicates"]
        if predicate["type"] == predicate_type]


def _separate_neighbour_from_boundaries(
    neighbour: Tuple[float, float, float] | None,
    boundary_boxes: Sequence[
        Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
) -> Tuple[float, float, float] | None:
    """Remove beta's unintended initial neighbour-boundary overlap."""

    if neighbour is None:
        return None
    radius = 0.018
    free_gap = 0.003
    position = np.asarray(neighbour, dtype=float)
    sign = 1.0 if position[1] >= 0.0 else -1.0
    required_absolute_y = abs(float(position[1]))
    for center_values, size_values in boundary_boxes:
        center = np.asarray(center_values, dtype=float)
        size = np.asarray(size_values, dtype=float)
        if abs(position[0] - center[0]) > radius + size[0]:
            continue
        if sign * center[1] <= 0.0:
            continue
        outward_face = sign * center[1] + size[1]
        required_absolute_y = max(
            required_absolute_y, outward_face + radius + free_gap)
    position[1] = sign * required_absolute_y
    return tuple(map(float, position))


def _blend_contact_excursion(
    trajectory: Tuple[Tuple[float, float, float], ...],
    target: np.ndarray,
    *,
    dwell_steps: int = 1,
) -> Tuple[Tuple[float, float, float], ...]:
    if type(dwell_steps) is not int or dwell_steps < 1 or dwell_steps % 2 == 0:
        raise ValueError("dwell_steps must be a positive odd integer")
    positions = np.asarray(trajectory, dtype=float)
    center = int(np.argmin(np.abs(positions[:, 0] - target[0])))
    half_dwell = dwell_steps // 2
    ramp_steps = 3
    extent = half_dwell + ramp_steps
    for offset in range(-extent, extent + 1):
        index = center + offset
        if not 0 <= index < len(positions):
            continue
        outside_dwell = max(0, abs(offset) - half_dwell)
        weight = 1.0 - outside_dwell / (ramp_steps + 1.0)
        positions[index] = (1.0 - weight) * positions[index] + weight * target
    return tuple(tuple(map(float, row)) for row in positions)


def _progressive_push_excursion(
    trajectory: Tuple[Tuple[float, float, float], ...],
    target: np.ndarray,
    *,
    direction_sign: float,
    push_steps: int,
    push_distance_m: float,
) -> Tuple[Tuple[float, float, float], ...]:
    """Approach, maintain contact while moving, then retract.

    This excites a shared action-to-entity-motion mechanism rather than adding
    a named task.  The profile is deterministic and appears in every split.
    """

    if (type(push_steps) is not int or push_steps < 3 or
            not math.isfinite(push_distance_m) or push_distance_m <= 0 or
            direction_sign not in {-1.0, 1.0}):
        raise ValueError("progressive push parameters are invalid")
    positions = np.asarray(trajectory, dtype=float)
    ramp_steps = 3
    required = 2 * ramp_steps + push_steps
    if required >= len(positions):
        raise ValueError("trajectory is too short for progressive push")
    center = int(np.argmin(np.abs(positions[:, 0] - target[0])))
    start = max(
        ramp_steps,
        min(center - push_steps // 2,
            len(positions) - push_steps - ramp_steps - 1))
    original = positions.copy()

    for offset in range(ramp_steps):
        index = start - ramp_steps + offset
        weight = (offset + 1) / (ramp_steps + 1.0)
        positions[index] = (1.0 - weight) * original[index] + weight * target

    pushed_target = target.copy()
    for offset in range(push_steps):
        fraction = offset / (push_steps - 1.0)
        position = target.copy()
        position[1] += direction_sign * push_distance_m * fraction
        positions[start + offset] = position
        pushed_target = position

    for offset in range(ramp_steps):
        index = start + push_steps + offset
        weight = (offset + 1) / (ramp_steps + 1.0)
        positions[index] = (
            (1.0 - weight) * pushed_target + weight * original[index])
    return tuple(tuple(map(float, row)) for row in positions)


def _contact_rich_trajectory(
    trajectory: Tuple[Tuple[float, float, float], ...],
    *,
    role: str,
    primitive: Primitive,
    goal: np.ndarray,
    boundary_boxes: Sequence[
        Tuple[Tuple[float, float, float], Tuple[float, float, float]]],
    neighbour: Tuple[float, float, float] | None,
    alignment_offset_m: float = 0.0,
    penetration_m: float = 0.0005,
    movable_dwell_steps: int = 7,
    movable_push_steps: int = 0,
    movable_push_distance_m: float = 0.0,
) -> Tuple[Tuple[float, float, float], ...]:
    """Add one role-balanced observable contact excursion.

    Geometric penetration and alignment offset are trajectory-generation
    parameters, not success/failure thresholds. Native simulator contacts and
    forces are recorded later without thresholding.
    """

    if (not math.isfinite(alignment_offset_m) or alignment_offset_m < 0 or
            not math.isfinite(penetration_m) or penetration_m <= 0):
        raise ValueError("contact offsets must be finite and physically valid")
    if (type(movable_dwell_steps) is not int or
            movable_dwell_steps < 1 or movable_dwell_steps % 2 == 0):
        raise ValueError("movable_contact_dwell_steps must be positive and odd")
    penetration = penetration_m
    if role == "goal":
        target = goal.copy()
        target[2] -= alignment_offset_m + penetration
        if alignment_offset_m > 0:
            # Make alignment observable before contact. At the first goal
            # sample the predecessor completes and required contact becomes
            # active but remains unsatisfied; the final sample establishes
            # contact. This support is required to identify stage/contact
            # coupling and is not an execution acceptance threshold.
            positions = np.asarray(trajectory, dtype=float)
            positions[-3] = goal
            positions[-2] = goal
            positions[-1] = target
            return tuple(tuple(map(float, row)) for row in positions)
    elif role == "boundary":
        position, size = min(
            boundary_boxes,
            key=lambda item: abs(item[0][0] - 0.18))
        position = np.asarray(position, dtype=float)
        size = np.asarray(size, dtype=float)
        sign = 1.0 if position[1] >= 0.0 else -1.0
        target = position.copy()
        target[1] = sign * (
            abs(position[1]) - size[1] - primitive.half_extent_y
            + penetration)
    elif role == "movable_neighbour":
        if neighbour is None:
            raise ValueError("neighbour contact role requires a neighbour")
        position = np.asarray(neighbour, dtype=float)
        sign = 1.0 if position[1] >= 0.0 else -1.0
        target = position.copy()
        target[1] = sign * (
            abs(position[1]) - 0.018 - primitive.half_extent_y
            + penetration)
        if movable_push_steps > 0:
            return _progressive_push_excursion(
                trajectory, target,
                direction_sign=sign,
                push_steps=movable_push_steps,
                push_distance_m=movable_push_distance_m)
    else:
        raise ValueError(f"unknown contact role: {role}")
    return _blend_contact_excursion(
        trajectory, target,
        dwell_steps=(movable_dwell_steps
                     if role == "movable_neighbour" else 1))


def make_scene(
    case: Mapping,
    seed: int = 0,
    *,
    contact_profile: str = "alpha",
) -> ProceduralScene:
    """Create a deterministic physical scene descriptor from one split case."""

    program = case["program"]
    validate_program(program)
    rng = np.random.default_rng(_seed(case["case_id"], seed))
    primitive = _primitive(case["partition"], case["geometry_family"], rng)
    tolerance = _minimum_tolerance(program)
    z = 0.12
    start = np.array((0.0, 0.0, z), dtype=float)
    goal = np.array((0.36, 0.0, z), dtype=float)
    boxes, neighbour = _layout(
        case["partition"], case["layout_family"], primitive, tolerance, z)
    trajectory = _trajectory(
        start, goal, case["base_policy_class"], tolerance, rng)
    contact_alignment_offset_m = 0.0
    contact_penetration_m = 0.0005
    movable_contact_dwell_steps = 7
    movable_contact_push_steps = 0
    movable_contact_push_distance_m = 0.0
    if contact_profile == "alpha":
        role = "none"
    elif contact_profile in {"beta", "gamma", "epsilon"}:
        role = (
            _contact_role_for_program(program)
            if contact_profile in {"gamma", "epsilon"}
            else _contact_role(case["case_id"]))
        neighbour = _separate_neighbour_from_boundaries(neighbour, boxes)
        if contact_profile in {"gamma", "epsilon"}:
            contact_tolerances = _tolerances_for_type(
                program, "required_contact")
            disturbance_tolerances = _tolerances_for_type(
                program, "disturbance_budget")
            contact_alignment_offset_m = (
                2.0 * max(contact_tolerances)
                if contact_tolerances else 2.0 * tolerance)
            contact_penetration_m = max(
                0.003,
                1.5 * max(disturbance_tolerances, default=0.0))
            movable_contact_dwell_steps = 11
            if contact_profile == "epsilon":
                movable_contact_push_steps = 9
                movable_contact_push_distance_m = max(
                    0.012,
                    4.0 * max(disturbance_tolerances, default=tolerance))
        trajectory = _contact_rich_trajectory(
            trajectory, role=role, primitive=primitive, goal=goal,
            boundary_boxes=boxes, neighbour=neighbour,
            alignment_offset_m=contact_alignment_offset_m,
            penetration_m=contact_penetration_m,
            movable_dwell_steps=movable_contact_dwell_steps,
            movable_push_steps=movable_contact_push_steps,
            movable_push_distance_m=movable_contact_push_distance_m)
    else:
        raise ValueError(
            "contact_profile must be alpha, beta, gamma, or epsilon")
    return ProceduralScene(
        case_id=case["case_id"],
        partition=case["partition"],
        geometry_family=case["geometry_family"],
        layout_family=case["layout_family"],
        base_policy_class=case["base_policy_class"],
        primitive=primitive,
        start_position=tuple(start),
        goal_position=tuple(goal),
        boundary_boxes=boxes,
        movable_neighbour_position=neighbour,
        trajectory_positions=trajectory,
        program=program,
        contact_role=role,
        contact_profile=contact_profile,
        contact_alignment_offset_m=contact_alignment_offset_m,
        contact_penetration_m=contact_penetration_m,
        movable_contact_dwell_steps=movable_contact_dwell_steps,
        movable_contact_push_steps=movable_contact_push_steps,
        movable_contact_push_distance_m=movable_contact_push_distance_m,
    )


def _values(values: Iterable[float]) -> str:
    return " ".join(f"{value:.10g}" for value in values)


def _add_primitive(body: ET.Element, primitive: Primitive) -> Tuple[str, ...]:
    common = {"density": "500", "friction": "0.8 0.02 0.001"}
    if primitive.kind != "composite_cross":
        name = "payload_geom_00"
        ET.SubElement(
            body, "geom", name=name, type=primitive.kind,
            size=_values(primitive.size), **common)
        return (name,)
    half_x, half_y, half_z = primitive.size
    ET.SubElement(
        body, "geom", name="payload_geom_00", type="box",
        size=_values((half_x, half_y, half_z)), **common)
    ET.SubElement(
        body, "geom", name="payload_geom_01", type="box",
        size=_values((half_y, half_x, half_z)), **common)
    return ("payload_geom_00", "payload_geom_01")


def build_model(scene: ProceduralScene):
    """Compile a MuJoCo model and return it with declarative evidence bindings."""

    try:
        import mujoco
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError("MuJoCo is required to build procedural worlds") from error

    root = ET.Element("mujoco", model=scene.case_id)
    ET.SubElement(root, "option", timestep="0.002", gravity="0 0 0")
    world = ET.SubElement(root, "worldbody")
    payload_attributes = {
        "name": "payload",
        "pos": _values(scene.start_position),
    }
    if scene.contact_profile == "alpha":
        payload_attributes["mocap"] = "true"
    payload = ET.SubElement(world, "body", **payload_attributes)
    if scene.contact_profile in {"beta", "gamma", "epsilon"}:
        # A mocap body has no generalized coordinates. MuJoCo therefore does
        # not instantiate contacts between it and another static body, even
        # though geometric distance queries remain valid. R2-beta needs
        # native force/contact evidence against static goals and boundaries,
        # so its commanded payload is a free body whose pose is set at every
        # waypoint. Alpha remains byte-for-byte compatible in its body type.
        ET.SubElement(payload, "freejoint", name="payload_freejoint")
    payload_geom_names = _add_primitive(payload, scene.primitive)
    ET.SubElement(payload, "site", name="payload_frame", size="0.002")

    goal = ET.SubElement(
        world, "body", name="goal", pos=_values(scene.goal_position))
    support_half_z = 0.008
    ET.SubElement(
        goal, "geom", name="goal_contact", type="box",
        pos=_values((
            0.0,
            0.0,
            -scene.primitive.half_extent_z - support_half_z -
            scene.contact_alignment_offset_m)),
        size=_values((0.050, 0.050, support_half_z)),
        friction="0.8 0.02 0.001")
    ET.SubElement(goal, "site", name="goal_frame", size="0.002")

    boundary_names: List[str] = []
    for index, (position, size) in enumerate(scene.boundary_boxes):
        name = f"boundary_{index:02d}"
        ET.SubElement(
            world, "geom", name=name, type="box",
            pos=_values(position), size=_values(size),
            friction="0.8 0.02 0.001")
        boundary_names.append(name)

    neighbour_reference = None
    if scene.movable_neighbour_position is not None:
        neighbour = ET.SubElement(
            world, "body", name="movable_neighbour",
            pos=_values(scene.movable_neighbour_position))
        ET.SubElement(neighbour, "freejoint")
        ET.SubElement(
            neighbour, "geom", name="movable_neighbour_geom", type="cylinder",
            size="0.018 0.040", density="450",
            friction="0.8 0.02 0.001")
        ET.SubElement(neighbour, "site", name="movable_neighbour_frame", size="0.002")
        boundary_names.append("movable_neighbour_geom")
        neighbour_reference = scene.movable_neighbour_position

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    predicates = {
        predicate["type"]
        for stage in scene.program["stages"]
        for predicate in stage["predicates"]
    }
    relative: Dict[tuple[str, ...], RelativeTransformBinding] = {}
    pair_distances: Dict[tuple[str, ...], PairDistanceBinding] = {}
    displacements: Dict[tuple[str, ...], DisplacementBinding] = {}
    manifolds: Dict[tuple[str, ...], ManifoldBinding] = {}
    if "pose_equality" in predicates:
        relative[("payload", "goal")] = RelativeTransformBinding(
            FrameBinding("site", "payload_frame"),
            FrameBinding("site", "goal_frame"))
    if predicates & {"signed_clearance", "forbidden_contact"}:
        pair_distances[("payload", "boundary")] = PairDistanceBinding(
            payload_geom_names, tuple(boundary_names))
    if "required_contact" in predicates:
        pair_distances[("payload", "goal")] = PairDistanceBinding(
            payload_geom_names, ("goal_contact",))
    if "disturbance_budget" in predicates:
        if neighbour_reference is None:
            raise ValueError("disturbance predicate requires a movable neighbour")
        displacements[("movable_neighbour",)] = DisplacementBinding(
            FrameBinding("site", "movable_neighbour_frame"),
            neighbour_reference)
    if "path_manifold" in predicates:
        direction = np.asarray(scene.goal_position) - np.asarray(scene.start_position)
        manifolds[("payload", "boundary")] = ManifoldBinding(
            FrameBinding("site", "payload_frame"), "line",
            scene.start_position, tuple(direction))
    specification = MuJoCoEvidenceSpec(
        relative_transforms=relative,
        pair_distances=pair_distances,
        displacements=displacements,
        manifolds=manifolds,
    )
    return model, specification


def set_payload_pose(
    model,
    data,
    position: Sequence[float],
    quaternion_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
) -> None:
    """Set the commanded payload pose for either corpus profile."""

    import mujoco

    position_array = np.asarray(position, dtype=float)
    quaternion_array = np.asarray(quaternion_wxyz, dtype=float)
    if position_array.shape != (3,) or not np.isfinite(position_array).all():
        raise ValueError("payload position must be a finite 3-vector")
    if quaternion_array.shape != (4,) or not np.isfinite(quaternion_array).all():
        raise ValueError("payload quaternion must be a finite 4-vector")
    payload_body_id = model.body("payload").id
    mocap_id = int(model.body_mocapid[payload_body_id])
    if mocap_id >= 0:
        data.mocap_pos[mocap_id] = position_array
        data.mocap_quat[mocap_id] = quaternion_array
        return
    joint_id = int(model.body_jntadr[payload_body_id])
    if (joint_id < 0 or int(model.jnt_type[joint_id]) !=
            int(mujoco.mjtJoint.mjJNT_FREE)):
        raise ValueError("non-mocap payload must have a free joint")
    qpos_address = int(model.jnt_qposadr[joint_id])
    dof_address = int(model.jnt_dofadr[joint_id])
    data.qpos[qpos_address:qpos_address + 3] = position_array
    data.qpos[qpos_address + 3:qpos_address + 7] = quaternion_array
    data.qvel[dof_address:dof_address + 6] = 0.0


def payload_contact_wrench(model, data) -> Tuple[float, ...]:
    """Return native contact wrench on payload in world coordinates."""

    return payload_contact_measurement(model, data)["wrench"]


def contact_counterpart_family(name: str) -> str:
    if name.startswith("goal"):
        return "goal"
    if name.startswith("boundary"):
        return "boundary"
    if name.startswith("movable_neighbour"):
        return "movable_neighbour"
    if name.startswith("payload"):
        return "payload_self"
    return "other"


def payload_contact_measurement(model, data) -> dict:
    """Return world-frame wrench and non-privileged native contact totals."""

    import mujoco

    payload_body_id = model.body("payload").id
    payload_center = np.asarray(data.xpos[payload_body_id], dtype=float)
    total_force = np.zeros(3, dtype=float)
    total_torque = np.zeros(3, dtype=float)
    force_by_identity: Dict[str, float] = defaultdict(float)
    events_by_identity: Counter[str] = Counter()
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        first_payload = int(model.geom_bodyid[contact.geom1]) == payload_body_id
        second_payload = int(model.geom_bodyid[contact.geom2]) == payload_body_id
        if not (first_payload or second_payload):
            continue
        local = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(model, data, contact_index, local)
        contact_to_world = np.asarray(contact.frame, dtype=float).reshape(3, 3).T
        force_on_second = contact_to_world @ local[:3]
        torque_on_second = contact_to_world @ local[3:]
        sign = 1.0 if second_payload else -1.0
        force = sign * force_on_second
        torque = sign * torque_on_second
        total_force += force
        total_torque += torque + np.cross(
            np.asarray(contact.pos, dtype=float) - payload_center, force)
        other_geom = contact.geom1 if second_payload else contact.geom2
        other_name = model.geom(other_geom).name or f"geom_{other_geom}"
        identity = contact_counterpart_family(other_name)
        force_by_identity[identity] += float(np.linalg.norm(force))
        events_by_identity[identity] += 1
    return {
        "wrench": tuple(map(float, np.concatenate((total_force, total_torque)))),
        "force_by_identity": dict(sorted(force_by_identity.items())),
        "events_by_identity": dict(sorted(events_by_identity.items())),
    }


def _aggregate_contact_measurements(measurements: Sequence[Mapping]) -> dict:
    force_by_identity: Dict[str, float] = defaultdict(float)
    events_by_identity: Counter[str] = Counter()
    for measurement in measurements:
        for identity, value in measurement["force_by_identity"].items():
            force_by_identity[identity] += float(value)
        events_by_identity.update(measurement["events_by_identity"])
    candidates = sorted(
        events_by_identity,
        key=lambda identity: (
            -force_by_identity[identity],
            -events_by_identity[identity],
            identity),
    )
    return {
        "identity": candidates[0] if candidates else "none",
        "force_sum_by_identity": dict(sorted(force_by_identity.items())),
        "event_count_by_identity": dict(sorted(events_by_identity.items())),
    }


def simulate_payload_sensor_trace(
    scene: ProceduralScene,
    *,
    physics_steps_per_waypoint: int = 5,
) -> List[dict]:
    """Replay a scene into deployment-visible generalized state and wrench.

    One trace row corresponds to one commanded waypoint. The wrench is the
    native substep sample with maximum force norm, preserving brief contacts
    that occur before elastic separation. Contact identity is deliberately
    omitted because a real wrist sensor would not expose it.
    """

    if type(physics_steps_per_waypoint) is not int or physics_steps_per_waypoint < 1:
        raise ValueError("physics_steps_per_waypoint must be positive")
    import mujoco

    model, _ = build_model(scene)
    data = mujoco.MjData(model)
    sample_duration = physics_steps_per_waypoint * float(model.opt.timestep)
    previous = np.asarray(scene.trajectory_positions[0], dtype=float)
    trace: List[dict] = []
    for position_values in scene.trajectory_positions:
        commanded = np.asarray(position_values, dtype=float)
        set_payload_pose(model, data, commanded)
        mujoco.mj_forward(model, data)
        measurements = [payload_contact_measurement(model, data)]
        for _ in range(physics_steps_per_waypoint):
            mujoco.mj_step(model, data)
            measurements.append(payload_contact_measurement(model, data))
        wrench = max(
            (measurement["wrench"] for measurement in measurements),
            key=lambda value: float(np.linalg.norm(value[:3])))
        measured = np.asarray(
            data.site_xpos[model.site("payload_frame").id], dtype=float)
        linear_velocity = (commanded - previous) / sample_duration
        trace.append({
            "q": [*map(float, commanded), 0.0, 0.0, 0.0],
            "dq": [*map(float, linear_velocity), 0.0, 0.0, 0.0],
            "tracking_error": list(map(float, measured - commanded)),
            "joint_torque": None,
            "wrench": list(wrench),
        })
        previous = commanded
    return trace


def simulate_observable_environment_trace(
    scene: ProceduralScene,
    *,
    physics_steps_per_waypoint: int = 5,
) -> List[dict]:
    """Render deployment-visible environment poses from the synthetic world.

    This is an observation-generator input, not a privileged constraint label.
    It is kept separate from proprioception so a movable entity pose cannot be
    mistaken for a robot sensor channel.  A downstream synthetic camera model
    adds noise, view dropout and occlusion before an estimator receives it.
    """

    if type(physics_steps_per_waypoint) is not int or physics_steps_per_waypoint < 1:
        raise ValueError("physics_steps_per_waypoint must be positive")
    import mujoco

    model, _ = build_model(scene)
    data = mujoco.MjData(model)
    neighbour_site = (
        model.site("movable_neighbour_frame").id
        if scene.movable_neighbour_position is not None else None)
    trace: List[dict] = []
    for position in scene.trajectory_positions:
        set_payload_pose(model, data, position)
        mujoco.mj_forward(model, data)
        for _ in range(physics_steps_per_waypoint):
            mujoco.mj_step(model, data)
        entities = {}
        if neighbour_site is not None:
            entities["movable_neighbour"] = list(map(
                float, data.site_xpos[neighbour_site]))
        trace.append({"entity_positions_m": entities})
    return trace


def evaluate_scene(
    scene: ProceduralScene,
    *,
    physics_steps_per_waypoint: int = 5,
) -> List[dict]:
    """Execute the corrupted mocap trajectory and return privileged labels."""

    if physics_steps_per_waypoint < 1:
        raise ValueError("physics_steps_per_waypoint must be positive")
    import mujoco

    model, specification = build_model(scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    neighbour_site = (
        model.site("movable_neighbour_frame").id
        if scene.movable_neighbour_position is not None else None)
    labels: List[dict] = []
    predicate_records = [
        (stage["stage_id"], predicate)
        for stage in scene.program["stages"]
        for predicate in stage["predicates"]
    ]
    completed_stages: set[str] = set()
    satisfied_once: set[str] = set()
    for index, position in enumerate(scene.trajectory_positions):
        set_payload_pose(model, data, position)
        mujoco.mj_forward(model, data)
        contact_measurements = [payload_contact_measurement(model, data)]
        for _ in range(physics_steps_per_waypoint):
            mujoco.mj_step(model, data)
            contact_measurements.append(payload_contact_measurement(model, data))
        evidence = extract_mujoco_evidence(model, data, specification)
        margins = {
            predicate["predicate_id"]: evaluate_predicate(predicate, evidence)
            for _, predicate in predicate_records
        }
        # Resolve stage transitions from the declared DAG. A successor may
        # activate at the same waypoint at which its predecessor terminates;
        # no named phase or task-specific state machine is used.
        active_stages: set[str] = set()
        predicate_active = {
            predicate["predicate_id"]: False
            for _, predicate in predicate_records
        }
        changed = True
        while changed:
            changed = False
            for stage in scene.program["stages"]:
                stage_id = stage["stage_id"]
                if stage_id in completed_stages:
                    continue
                if not set(stage.get("predecessors", ())) <= completed_stages:
                    continue
                active_stages.add(stage_id)
                for predicate in stage["predicates"]:
                    predicate_id = predicate["predicate_id"]
                    activation = predicate.get("activation") or {
                        "mode": "stage_active"}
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

        predicate_stage = {
            predicate["predicate_id"]: stage_id
            for stage_id, predicate in predicate_records
        }
        labels.append({
            "waypoint_index": index,
            "sim_time_s": float(data.time),
            "payload_position_m": list(map(float, position)),
            "active_stage_ids": sorted(active_stages),
            "completed_stage_ids": sorted(completed_stages),
            "native_contact": _aggregate_contact_measurements(
                contact_measurements),
            # Evaluation-only physical state.  This is deliberately stored in
            # the privileged label stream rather than the deployable
            # observation sequence.  It supports learning and auditing
            # action-conditioned interaction modes without estimating motion
            # targets from the same noisy visual measurement later consumed
            # by the filter.
            "environment_entity_positions_m": ({
                "movable_neighbour": list(map(
                    float, data.site_xpos[neighbour_site])),
            } if neighbour_site is not None else {}),
            "margins": {
                predicate_id: {
                    "stage_id": predicate_stage[predicate_id],
                    "active": predicate_active[predicate_id],
                    "signed_margin_m": result.signed_margin,
                    "normalized_margin": result.normalized_margin,
                    "satisfied": result.satisfied,
                }
                for predicate_id, result in margins.items()
            },
        })
    return labels


class PoseStateEvaluator:
    """Reusable deterministic geometry backend for estimator baselines."""

    def __init__(self, scene: ProceduralScene):
        import mujoco

        self._mujoco = mujoco
        self.scene = scene
        self.model, self.specification = build_model(scene)
        self.data = mujoco.MjData(self.model)
        self.goal_body_id = self.model.body("goal").id
        self.neighbour_qpos_address = None
        self.neighbour_dof_address = None
        if scene.movable_neighbour_position is not None:
            neighbour_body_id = self.model.body("movable_neighbour").id
            joint_id = int(self.model.body_jntadr[neighbour_body_id])
            if (joint_id < 0 or int(self.model.jnt_type[joint_id]) !=
                    int(mujoco.mjtJoint.mjJNT_FREE)):
                raise ValueError("movable neighbour must have a free joint")
            self.neighbour_qpos_address = int(
                self.model.jnt_qposadr[joint_id])
            self.neighbour_dof_address = int(
                self.model.jnt_dofadr[joint_id])
        self.predicates = [
            predicate
            for stage in scene.program["stages"]
            for predicate in stage["predicates"]
        ]

    def evaluate(
        self,
        payload_position: Sequence[float],
        *,
        goal_position: Sequence[float] | None = None,
        movable_neighbour_position: Sequence[float] | None = None,
    ) -> Dict[str, object]:
        payload = np.asarray(payload_position, dtype=float)
        if payload.shape != (3,) or not np.isfinite(payload).all():
            raise ValueError("payload_position must be a finite 3-vector")
        if goal_position is None:
            goal = np.asarray(self.scene.goal_position, dtype=float)
        else:
            goal = np.asarray(goal_position, dtype=float)
            if goal.shape != (3,) or not np.isfinite(goal).all():
                raise ValueError("goal_position must be a finite 3-vector")
        self.model.body_pos[self.goal_body_id] = goal
        if movable_neighbour_position is not None:
            if self.neighbour_qpos_address is None:
                raise ValueError(
                    "movable_neighbour_position supplied to a scene without "
                    "a movable neighbour")
            neighbour = np.asarray(
                movable_neighbour_position, dtype=float)
            if neighbour.shape != (3,) or not np.isfinite(neighbour).all():
                raise ValueError(
                    "movable_neighbour_position must be a finite 3-vector")
            address = self.neighbour_qpos_address
            dof = self.neighbour_dof_address
            self.data.qpos[address:address + 3] = neighbour
            self.data.qpos[address + 3:address + 7] = (
                1.0, 0.0, 0.0, 0.0)
            self.data.qvel[dof:dof + 6] = 0.0
        set_payload_pose(self.model, self.data, payload)
        self._mujoco.mj_forward(self.model, self.data)
        evidence = extract_mujoco_evidence(
            self.model, self.data, self.specification)
        return {
            predicate["predicate_id"]: evaluate_predicate(predicate, evidence)
            for predicate in self.predicates
        }


class ContactDistanceEvaluator:
    """Reusable known-geometry distance backend for contact association."""

    IDENTITIES = ("goal", "boundary", "movable_neighbour")

    def __init__(self, scene: ProceduralScene):
        import mujoco

        self._mujoco = mujoco
        self.model, _ = build_model(scene)
        self.data = mujoco.MjData(self.model)
        payload_body_id = self.model.body("payload").id
        self.payload_geoms = tuple(
            index for index in range(self.model.ngeom)
            if int(self.model.geom_bodyid[index]) == payload_body_id)
        grouped: Dict[str, List[int]] = {
            identity: [] for identity in self.IDENTITIES}
        for index in range(self.model.ngeom):
            name = self.model.geom(index).name or f"geom_{index}"
            identity = contact_counterpart_family(name)
            if identity in grouped:
                grouped[identity].append(index)
        if not self.payload_geoms or any(not grouped[key] for key in grouped):
            raise ValueError("contact evaluator requires payload and all counterpart geoms")
        self.grouped = {
            key: tuple(values) for key, values in grouped.items()}

    def evaluate(self, payload_position: Sequence[float]) -> Dict[str, float]:
        set_payload_pose(self.model, self.data, payload_position)
        self._mujoco.mj_forward(self.model, self.data)
        result: Dict[str, float] = {}
        from_to = np.zeros(6, dtype=float)
        for identity, candidates in self.grouped.items():
            result[identity] = min(
                float(self._mujoco.mj_geomDistance(
                    self.model, self.data, payload_geom, counterpart_geom,
                    10.0, from_to))
                for payload_geom in self.payload_geoms
                for counterpart_geom in candidates
            )
        return result


def evaluate_pose_state(
    scene: ProceduralScene,
    payload_position: Sequence[float],
    *,
    goal_position: Sequence[float] | None = None,
) -> Dict[str, object]:
    """Evaluate program predicates at one externally estimated point state.

    This helper performs no temporal filtering and consumes no privileged
    labels.  The current R1-alpha worlds vary translation only; full SE(3)
    hypotheses are required before using it as a final baseline. Repeated
    callers should construct :class:`PoseStateEvaluator` once.
    """

    return PoseStateEvaluator(scene).evaluate(
        payload_position, goal_position=goal_position)
