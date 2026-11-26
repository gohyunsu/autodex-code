"""Audit whether procedural worlds contain informative payload contact data.

This is an evidence audit, not a contact classifier and not a runtime gate. It
reports native MuJoCo contacts involving the manipulated payload and their
force magnitudes without inventing an acceptance threshold.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from .point_state_baseline import _scene
from .procedural_mujoco import ProceduralScene, build_model, set_payload_pose


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _counterpart_family(name: str) -> str:
    if name.startswith("goal"):
        return "goal"
    if name.startswith("boundary"):
        return "boundary"
    if name.startswith("movable_neighbour"):
        return "movable_neighbour"
    if name.startswith("payload"):
        return "payload_self"
    return "other"


def inspect_scene_contacts(
    scene: ProceduralScene,
    *,
    physics_steps_per_waypoint: int = 1,
) -> dict:
    if type(physics_steps_per_waypoint) is not int or physics_steps_per_waypoint < 1:
        raise ValueError("physics_steps_per_waypoint must be positive")
    import mujoco

    model, _ = build_model(scene)
    data = mujoco.MjData(model)
    contact_samples = 0
    positive_force_samples = 0
    contact_events = 0
    maximum_force = 0.0
    counterparts: Counter[str] = Counter()
    for position in scene.trajectory_positions:
        set_payload_pose(model, data, position)
        sample_has_contact = False
        sample_has_positive_force = False
        # Capture the commanded state and every physics substep. A shallow
        # contact can physically occur and then separate before the last
        # substep; looking only at that final state incorrectly reports it as
        # absent. No force threshold is introduced here.
        mujoco.mj_forward(model, data)
        for substep in range(physics_steps_per_waypoint + 1):
            if substep:
                mujoco.mj_step(model, data)
            for contact_index in range(data.ncon):
                contact = data.contact[contact_index]
                first = model.geom(contact.geom1).name or f"geom_{contact.geom1}"
                second = model.geom(contact.geom2).name or f"geom_{contact.geom2}"
                if not (first.startswith("payload") or second.startswith("payload")):
                    continue
                other = second if first.startswith("payload") else first
                force = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(model, data, contact_index, force)
                magnitude = float(np.linalg.norm(force[:3]))
                contact_events += 1
                sample_has_contact = True
                sample_has_positive_force |= magnitude > 0.0
                maximum_force = max(maximum_force, magnitude)
                counterparts[_counterpart_family(other)] += 1
        contact_samples += int(sample_has_contact)
        positive_force_samples += int(sample_has_positive_force)
    return {
        "case_id": scene.case_id,
        "partition": scene.partition,
        "declared_contact_role": scene.contact_role,
        "trajectory_samples": len(scene.trajectory_positions),
        "payload_contact_samples": contact_samples,
        "payload_positive_force_samples": positive_force_samples,
        "payload_contact_events": contact_events,
        "maximum_payload_contact_force_native": maximum_force,
        "counterpart_event_counts": dict(sorted(counterparts.items())),
    }


def audit_contact_observability(
    physics_root: Path,
    *,
    physics_steps_per_waypoint: int = 1,
) -> dict:
    root = Path(physics_root).expanduser().resolve()
    index = _json(root / "index.json")
    physics = _json(root / "physics_manifest.json")
    physical_by_id = {item["case_id"]: item for item in physics["cases"]}
    cases = []
    for item in index["cases"]:
        physical = physical_by_id[item["case_id"]]
        program = _json(root / item["program_path"])
        scene = _scene(_json(root / physical["scene_path"]), program)
        cases.append(inspect_scene_contacts(
            scene, physics_steps_per_waypoint=physics_steps_per_waypoint))
    partition_summary = {}
    for partition in ("train", "validation", "test"):
        rows = [row for row in cases if row["partition"] == partition]
        if not rows:
            continue
        partition_summary[partition] = {
            "cases": len(rows),
            "declared_contact_role_support": sorted({
                row["declared_contact_role"] for row in rows}),
            "observed_counterpart_identity_support": sorted({
                counterpart
                for row in rows
                for counterpart in row["counterpart_event_counts"]}),
            "cases_observing_declared_contact_role": sum(
                row["declared_contact_role"] == "none"
                or row["declared_contact_role"] in row["counterpart_event_counts"]
                for row in rows),
            "cases_with_payload_contact": sum(
                row["payload_contact_samples"] > 0 for row in rows),
            "cases_with_positive_payload_force": sum(
                row["payload_positive_force_samples"] > 0 for row in rows),
            "trajectory_samples": sum(row["trajectory_samples"] for row in rows),
            "payload_contact_samples": sum(
                row["payload_contact_samples"] for row in rows),
            "payload_positive_force_samples": sum(
                row["payload_positive_force_samples"] for row in rows),
        }
    counterpart_support = sorted({
        counterpart
        for row in cases
        for counterpart in row["counterpart_event_counts"]
    })
    return {
        "schema": "precision_contact_observability_audit_v1",
        "physics_root": str(root),
        "physics_steps_per_waypoint": physics_steps_per_waypoint,
        "partition_summary": partition_summary,
        "counterpart_identity_support": counterpart_support,
        "cases": cases,
        "thresholds": None,
        "claim_scope": (
            "native_simulator_contact_coverage_audit_only_not_sensor_"
            "realism_or_contact_estimator_evidence"),
    }
