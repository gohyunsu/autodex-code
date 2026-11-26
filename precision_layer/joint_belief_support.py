"""Evidence-support audit for joint constraint/contact belief experiments.

This module does not add an execution gate.  It checks whether each split
contains both outcomes needed to identify and calibrate active constraint
violation probabilities, and reports contact-state transition coverage.  A
model cannot demonstrate joint belief value when, for example, required
contact becomes active only after contact has already succeeded.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from .estimator_corpus import audit_estimator_corpus
from .point_state_baseline import _json


def summarize_joint_support(
    cases: Sequence[Mapping],
    *,
    required_partitions: Sequence[str] = ("train", "validation"),
) -> dict:
    """Summarize labeled support without fitting or scoring a model.

    Each case contains ``partition``, a declarative ``program`` and privileged
    ``waypoints``.  Privileged labels are used only for this corpus audit.
    """

    if not cases:
        raise ValueError("cases cannot be empty")
    required = tuple(required_partitions)
    if not required or len(set(required)) != len(required):
        raise ValueError("required_partitions must be non-empty and unique")
    predicate_counts = defaultdict(Counter)
    contact_counts = defaultdict(Counter)
    contact_transitions = defaultdict(Counter)
    case_counts = Counter()
    audited_predicates = defaultdict(set)
    for case in cases:
        partition = case.get("partition")
        program = case.get("program")
        waypoints = case.get("waypoints")
        if (not isinstance(partition, str) or not partition or
                not isinstance(program, Mapping) or
                not isinstance(waypoints, Sequence) or not waypoints):
            raise ValueError("case requires partition, program, and waypoints")
        metadata = {
            predicate["predicate_id"]: {
                "type": predicate["type"],
                "hard": bool(predicate["hard"]),
                "terminal_role": predicate["terminal_role"],
            }
            for stage in program["stages"]
            for predicate in stage["predicates"]
        }
        case_counts[partition] += 1
        previous_contact = None
        for waypoint in waypoints:
            margins = waypoint.get("margins")
            native_contact = waypoint.get("native_contact")
            if not isinstance(margins, Mapping) or not isinstance(
                    native_contact, Mapping):
                raise ValueError("waypoint requires margins and native_contact")
            identity = native_contact.get("identity")
            if not isinstance(identity, str) or not identity:
                raise ValueError("native contact identity must be non-empty")
            contact_counts[partition][identity] += 1
            if previous_contact is not None:
                contact_transitions[partition][
                    f"{previous_contact}->{identity}"] += 1
            previous_contact = identity
            for predicate_id, values in margins.items():
                if predicate_id not in metadata:
                    raise ValueError("label predicate is absent from program")
                item = metadata[predicate_id]
                if not (item["hard"] or item["terminal_role"] == "success"):
                    continue
                active = bool(values["active"])
                violated = float(values["normalized_margin"]) < 0.0
                outcome = (
                    f"{'active' if active else 'inactive'}_"
                    f"{'violated' if violated else 'satisfied'}")
                predicate_type = item["type"]
                predicate_counts[(partition, predicate_type)][outcome] += 1
                audited_predicates[partition].add(predicate_type)

    issues = []
    all_types = sorted(set().union(*audited_predicates.values()))
    for partition in required:
        if case_counts[partition] == 0:
            issues.append({
                "partition": partition,
                "kind": "missing_partition",
            })
            continue
        for predicate_type in all_types:
            counts = predicate_counts[(partition, predicate_type)]
            if counts["active_satisfied"] == 0:
                issues.append({
                    "partition": partition,
                    "predicate_type": predicate_type,
                    "kind": "missing_active_satisfied_support",
                })
            if counts["active_violated"] == 0:
                issues.append({
                    "partition": partition,
                    "predicate_type": predicate_type,
                    "kind": "missing_active_violated_support",
                })
        identities = sorted(set().union(*(
            set(contact_counts[item]) for item in case_counts)))
        for identity in identities:
            if contact_counts[partition][identity] == 0:
                issues.append({
                    "partition": partition,
                    "contact_identity": identity,
                    "kind": "missing_contact_identity_support",
                })

    by_partition = {}
    for partition in sorted(case_counts):
        by_partition[partition] = {
            "case_count": case_counts[partition],
            "predicate_type_counts": {
                predicate_type: dict(sorted(
                    predicate_counts[(partition, predicate_type)].items()))
                for predicate_type in sorted(audited_predicates[partition])
            },
            "contact_identity_counts": dict(sorted(
                contact_counts[partition].items())),
            "contact_transition_counts": dict(sorted(
                contact_transitions[partition].items())),
        }
    return {
        "schema": "precision_joint_belief_support_audit_v1",
        "required_partitions": list(required),
        "partitions": by_partition,
        "issues": issues,
        "passes_joint_identifiability_support": not issues,
        "claim_scope": (
            "privileged_corpus_support_audit_only_not_estimator_or_real_"
            "robot_evidence"),
    }


def audit_joint_belief_support(corpus_root: Path) -> dict:
    """Load an estimator corpus and run the privileged support audit."""

    root = Path(corpus_root).expanduser().resolve()
    errors = audit_estimator_corpus(root)
    if errors:
        raise ValueError("estimator corpus audit failed: " + "; ".join(errors))
    manifest = _json(root / "estimator_manifest.json")
    cases = []
    for item in manifest["cases"]:
        cases.append({
            "partition": item["partition"],
            "program": _json(root / item["program_path"]),
            "waypoints": _json(
                root / item["privileged_labels_path"])["waypoints"],
        })
    report = summarize_joint_support(cases)
    report["corpus_root"] = str(root)
    report["case_count"] = len(cases)
    return report
