"""Frozen estimator baselines for the procedural precision corpus.

The primitive-prior baseline fits only training-partition labels and transfers
those statistics to held-out programs.  The privileged oracle is an explicit
ceiling and is never a deployable method.  Neither baseline receives a task or
archetype name.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


PrimitiveKey = Tuple[str, str]


@dataclass(frozen=True)
class PrimitivePrior:
    probability_active: float
    probability_violation: float
    normalized_margin_mean: float
    normalized_margin_std: float
    training_observations: int


def _json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _case_sources(corpus_root: Path) -> List[dict]:
    root = Path(corpus_root).expanduser().resolve()
    index = _json(root / "index.json")
    physics = _json(root / "physics_manifest.json")
    if index.get("schema") != "precision_benchmark_index_v1":
        raise ValueError("unsupported benchmark index")
    if physics.get("schema") not in {
            "precision_physics_corpus_alpha_v1",
            "precision_physics_corpus_beta_v1"}:
        raise ValueError("unsupported physics corpus manifest")
    physical_by_id = {
        item["case_id"]: item for item in physics.get("cases", [])
        if isinstance(item, dict) and isinstance(item.get("case_id"), str)
    }
    sources: List[dict] = []
    for case in index.get("cases", []):
        case_id = case.get("case_id")
        if case_id not in physical_by_id:
            raise ValueError(f"physics manifest lacks case: {case_id}")
        physical = physical_by_id[case_id]
        sources.append({
            "case_id": case_id,
            "partition": case["partition"],
            "program": _json(root / case["program_path"]),
            "labels": _json(root / physical["privileged_labels_path"]),
        })
    return sources


def _predicate_primitives(program: Mapping) -> Dict[str, PrimitiveKey]:
    result: Dict[str, PrimitiveKey] = {}
    for stage in program["stages"]:
        for predicate in stage["predicates"]:
            predicate_id = predicate["predicate_id"]
            if predicate_id in result:
                raise ValueError(f"duplicate predicate: {predicate_id}")
            result[predicate_id] = (predicate["type"], predicate["evaluator"])
    return result


def _rows(source: Mapping) -> Iterable[tuple[str, PrimitiveKey, Mapping]]:
    primitives = _predicate_primitives(source["program"])
    waypoints = source["labels"].get("waypoints")
    if not isinstance(waypoints, list):
        raise ValueError(f"case {source['case_id']} has no waypoint labels")
    for waypoint in waypoints:
        margins = waypoint.get("margins")
        if not isinstance(margins, dict) or set(margins) != set(primitives):
            raise ValueError(
                f"case {source['case_id']} margin IDs differ from its program")
        for predicate_id, label in margins.items():
            yield predicate_id, primitives[predicate_id], label


def fit_primitive_priors(
    corpus_root: Path,
    *,
    margin_std_floor: float = 0.05,
) -> Dict[PrimitiveKey, PrimitivePrior]:
    """Fit training-only priors indexed by predicate type and evaluator."""

    if not math.isfinite(margin_std_floor) or margin_std_floor <= 0:
        raise ValueError("margin_std_floor must be finite and positive")
    values: Dict[PrimitiveKey, List[tuple[bool, bool, float]]] = defaultdict(list)
    for source in _case_sources(corpus_root):
        if source["partition"] != "train":
            continue
        for _, primitive, label in _rows(source):
            active = bool(label["active"])
            margin = float(label["normalized_margin"])
            if not math.isfinite(margin):
                raise ValueError("training normalized margin must be finite")
            violated = active and margin < 0.0
            values[primitive].append((active, violated, margin))
    if not values:
        raise ValueError("corpus contains no training labels")
    priors: Dict[PrimitiveKey, PrimitivePrior] = {}
    for primitive, rows in values.items():
        margins = [row[2] for row in rows]
        mean = sum(margins) / len(margins)
        variance = sum((value - mean) ** 2 for value in margins) / len(margins)
        priors[primitive] = PrimitivePrior(
            probability_active=sum(row[0] for row in rows) / len(rows),
            probability_violation=sum(row[1] for row in rows) / len(rows),
            normalized_margin_mean=mean,
            normalized_margin_std=max(math.sqrt(variance), margin_std_floor),
            training_observations=len(rows),
        )
    return priors


def export_baseline_samples(
    corpus_root: Path,
    *,
    baseline: str,
    partitions: Sequence[str] = ("validation", "test"),
    margin_std_floor: float = 0.05,
) -> tuple[List[dict], Dict[PrimitiveKey, PrimitivePrior]]:
    """Export paired predictions/truth for a frozen diagnostic baseline."""

    if baseline not in {"primitive_prior", "privileged_oracle"}:
        raise ValueError(f"unsupported belief baseline: {baseline}")
    partitions = tuple(partitions)
    if not partitions or not set(partitions) <= {"train", "validation", "test"}:
        raise ValueError("partitions must be drawn from train/validation/test")
    priors = fit_primitive_priors(
        corpus_root, margin_std_floor=margin_std_floor)
    samples: List[dict] = []
    for source in _case_sources(corpus_root):
        if source["partition"] not in partitions:
            continue
        primitives = _predicate_primitives(source["program"])
        missing = set(primitives.values()) - set(priors)
        if missing:
            rendered = ", ".join(f"{kind}:{evaluator}"
                                 for kind, evaluator in sorted(missing))
            raise ValueError(
                "evaluation contains primitives unseen in train: " + rendered)
        for waypoint in source["labels"]["waypoints"]:
            beliefs = []
            truth = []
            for predicate_id, primitive, label in _rows({
                    "case_id": source["case_id"],
                    "program": source["program"],
                    "labels": {"waypoints": [waypoint]}}):
                active = bool(label["active"])
                margin = float(label["normalized_margin"])
                violated = active and margin < 0.0
                if baseline == "privileged_oracle":
                    prediction = PrimitivePrior(
                        probability_active=float(active),
                        probability_violation=float(violated),
                        normalized_margin_mean=margin,
                        normalized_margin_std=margin_std_floor,
                        training_observations=0,
                    )
                else:
                    prediction = priors[primitive]
                beliefs.append({
                    "predicate_id": predicate_id,
                    "probability_active": prediction.probability_active,
                    "probability_violation": prediction.probability_violation,
                    "normalized_margin_mean": prediction.normalized_margin_mean,
                    "normalized_margin_std": prediction.normalized_margin_std,
                })
                truth.append({
                    "predicate_id": predicate_id,
                    "active": active,
                    "violated": violated,
                    "normalized_margin": margin,
                })
            active_stages = waypoint.get("active_stage_ids") or []
            stage_id = "+".join(active_stages) if active_stages else "none_active"
            samples.append({
                "schema": "precision_active_constraint_belief_sample_v1",
                "sample_id": (
                    f"{source['case_id']}:waypoint_{waypoint['waypoint_index']:04d}"),
                "program_id": source["program"]["program_id"],
                "stage_id": stage_id,
                "prediction": {
                    "predicate_beliefs": beliefs,
                    "contact_identity_probabilities": None,
                },
                "truth": {"predicates": truth, "contact_identity": None},
            })
    if not samples:
        raise ValueError("no samples matched the requested partitions")
    return samples, priors
