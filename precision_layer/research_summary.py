"""Phase-resolved summaries for method-neutral research episode records.

The undergraduate visual system is end-to-end while the current
proprioception policy starts at contact.  This module keeps those denominators
separate.  It is an offline analysis utility and never changes runtime motion
or outcome labels.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


PHASE_ORDER = (
    "initial_localization",
    "grasp_or_attachment",
    "lift",
    "transfer",
    "precontact_alignment",
    "contact_control",
    "verification",
    "recovery",
)


def _load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def load_records(paths: Iterable[Path]) -> List[dict]:
    """Load records or export manifests without scanning directories."""

    records: List[dict] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        payload = _load_json(path)
        schema = payload.get("schema")
        if schema == "precision_research_episode_v1":
            records.append(payload)
            continue
        if schema != "precision_research_episode_export_v1":
            raise ValueError(f"unsupported research record input: {path}")
        rows = payload.get("records")
        if not isinstance(rows, list):
            raise ValueError(f"export manifest has no records: {path}")
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("path"), str):
                raise ValueError(f"invalid record reference in {path}")
            record_path = Path(row["path"])
            if not record_path.is_absolute():
                record_path = path.parent / record_path
            record = _load_json(record_path.resolve())
            if record.get("schema") != "precision_research_episode_v1":
                raise ValueError(f"manifest references a non-episode record: {record_path}")
            records.append(record)
    if not records:
        raise ValueError("no research episode records were loaded")
    return records


def _phase_map(record: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    episode = record.get("episode")
    phases = episode.get("phases") if isinstance(episode, dict) else None
    if not isinstance(phases, list):
        raise ValueError("research episode lacks a phase list")
    result: Dict[str, Mapping[str, Any]] = {}
    for phase in phases:
        if not isinstance(phase, dict) or phase.get("name") not in PHASE_ORDER:
            raise ValueError("research episode contains an invalid phase")
        name = str(phase["name"])
        if name in result:
            raise ValueError(f"duplicate phase in research episode: {name}")
        result[name] = phase
    missing = set(PHASE_ORDER) - set(result)
    if missing:
        raise ValueError(f"research episode lacks phases: {sorted(missing)}")
    return result


def scope_signature(record: Mapping[str, Any]) -> Tuple[str, ...]:
    """Return phases the method is responsible for in this record."""

    phases = _phase_map(record)
    return tuple(name for name in PHASE_ORDER
                 if phases[name].get("status") != "not_applicable")


def scope_name(signature: Sequence[str]) -> str:
    signature = tuple(signature)
    if signature == (
        "precontact_alignment", "contact_control", "verification"):
        return "contact_start"
    if all(name in signature for name in PHASE_ORDER[:7]):
        return "end_to_end"
    return "partial:" + ",".join(signature)


def _wilson(successes: int, trials: int, z: float = 1.959963984540054) -> dict:
    if trials <= 0:
        return {"low": None, "high": None, "confidence": 0.95}
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(
        rate * (1.0 - rate) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return {
        "low": max(0.0, center - radius),
        "high": min(1.0, center + radius),
        "confidence": 0.95,
    }


def _group_key(record: Mapping[str, Any]) -> Tuple[str, ...]:
    method = record.get("method")
    task = record.get("task")
    condition = record.get("condition")
    if not all(isinstance(value, dict) for value in (method, task, condition)):
        raise ValueError("record lacks method/task/condition metadata")
    return (
        str(method.get("family")),
        str(method.get("name")),
        str(method.get("version")),
        str(task.get("family")),
        str(task.get("variant")),
        str(condition.get("split")),
    )


def summarize_records(
    records: Sequence[Mapping[str, Any]],
    *,
    require_matched_scope: bool = False,
) -> dict:
    """Summarize outcomes while retaining each method's phase denominator."""

    grouped: Dict[Tuple[str, ...], List[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[_group_key(record)].append(record)

    groups: List[dict] = []
    observed_scopes: set[Tuple[str, ...]] = set()
    for key, rows in sorted(grouped.items()):
        row_scopes = {scope_signature(row) for row in rows}
        if len(row_scopes) != 1:
            raise ValueError(
                f"one method/task group mixes evaluation scopes: {key}")
        signature = next(iter(row_scopes))
        observed_scopes.add(signature)
        successes = sum(bool(row["outcome"]["task_success"]) for row in rows)
        phase_counts = {
            name: Counter(_phase_map(row)[name].get("status") for row in rows)
            for name in PHASE_ORDER
        }
        categories = Counter(
            str(row["outcome"]["primary_category"]) for row in rows)
        groups.append({
            "method": {"family": key[0], "name": key[1], "version": key[2]},
            "task": {"family": key[3], "variant": key[4]},
            "split": key[5],
            "evaluation_scope": scope_name(signature),
            "applicable_phases": list(signature),
            "episodes": len(rows),
            "successes": successes,
            "success_rate": successes / len(rows),
            "success_rate_wilson": _wilson(successes, len(rows)),
            "outcome_categories": dict(sorted(categories.items())),
            "phase_status_counts": {
                name: dict(sorted(counts.items()))
                for name, counts in phase_counts.items()
            },
        })

    matched = len(observed_scopes) <= 1
    if require_matched_scope and not matched:
        rendered = sorted(scope_name(scope) for scope in observed_scopes)
        raise ValueError(
            "headline comparison requires matched evaluation scopes; observed "
            + ", ".join(rendered))
    return {
        "schema": "precision_research_summary_v1",
        "episode_count": len(records),
        "group_count": len(groups),
        "scope_matched": matched,
        "headline_success_comparison_allowed": matched,
        "groups": groups,
    }


def render_markdown(summary: Mapping[str, Any]) -> str:
    """Render a compact table that keeps the scope next to every rate."""

    lines = [
        "| Method | Task | Split | Evaluation scope | Episodes | Success | 95% Wilson CI |",
        "| --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for group in summary["groups"]:
        interval = group["success_rate_wilson"]
        rate = 100.0 * group["success_rate"]
        low = 100.0 * interval["low"]
        high = 100.0 * interval["high"]
        lines.append(
            f"| {group['method']['name']} | {group['task']['variant']} | "
            f"{group['split']} | {group['evaluation_scope']} | "
            f"{group['episodes']} | {group['successes']} ({rate:.1f}%) | "
            f"{low:.1f}–{high:.1f}% |")
    if not summary["headline_success_comparison_allowed"]:
        lines.extend((
            "",
            "> Headline success rates are not directly comparable because the "
            "evaluation scopes differ. Report phase-conditioned results or rerun "
            "the methods from a matched start state.",
        ))
    return "\n".join(lines) + "\n"
