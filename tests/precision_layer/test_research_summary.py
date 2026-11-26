import json
from pathlib import Path

import pytest

from precision_layer.research_summary import (
    load_records,
    render_markdown,
    scope_signature,
    summarize_records,
)


PHASES = (
    "initial_localization", "grasp_or_attachment", "lift", "transfer",
    "precontact_alignment", "contact_control", "verification", "recovery",
)


def _record(*, method: str, success: bool, contact_start: bool) -> dict:
    phases = []
    for name in PHASES:
        status = "completed"
        if contact_start and name in PHASES[:4]:
            status = "not_applicable"
        if name == "recovery":
            status = "not_applicable"
        phases.append({
            "name": name, "status": status,
            "started_at": None, "ended_at": None, "detail": None,
        })
    return {
        "schema": "precision_research_episode_v1",
        "run_id": "run",
        "episode_id": f"{method}-{success}",
        "method": {"family": "proprioception_contact", "name": method,
                   "version": "v1"},
        "task": {"family": "insertion", "variant": "cylinder",
                 "object_id": "key", "target_id": "socket",
                 "success_definition": "test"},
        "condition": {"split": "development", "target_pose_id": "p0",
                      "visibility": "unknown", "attachment": "fixed"},
        "episode": {"started_at": None, "ended_at": None, "phases": phases},
        "outcome": {"task_success": success,
                    "primary_category": "task_success" if success else
                    "contact_search_or_jam_failure"},
        "evidence": {"episode_log": "/tmp/test"},
    }


def test_summary_keeps_contact_start_denominator_explicit():
    records = [
        _record(method="ppo", success=True, contact_start=True),
        _record(method="ppo", success=False, contact_start=True),
    ]
    summary = summarize_records(records)

    assert summary["scope_matched"] is True
    assert summary["groups"][0]["evaluation_scope"] == "contact_start"
    assert summary["groups"][0]["success_rate"] == 0.5
    assert summary["groups"][0]["phase_status_counts"]["lift"] == {
        "not_applicable": 2}


def test_mismatched_scopes_are_not_headline_comparable():
    records = [
        _record(method="vision", success=True, contact_start=False),
        _record(method="ppo", success=True, contact_start=True),
    ]
    summary = summarize_records(records)

    assert summary["headline_success_comparison_allowed"] is False
    assert "not directly comparable" in render_markdown(summary)
    with pytest.raises(ValueError, match="matched evaluation scopes"):
        summarize_records(records, require_matched_scope=True)


def test_one_group_cannot_silently_mix_scope():
    with pytest.raises(ValueError, match="mixes evaluation scopes"):
        summarize_records([
            _record(method="same", success=True, contact_start=False),
            _record(method="same", success=True, contact_start=True),
        ])


def test_manifest_loading_is_explicit_and_relative(tmp_path: Path):
    record = _record(method="ppo", success=True, contact_start=True)
    record_path = tmp_path / "episode.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema": "precision_research_episode_export_v1",
        "records": [{"path": "episode.json"}],
    }), encoding="utf-8")

    loaded = load_records([manifest])
    assert loaded == [record]
    assert scope_signature(loaded[0]) == (
        "precontact_alignment", "contact_control", "verification")
