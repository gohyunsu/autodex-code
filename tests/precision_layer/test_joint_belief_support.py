from precision_layer.joint_belief_support import summarize_joint_support


def _program():
    return {
        "stages": [{
            "predicates": [{
                "predicate_id": "contact",
                "type": "required_contact",
                "hard": True,
                "terminal_role": "success",
            }],
        }],
    }


def _waypoint(*, active, margin, identity):
    return {
        "margins": {"contact": {
            "active": active,
            "normalized_margin": margin,
        }},
        "native_contact": {"identity": identity},
    }


def test_support_audit_rejects_active_only_after_success():
    cases = []
    for partition in ("train", "validation"):
        cases.append({
            "partition": partition,
            "program": _program(),
            "waypoints": [
                _waypoint(active=False, margin=-1.0, identity="none"),
                _waypoint(active=True, margin=1.0, identity="goal"),
            ],
        })

    report = summarize_joint_support(cases)

    assert report["passes_joint_identifiability_support"] is False
    assert any(
        item["kind"] == "missing_active_violated_support"
        for item in report["issues"])


def test_support_audit_accepts_both_active_outcomes_and_contacts():
    cases = []
    for partition in ("train", "validation"):
        cases.append({
            "partition": partition,
            "program": _program(),
            "waypoints": [
                _waypoint(active=True, margin=-1.0, identity="none"),
                _waypoint(active=True, margin=1.0, identity="goal"),
            ],
        })

    report = summarize_joint_support(cases)

    assert report["passes_joint_identifiability_support"] is True
    assert report["issues"] == []
