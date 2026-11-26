from precision_layer.contact_observability import inspect_scene_contacts
from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.procedural_mujoco import make_scene


def test_contact_audit_reports_native_events_without_thresholds():
    cases = generate_cases(GeneratorConfig(
        seed=4, train_count=6, validation_count=2, test_count=3))
    reports = [inspect_scene_contacts(make_scene(case, seed=11))
               for case in cases]

    assert all(report["trajectory_samples"] == 41 for report in reports)
    assert all(
        0 <= report["payload_positive_force_samples"]
        <= report["payload_contact_samples"]
        <= report["trajectory_samples"]
        for report in reports)
    assert any(report["payload_positive_force_samples"] > 0
               for report in reports)
    assert all(report["maximum_payload_contact_force_native"] >= 0.0
               for report in reports)


def test_beta_observes_every_declared_contact_role():
    cases = generate_cases(GeneratorConfig(
        seed=4, train_count=6, validation_count=3, test_count=3))
    reports = [
        inspect_scene_contacts(
            make_scene(case, seed=11, contact_profile="beta"),
            physics_steps_per_waypoint=5)
        for case in cases
    ]

    assert {report["declared_contact_role"] for report in reports} == {
        "goal", "boundary", "movable_neighbour"}
    assert all(
        report["declared_contact_role"] in report["counterpart_event_counts"]
        for report in reports)
    assert all(report["payload_positive_force_samples"] > 0
               for report in reports)
