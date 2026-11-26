import json
import re

from precision_layer.audit import audit_cases
from precision_layer.compositional_program_generator import (
    CONTACT_MODES,
    CompositionalGeneratorConfig,
    generate_compositional_cases,
    write_compositional_corpus,
)
from precision_layer.program import are_programs_isomorphic


def _cases():
    return generate_compositional_cases(CompositionalGeneratorConfig(
        seed=17, train_count=18, validation_count=6, test_count=9))


def test_variable_graph_split_is_leakage_free_and_task_name_free():
    cases = _cases()
    train = [case for case in cases if case["partition"] == "train"]
    test = [case for case in cases if case["partition"] == "test"]

    assert not audit_cases(cases)
    assert len({len(case["program"]["entities"]) for case in cases}) >= 3
    assert all(not any(
        are_programs_isomorphic(item["program"], other["program"])
        for other in train) for item in test)
    encoded = json.dumps(cases).lower()
    words = set(re.findall(r"[a-z][a-z0-9_]*", encoded))
    assert all(value not in words for value in (
        "insertion", "extraction", "placement", "pringles", "task_id",
        "archetype"))


def test_train_covers_frozen_predicates_and_modes_are_declared():
    cases = _cases()
    train = [case for case in cases if case["partition"] == "train"]
    predicate_types = {
        predicate["type"] for case in train
        for stage in case["program"]["stages"]
        for predicate in stage["predicates"]}
    mode_predicates = [
        predicate for case in cases for stage in case["program"]["stages"]
        for predicate in stage["predicates"]
        if predicate["type"] in {
            "required_contact", "forbidden_contact", "disturbance_budget"}]

    assert predicate_types == {
        "pose_equality", "signed_clearance", "required_contact",
        "forbidden_contact", "disturbance_budget", "path_manifold"}
    assert mode_predicates
    assert any(
        predicate["parameters"].get("allowed_modes") == list(CONTACT_MODES)
        for predicate in mode_predicates)
    assert all(predicate["parameters"].get("latent_mode_required") is True
               for predicate in mode_predicates)


def test_written_manifest_does_not_overclaim_physics(tmp_path):
    manifest_path = write_compositional_corpus(
        tmp_path / "corpus", CompositionalGeneratorConfig(
            seed=3, train_count=12, validation_count=3, test_count=6))
    manifest = json.loads(manifest_path.read_text())

    assert manifest["passes_R0"] is True
    assert manifest["passes_R1"] is False
    assert manifest["task_or_archetype_label_emitted"] is False
    assert manifest["partitions"]["train"][
        "unique_graph_isomorphism_classes"] >= 6
    assert manifest["partitions"]["test"][
        "unique_graph_isomorphism_classes"] >= 3
