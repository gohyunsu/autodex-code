import copy
import math

import numpy as np

from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.structured_graph_belief import (
    ProbabilisticActivationGraph,
    apply_disturbance_calibration,
    apply_logit_calibration,
    contact_semantic_satisfaction,
    filter_contact_sequence,
    fit_contact_dynamics,
    fit_disturbance_contact_dynamics,
    fit_logit_calibration,
    fit_observability_logit_calibration,
    propagate_disturbance_probability,
)


def _contact_parameters():
    return {
        "contact_identities": [
            "none", "goal", "boundary", "movable_neighbour"],
        "initial_probabilities": [0.7, 0.1, 0.1, 0.1],
        "transition_probabilities": [
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.8, 0.05, 0.05],
            [0.1, 0.05, 0.8, 0.05],
            [0.1, 0.05, 0.05, 0.8],
        ],
        "emission_power": 1.0,
    }


def test_contact_filter_is_normalized_and_causal():
    emissions = [
        {"none": 0.8, "goal": 0.1, "boundary": 0.05,
         "movable_neighbour": 0.05},
        {"none": 0.1, "goal": 0.8, "boundary": 0.05,
         "movable_neighbour": 0.05},
    ]
    first = filter_contact_sequence(emissions, _contact_parameters())
    altered = copy.deepcopy(emissions)
    altered[1] = {"none": 0.1, "goal": 0.05, "boundary": 0.8,
                  "movable_neighbour": 0.05}
    second = filter_contact_sequence(altered, _contact_parameters())

    assert first[0] == second[0]
    assert first[1] != second[1]
    assert all(math.isclose(sum(item.values()), 1.0) for item in first)


def test_contact_dynamics_selects_training_only_emission_power():
    emissions = [
        {"none": 0.9, "goal": 0.05, "boundary": 0.03,
         "movable_neighbour": 0.02},
        {"none": 0.05, "goal": 0.9, "boundary": 0.03,
         "movable_neighbour": 0.02},
        {"none": 0.05, "goal": 0.03, "boundary": 0.9,
         "movable_neighbour": 0.02},
        {"none": 0.05, "goal": 0.03, "boundary": 0.02,
         "movable_neighbour": 0.9},
    ]
    parameters, selection = fit_contact_dynamics([
        (emissions, ["none", "goal", "boundary", "movable_neighbour"]),
    ], emission_powers=(0.5, 1.0, 2.0))

    assert parameters["emission_power"] in {0.5, 1.0, 2.0}
    assert len(selection) == 3
    assert all(math.isclose(sum(row), 1.0)
               for row in parameters["transition_probabilities"])


def test_shared_contact_transition_ties_all_candidate_rows():
    emissions = [{
        "none": 0.25, "goal": 0.25, "boundary": 0.25,
        "movable_neighbour": 0.25,
    }] * 8
    labels = [
        "none", "goal", "goal", "boundary",
        "boundary", "movable_neighbour", "movable_neighbour", "none",
    ]
    parameters, _ = fit_contact_dynamics(
        [(emissions, labels)], emission_powers=(1.0,),
        transition_tying="shared_contact")
    transition = np.asarray(parameters["transition_probabilities"])

    assert parameters["transition_tying"] == "shared_contact"
    assert np.allclose(transition[1:, 0], transition[1, 0])
    assert np.allclose(np.diag(transition)[1:], transition[1, 1])
    for source in range(1, 4):
        off_diagonal = [
            transition[source, target] for target in range(1, 4)
            if target != source]
        assert np.allclose(off_diagonal, off_diagonal[0])


def test_activation_graph_is_invariant_to_stage_and_predicate_ids():
    program = generate_cases(GeneratorConfig(
        seed=4, train_count=3, validation_count=1, test_count=1))[0]["program"]
    renamed = copy.deepcopy(program)
    renamed["program_id"] = "a_different_name"
    stage_ids = {
        stage["stage_id"]: f"renamed_stage_{index}"
        for index, stage in enumerate(renamed["stages"])}
    predicate_ids = {
        predicate["predicate_id"]: f"renamed_predicate_{index}"
        for index, predicate in enumerate(
            predicate for stage in renamed["stages"]
            for predicate in stage["predicates"])}
    for stage in renamed["stages"]:
        stage["stage_id"] = stage_ids[stage["stage_id"]]
        stage["predecessors"] = [
            stage_ids[item] for item in stage.get("predecessors", ())]
        stage["terminal_success"] = [
            predicate_ids[item] for item in stage["terminal_success"]]
        for predicate in stage["predicates"]:
            predicate["predicate_id"] = predicate_ids[
                predicate["predicate_id"]]
            activation = predicate.get("activation")
            if activation is not None:
                activation["depends_on"] = [
                    predicate_ids[item]
                    for item in activation.get("depends_on", ())]
    beliefs = []
    for stage in program["stages"]:
        for predicate in stage["predicates"]:
            beliefs.append({
                "predicate_id": predicate["predicate_id"],
                "probability_active": 0.0,
                "probability_violation": 0.0,
                "normalized_margin_mean": -1.0,
                "normalized_margin_std": 0.5,
            })
    renamed_beliefs = [
        dict(item, predicate_id=predicate_ids[item["predicate_id"]])
        for item in beliefs]
    first = ProbabilisticActivationGraph(program).step(beliefs)
    second = ProbabilisticActivationGraph(renamed).step(renamed_beliefs)

    assert sorted(first[0].values()) == sorted(second[0].values())
    assert sorted(first[1].values()) == sorted(second[1].values())
    assert all(0.0 <= value <= 1.0 for value in first[0].values())
    assert all(0.0 <= value <= 1.0 for value in first[1].values())


def test_contact_semantics_override_required_contact_completion():
    program = generate_cases(GeneratorConfig(
        seed=4, train_count=3, validation_count=1, test_count=1))[0]["program"]
    beliefs = [{
        "predicate_id": predicate["predicate_id"],
        "normalized_margin_mean": (
            -10.0 if predicate["type"] == "required_contact" else 10.0),
        "normalized_margin_std": 0.1,
    } for stage in program["stages"] for predicate in stage["predicates"]]
    graph = ProbabilisticActivationGraph(program)
    contact = {
        "none": 0.05,
        "goal": 0.9,
        "boundary": 0.03,
        "movable_neighbour": 0.02,
    }
    overrides = contact_semantic_satisfaction(program, contact)

    active, stages = graph.step(
        beliefs, satisfaction_probabilities=overrides)

    required = next(
        predicate for stage in program["stages"]
        for predicate in stage["predicates"]
        if predicate["type"] == "required_contact")
    assert overrides[required["predicate_id"]] == 0.9
    assert 0.0 <= active[required["predicate_id"]] <= 1.0
    assert all(0.0 <= value <= 1.0 for value in stages.values())


def test_contact_semantics_are_invariant_to_candidate_entity_renaming():
    program = generate_cases(GeneratorConfig(
        seed=8, train_count=3, validation_count=1, test_count=1))[0]["program"]
    renamed = copy.deepcopy(program)
    entity_map = {"goal": "target_object"}
    for entity in renamed["entities"]:
        entity["entity_id"] = entity_map.get(
            entity["entity_id"], entity["entity_id"])
    for stage in renamed["stages"]:
        for predicate in stage["predicates"]:
            predicate["entities"] = [
                entity_map.get(item, item) for item in predicate["entities"]]
    original_contact = {
        "none": 0.1, "goal": 0.8,
        "boundary": 0.05, "movable_neighbour": 0.05,
    }
    renamed_contact = {
        "none": 0.1, "target_object": 0.8,
        "boundary": 0.05, "movable_neighbour": 0.05,
    }

    original = contact_semantic_satisfaction(program, original_contact)
    changed = contact_semantic_satisfaction(renamed, renamed_contact)

    assert sorted(original.values()) == sorted(changed.values())


def test_disturbance_dynamics_learn_contact_trigger_and_persistence():
    program = next(
        case["program"]
        for case in generate_cases(GeneratorConfig(
            seed=8, train_count=12, validation_count=1, test_count=1))
        if any(
            predicate["type"] == "disturbance_budget"
            for stage in case["program"]["stages"]
            for predicate in stage["predicates"]))
    disturbance = next(
        predicate for stage in program["stages"]
        for predicate in stage["predicates"]
        if predicate["type"] == "disturbance_budget")
    predicate_id = disturbance["predicate_id"]
    labels = [{
        "native_contact": {"identity": identity},
        "margins": {
            predicate_id: {
                "active": True,
                "normalized_margin": margin,
            },
        },
    } for identity, margin in (
        ("none", 1.0),
        ("movable_neighbour", -1.0),
        ("none", -1.0),
        ("none", -1.0),
    )]

    parameters = fit_disturbance_contact_dynamics(
        [(program, labels)], dirichlet_alpha=0.1)
    triggered = propagate_disturbance_probability(0.0, 1.0, parameters)
    untriggered = propagate_disturbance_probability(0.0, 0.0, parameters)
    persisted = propagate_disturbance_probability(
        triggered, 0.0, parameters)

    assert triggered > untriggered
    assert persisted > untriggered
    assert parameters["task_case_stage_or_predicate_ids_as_features"] is False


def test_shared_logit_calibration_uses_both_validation_labels():
    probabilities = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    labels = [0, 0, 1, 0, 1, 1]

    parameters = fit_logit_calibration(probabilities, labels)
    calibrated = [
        apply_logit_calibration(value, parameters)
        for value in probabilities]

    assert parameters["selected_on_partition"] == "validation"
    assert parameters["positive_count"] == 3
    assert parameters["validation_after"]["brier"] <= (
        parameters["validation_before"]["brier"])
    assert all(0.0 < value < 1.0 for value in calibrated)


def test_observability_calibration_uses_visible_gate_without_ids():
    probabilities = [0.1, 0.1, 0.2, 0.2, 0.7, 0.8, 0.8, 0.9]
    labels = [0, 1, 0, 1, 1, 1, 0, 1]
    measurement_used = [True, False, True, False, True, False, True, False]
    contact = [0.0, 0.9, 0.0, 0.8, 0.2, 0.9, 0.1, 1.0]

    parameters = fit_observability_logit_calibration(
        probabilities, labels, measurement_used, contact)
    visible = apply_disturbance_calibration(
        0.2, parameters,
        entity_motion_belief={
            "measurement_used": True,
            "bound_entity_contact_probability": 1.0,
        })
    occluded = apply_disturbance_calibration(
        0.2, parameters,
        entity_motion_belief={
            "measurement_used": False,
            "bound_entity_contact_probability": 1.0,
        })

    assert parameters["selected_on_partition"] == "validation"
    assert parameters["conditional_parameter_count"] == 1
    assert parameters["task_case_stage_or_predicate_ids_as_features"] is False
    assert occluded > visible
    assert parameters["validation_after"]["brier"] <= (
        parameters["validation_before"]["brier"])
