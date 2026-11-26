import copy
import math

import numpy as np

from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.structured_graph_belief import (
    ProbabilisticActivationGraph,
    filter_contact_sequence,
    fit_contact_dynamics,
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
