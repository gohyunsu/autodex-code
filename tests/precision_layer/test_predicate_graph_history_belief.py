import numpy as np

from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.predicate_graph_history_belief import (
    RELATION_NAMES,
    _prediction_arrays,
    graph_model,
    predicate_relation_matrices,
)


def test_predicate_relations_are_equivariant_to_identifier_renaming():
    program = generate_cases(GeneratorConfig(
        seed=8, train_count=3, validation_count=1, test_count=1))[0]["program"]
    order = tuple(
        predicate["predicate_id"]
        for stage in program["stages"] for predicate in stage["predicates"])
    first = predicate_relation_matrices(program, order)

    rename = {value: f"renamed_{index}" for index, value in enumerate(order)}
    renamed = {
        **program,
        "stages": [{
            **stage,
            "terminal_success": [rename[value]
                                 for value in stage["terminal_success"]],
            "predicates": [{
                **predicate,
                "predicate_id": rename[predicate["predicate_id"]],
                "activation": ({
                    **predicate["activation"],
                    "depends_on": [rename[value] for value in
                                   predicate["activation"].get(
                                       "depends_on", ())],
                } if predicate.get("activation") else predicate.get("activation")),
            } for predicate in stage["predicates"]],
        } for stage in program["stages"]],
    }
    second = predicate_relation_matrices(
        renamed, tuple(rename[value] for value in order))

    assert first.shape[0] == len(RELATION_NAMES)
    assert np.array_equal(first, second)


def test_graph_model_is_equivariant_to_predicate_permutation():
    import torch

    torch.manual_seed(2)
    model = graph_model(torch, input_size=7, hidden_size=8)
    values = torch.randn(5, 4, 7)
    relations = torch.rand(len(RELATION_NAMES), 4, 4)
    relations = relations / relations.sum(dim=2, keepdim=True)
    first = model(values, relations)
    permutation = torch.tensor([2, 0, 3, 1])
    second = model(
        values[:, permutation],
        relations[:, permutation][:, :, permutation])
    inverse = torch.argsort(permutation)

    assert torch.allclose(first, second[:, inverse], atol=1e-6, rtol=1e-6)


def test_violation_uses_active_conditional_margin_not_independent_marginal():
    # Inactive state is safely positive; active state is violated.  A nearly
    # certain active posterior must therefore yield high violation risk.
    output = np.zeros((1, 1, 5), dtype=np.float64)
    output[0, 0, 0] = 5.0
    output[0, 0, 1] = -2.0
    output[0, 0, 2] = -5.0
    output[0, 0, 3] = -2.0
    output[0, 0, 4] = 8.0

    _, _, active, violation = _prediction_arrays(
        output, np.zeros((1, 1)), residual_mean=0.0,
        residual_std=1.0, margin_std_floor=0.01)

    assert active[0, 0] > 0.99
    assert violation[0, 0] > 0.99
