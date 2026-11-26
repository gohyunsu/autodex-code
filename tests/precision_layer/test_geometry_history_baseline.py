import copy

import numpy as np

from precision_layer.generator import GeneratorConfig, generate_cases
from precision_layer.geometry_history_baseline import (
    _dynamic,
    _predicate_static,
    feature_names,
)


def _program():
    return generate_cases(GeneratorConfig(
        seed=3, train_count=3, validation_count=1, test_count=1))[0]["program"]


def test_features_do_not_encode_program_case_or_predicate_identifier():
    program = _program()
    predicate = program["stages"][0]["predicates"][0]
    first = _predicate_static(program, predicate["predicate_id"])
    renamed = copy.deepcopy(program)
    renamed["program_id"] = "unrelated_identifier"
    renamed["human_description"] = "a named task that must not select a head"
    second = _predicate_static(renamed, predicate["predicate_id"])

    assert np.array_equal(first, second)
    assert not any("program_id" in name or "predicate_id" in name
                   for name in feature_names())


def test_declared_feature_names_match_static_and_dynamic_vector():
    program = _program()
    predicate = program["stages"][0]["predicates"][0]
    static = _predicate_static(program, predicate["predicate_id"])
    dynamic, context = _dynamic({
        "timestamp_s": 0.1,
        "base_action": {
            "kind": "cartesian_delta", "values": [0.01, 0.0, 0.0]},
        "vision": {
            "entity_hypotheses": [
                {"entity_id": "payload", "hypotheses": [{}, {}]},
                {"entity_id": "goal", "hypotheses": [{}]},
            ],
            "synchronized": True,
        },
        "proprioception": {
            "q": [0.0] * 7, "dq": [0.1] * 7,
            "tracking_error": None, "joint_torque": [0.2] * 7,
        },
    }, {
        "normalized_margin_mean": 0.3,
        "normalized_margin_std": 0.2,
        "probability_active": 0.8,
        "probability_violation": 0.1,
    }, previous_time=0.08,
       constraint_entity_id=None, constraint_entity_reference=None)

    assert len(feature_names()) == len(static) + len(dynamic)
    assert np.isfinite(np.concatenate([static, dynamic])).all()
    assert context is None


def test_missing_action_and_proprioception_are_explicit_features():
    dynamic, context = _dynamic({
        "timestamp_s": 0.0,
        "base_action": None,
        "vision": {"entity_hypotheses": [], "synchronized": False},
        "proprioception": None,
    }, {
        "normalized_margin_mean": 0.0,
        "normalized_margin_std": 1.0,
        "probability_active": 0.5,
        "probability_violation": 0.5,
    }, previous_time=None,
       constraint_entity_id=None, constraint_entity_reference=None)

    assert np.isfinite(dynamic).all()
    dynamic_names = feature_names()[-len(dynamic):]
    by_name = dict(zip(dynamic_names, dynamic))
    assert by_name["proprioception_present"] == 0.0
    assert by_name["delta_time_s"] == 0.0
    assert context is None


def test_constraint_entity_measurement_is_a_raw_history_feature():
    dynamic, context = _dynamic({
        "timestamp_s": 0.0,
        "base_action": None,
        "vision": {
            "entity_hypotheses": [{
                "entity_id": "neighbour",
                "hypotheses": [{
                    "translation_m": [0.11, 0.2, 0.3],
                    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "covariance_diagonal": [1e-6] * 6,
                    "weight": 1.0,
                }],
            }],
            "synchronized": True,
        },
        "proprioception": None,
    }, {
        "normalized_margin_mean": 0.0,
        "normalized_margin_std": 1.0,
        "probability_active": 0.5,
        "probability_violation": 0.5,
    }, previous_time=None, constraint_entity_id="neighbour",
       constraint_entity_reference=np.asarray([0.1, 0.2, 0.3]))

    dynamic_names = feature_names()[-len(dynamic):]
    by_name = dict(zip(dynamic_names, dynamic))
    assert np.isclose(by_name["constraint_entity_dx"], 0.01)
    assert by_name["constraint_entity_visible"] == 1.0
    assert context == {"entity_id": "neighbour", "measurement_used": True}
