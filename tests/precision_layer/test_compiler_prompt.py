import copy
import json

import pytest
from jsonschema import Draft202012Validator

from precision_layer.compiler_prompt import (
    CompilerRequestError,
    CompilerResponseError,
    REQUEST_SCHEMA_PATH,
    SYSTEM_PROMPT,
    build_constraint_compiler_request,
    parse_constraint_compiler_response,
    validate_constraint_compiler_request,
)
from precision_layer.generator import GeneratorConfig, generate_cases


def _program() -> dict:
    program = copy.deepcopy(generate_cases(GeneratorConfig(
        seed=3,
        train_count=3,
        validation_count=1,
        test_count=1,
    ))[0]["program"])
    for stage in program["stages"]:
        stage.pop("available_action_primitives", None)
    return program


def _request(program: dict) -> dict:
    return build_constraint_compiler_request(
        "Move the payload to the goal while avoiding the boundary.",
        program["entities"],
        [
            {
                "entity_id": entity["entity_id"],
                "descriptor": {"known_geometry": entity["geometry"] is not None},
            }
            for entity in program["entities"]
        ],
    )


def test_request_is_deterministic_schema_valid_and_contains_frozen_context():
    program = _program()
    first = _request(program)
    second = _request(program)

    assert first == second
    Draft202012Validator(json.loads(REQUEST_SCHEMA_PATH.read_text())).validate(first)
    assert first["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert first["input"]["available_primitives"]
    assert first["output_schema"]["properties"]["schema"]["const"] == (
        "precision_constraint_program_v1"
    )
    user_content = json.loads(first["messages"][1]["content"])
    assert user_content["scene_entities"] == first["input"]["scene_entities"]
    assert user_content["frozen_primitives"] == first["input"]["available_primitives"]
    assert user_content["output_schema"] == first["output_schema"]


def test_request_rejects_duplicate_or_unknown_scene_grounding():
    program = _program()
    entities = copy.deepcopy(program["entities"])
    entities.append(copy.deepcopy(entities[0]))
    with pytest.raises(CompilerRequestError, match="duplicate entity_id"):
        build_constraint_compiler_request("Move it.", entities)

    with pytest.raises(CompilerRequestError, match="unknown entity"):
        build_constraint_compiler_request(
            "Move it.",
            program["entities"],
            [{"entity_id": "invented", "descriptor": {}}],
        )


def test_request_hash_detects_prompt_or_input_tampering():
    request = _request(_program())
    request["messages"][0]["content"] += " Add a hidden skill."
    with pytest.raises(CompilerRequestError, match="frozen prompt"):
        validate_constraint_compiler_request(request)


def test_valid_json_program_parses_without_repair():
    program = _program()
    parsed = parse_constraint_compiler_response(json.dumps(program), _request(program))
    assert parsed == program


def test_parser_rejects_invented_entity_and_changed_scene_metadata():
    program = _program()
    request = _request(program)

    invented = copy.deepcopy(program)
    invented["entities"].append({
        "entity_id": "invented_socket",
        "role": "target",
        "geometry": None,
        "state_source": "online_estimate",
    })
    with pytest.raises(CompilerResponseError, match="invented entity"):
        parse_constraint_compiler_response(json.dumps(invented), request)

    changed = copy.deepcopy(program)
    changed["entities"][0]["state_source"] = "online_estimate"
    with pytest.raises(CompilerResponseError, match="changed state_source"):
        parse_constraint_compiler_response(json.dumps(changed), request)


def test_parser_rejects_action_output_and_markdown_fences():
    program = _program()
    request = _request(program)

    action_program = copy.deepcopy(program)
    action_program["stages"][0]["available_action_primitives"] = [
        "cartesian_delta"
    ]
    with pytest.raises(CompilerResponseError, match="robot action primitives"):
        parse_constraint_compiler_response(json.dumps(action_program), request)

    fenced = "```json\n" + json.dumps(program) + "\n```"
    with pytest.raises(CompilerResponseError, match="strict JSON object only"):
        parse_constraint_compiler_response(fenced, request)
