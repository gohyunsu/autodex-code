"""Frozen request/response boundary for semantic constraint compilation.

The language/vision-language model is deliberately restricted to translating
an instruction and a supplied scene inventory into a constraint program.  It
does not estimate physical state and it does not issue robot actions.  This
module makes that boundary executable without depending on a particular model
provider.
"""

from __future__ import annotations

import copy
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator, FormatChecker

from .compiler_metrics import ALLOWED_PRIMITIVES, validate_compiled_program
from .program import ProgramValidationError


REPOSITORY = Path(__file__).resolve().parents[1]
PROGRAM_SCHEMA_PATH = (
    REPOSITORY
    / "demo/precision-insertion/config/precision_constraint_program.schema.json"
)
REQUEST_SCHEMA_PATH = (
    REPOSITORY
    / "demo/precision-insertion/config/precision_constraint_compiler_request.schema.json"
)

PROMPT_REVISION = "constraint_compiler_prompt_v1"
SYSTEM_PROMPT = (
    "Compile the instruction and supplied scene entities into one "
    "precision_constraint_program_v1 JSON object. Use only supplied entity "
    "IDs and the listed predicate/evaluator pairs. Represent the required "
    "geometric, contact, disturbance, and path constraints and their stage "
    "order. Return JSON only. Do not emit robot actions, numeric corrections, "
    "named skills, task IDs, or unsupported predicates. Do not invent "
    "entities. If the instruction is underspecified, encode only the "
    "constraints explicitly supported by the input."
)

ROLES = {
    "manipulated",
    "target",
    "environment",
    "robot",
    "tool",
    "other",
}
STATE_SOURCES = {
    "fixed_calibration",
    "online_estimate",
    "robot_kinematics",
}


class CompilerRequestError(ValueError):
    """Raised when a compiler request violates the frozen input contract."""


class CompilerResponseError(ValueError):
    """Raised when a raw model response is not an accepted compiled program."""


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _request_hash(payload: Mapping[str, Any]) -> str:
    return sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _available_primitives() -> list[dict[str, str]]:
    return [
        {"type": kind, "evaluator": evaluator}
        for kind, evaluator in sorted(ALLOWED_PRIMITIVES)
    ]


def _normalise_scene_entities(
    scene_entities: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(scene_entities, (str, bytes)) or not isinstance(
        scene_entities, Sequence
    ):
        raise CompilerRequestError("scene_entities must be a sequence")
    if len(scene_entities) < 2:
        raise CompilerRequestError("at least two scene entities are required")

    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    allowed_keys = {"entity_id", "role", "geometry", "state_source"}
    for index, entity in enumerate(scene_entities):
        if not isinstance(entity, Mapping):
            raise CompilerRequestError(
                f"scene entity {index} must be an object"
            )
        unknown = set(entity) - allowed_keys
        if unknown:
            raise CompilerRequestError(
                f"scene entity {index} has unsupported fields: {sorted(unknown)}"
            )
        entity_id = entity.get("entity_id")
        role = entity.get("role")
        state_source = entity.get("state_source")
        if not isinstance(entity_id, str) or not entity_id.strip():
            raise CompilerRequestError("entity_id must be a non-empty string")
        if entity_id in seen:
            raise CompilerRequestError(f"duplicate entity_id: {entity_id}")
        if role not in ROLES:
            raise CompilerRequestError(
                f"unsupported role for {entity_id}: {role!r}"
            )
        if state_source not in STATE_SOURCES:
            raise CompilerRequestError(
                f"unsupported state_source for {entity_id}: {state_source!r}"
            )
        geometry = copy.deepcopy(entity.get("geometry"))
        if geometry is not None:
            if not isinstance(geometry, Mapping):
                raise CompilerRequestError(
                    f"geometry for {entity_id} must be null or a file reference"
                )
            if set(geometry) != {"path", "sha256"}:
                raise CompilerRequestError(
                    f"geometry for {entity_id} requires only path and sha256"
                )
            if not isinstance(geometry["path"], str) or not geometry["path"]:
                raise CompilerRequestError(
                    f"geometry path for {entity_id} must be non-empty"
                )
            digest = geometry["sha256"]
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise CompilerRequestError(
                    f"geometry sha256 for {entity_id} is invalid"
                )
        seen.add(entity_id)
        result.append({
            "entity_id": entity_id,
            "role": role,
            "geometry": geometry,
            "state_source": state_source,
        })
    return result


def _normalise_scene_geometry(
    scene_geometry: Sequence[Mapping[str, Any]] | None,
    entity_ids: set[str],
) -> list[dict[str, Any]]:
    if scene_geometry is None:
        return []
    if isinstance(scene_geometry, (str, bytes)) or not isinstance(
        scene_geometry, Sequence
    ):
        raise CompilerRequestError("scene_geometry must be a sequence")

    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(scene_geometry):
        if not isinstance(item, Mapping) or set(item) != {
            "entity_id",
            "descriptor",
        }:
            raise CompilerRequestError(
                f"scene geometry {index} requires only entity_id and descriptor"
            )
        entity_id = item.get("entity_id")
        descriptor = item.get("descriptor")
        if entity_id not in entity_ids:
            raise CompilerRequestError(
                f"scene geometry references unknown entity: {entity_id!r}"
            )
        if entity_id in seen:
            raise CompilerRequestError(
                f"duplicate scene geometry for entity: {entity_id}"
            )
        if not isinstance(descriptor, Mapping):
            raise CompilerRequestError(
                f"geometry descriptor for {entity_id} must be an object"
            )
        seen.add(entity_id)
        result.append({
            "entity_id": entity_id,
            "descriptor": copy.deepcopy(dict(descriptor)),
        })
    return result


def _messages(input_payload: Mapping[str, Any], output_schema: Mapping) -> list[dict]:
    user_payload = {
        "instruction": input_payload["instruction"],
        "scene_entities": input_payload["scene_entities"],
        "scene_geometry": input_payload["scene_geometry"],
        "frozen_primitives": input_payload["available_primitives"],
        "output_schema": output_schema,
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                user_payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
        },
    ]


def build_constraint_compiler_request(
    instruction: str,
    scene_entities: Sequence[Mapping[str, Any]],
    scene_geometry: Sequence[Mapping[str, Any]] | None = None,
) -> dict:
    """Build a deterministic, provider-independent compiler request."""

    if not isinstance(instruction, str) or not instruction.strip():
        raise CompilerRequestError("instruction must be a non-empty string")
    entities = _normalise_scene_entities(scene_entities)
    geometry = _normalise_scene_geometry(
        scene_geometry, {entity["entity_id"] for entity in entities}
    )
    input_payload = {
        "instruction": instruction.strip(),
        "scene_entities": entities,
        "scene_geometry": geometry,
        "available_primitives": _available_primitives(),
    }
    output_schema = _load_json(PROGRAM_SCHEMA_PATH)
    request_without_hash = {
        "schema": "precision_constraint_compiler_request_v1",
        "prompt_revision": PROMPT_REVISION,
        "input": input_payload,
        "output_schema": output_schema,
        "messages": _messages(input_payload, output_schema),
    }
    request = dict(request_without_hash)
    request["request_sha256"] = _request_hash(request_without_hash)
    validate_constraint_compiler_request(request)
    return request


def validate_constraint_compiler_request(request: Mapping[str, Any]) -> None:
    """Validate schema, hash and frozen prompt/vocabulary contents."""

    try:
        Draft202012Validator(_load_json(REQUEST_SCHEMA_PATH)).validate(request)
    except Exception as error:
        raise CompilerRequestError(f"invalid compiler request schema: {error}") from error

    if request.get("prompt_revision") != PROMPT_REVISION:
        raise CompilerRequestError("unsupported compiler prompt revision")
    input_payload = request["input"]
    entities = _normalise_scene_entities(input_payload["scene_entities"])
    geometry = _normalise_scene_geometry(
        input_payload["scene_geometry"],
        {entity["entity_id"] for entity in entities},
    )
    if entities != input_payload["scene_entities"]:
        raise CompilerRequestError("scene_entities are not canonical")
    if geometry != input_payload["scene_geometry"]:
        raise CompilerRequestError("scene_geometry is not canonical")
    if input_payload["available_primitives"] != _available_primitives():
        raise CompilerRequestError("compiler request changed the frozen vocabulary")
    output_schema = _load_json(PROGRAM_SCHEMA_PATH)
    if request["output_schema"] != output_schema:
        raise CompilerRequestError("compiler request changed the output schema")
    expected_messages = _messages(input_payload, output_schema)
    if request["messages"] != expected_messages:
        raise CompilerRequestError("compiler request changed the frozen prompt")

    unsigned = {key: copy.deepcopy(value) for key, value in request.items()
                if key != "request_sha256"}
    if request["request_sha256"] != _request_hash(unsigned):
        raise CompilerRequestError("compiler request hash mismatch")


def parse_constraint_compiler_response(
    raw_text: str,
    request: Mapping[str, Any],
) -> dict:
    """Parse one strict JSON response and enforce the frozen compiler contract.

    Markdown fences, prose, partial JSON and task-specific repair are rejected.
    The returned value is a validated program, not a robot action.
    """

    validate_constraint_compiler_request(request)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise CompilerResponseError("compiler response must be non-empty text")

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    try:
        program = json.loads(raw_text, parse_constant=reject_constant)
    except (json.JSONDecodeError, ValueError) as error:
        raise CompilerResponseError(
            "compiler response must contain one strict JSON object only"
        ) from error
    if not isinstance(program, dict):
        raise CompilerResponseError("compiler response JSON must be an object")

    try:
        Draft202012Validator(
            request["output_schema"], format_checker=FormatChecker()
        ).validate(program)
        scene_entities = {
            entity["entity_id"]: entity
            for entity in request["input"]["scene_entities"]
        }
        validate_compiled_program(
            program,
            {
                entity_id: entity["role"]
                for entity_id, entity in scene_entities.items()
            },
        )
        for entity in program["entities"]:
            supplied = scene_entities[entity["entity_id"]]
            if entity["geometry"] != supplied["geometry"]:
                raise ProgramValidationError(
                    f"compiler changed geometry for entity {entity['entity_id']}"
                )
            if entity["state_source"] != supplied["state_source"]:
                raise ProgramValidationError(
                    f"compiler changed state_source for entity {entity['entity_id']}"
                )
        if any(
            stage.get("available_action_primitives")
            for stage in program["stages"]
        ):
            raise ProgramValidationError(
                "semantic compiler must not emit robot action primitives"
            )
    except Exception as error:
        raise CompilerResponseError(f"invalid compiled program: {error}") from error
    return copy.deepcopy(program)
