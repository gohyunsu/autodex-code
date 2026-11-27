# Semantic compiler protocol for task-agnostic precision execution

Date: 2026-11-27
Status: frozen evaluation contract; no trained compiler result is claimed

## 1. Role and non-role

The semantic module translates an instruction plus a supplied scene inventory
into `precision_constraint_program_v1`.  It is not the millimetre controller.
It cannot output Cartesian offsets, joint commands, a named task controller or
an executable skill ID.  The frozen metric execution layer receives the
compiled program and separately estimates constraint margins and corrections.

This boundary permits the same interface to describe alignment, narrow
passage, disturbance-sensitive motion, required or forbidden contact and
manifold following without branching on labels such as insertion, extraction
or placement.

A direct VLA action policy remains a separate baseline.  Its action prediction
must not be relabelled as constraint compilation, and compiler results must not
be presented as direct VLA control results.

## 2. Model input

Every compiler call receives only:

1. one concise English instruction;
2. a scene inventory with immutable entity IDs, roles, geometry references and
   state sources;
3. geometry references or geometric descriptors available to the method;
4. the frozen primitive/evaluator vocabulary;
5. the output JSON schema.

Task-family IDs, benchmark names, demonstrations from the held-out scene,
controller selection and privileged simulator state are excluded.  The model
may reason about semantics but must ground every predicate to supplied entity
IDs.

Example input fragment:

```json
{
  "instruction": "Move payload_0 to goal_0 through the opening without touching boundary_0 or moving neighbour_0.",
  "scene_entities": [
    {"entity_id": "payload_0", "role": "manipulated", "geometry": null, "state_source": "online_estimate"},
    {"entity_id": "goal_0", "role": "target", "geometry": null, "state_source": "fixed_calibration"},
    {"entity_id": "boundary_0", "role": "environment", "geometry": null, "state_source": "fixed_calibration"},
    {"entity_id": "neighbour_0", "role": "environment", "geometry": null, "state_source": "online_estimate"}
  ],
  "available_primitives": [
    {"type": "pose_equality", "evaluator": "relative_pose_residual"},
    {"type": "signed_clearance", "evaluator": "mesh_signed_distance"},
    {"type": "required_contact", "evaluator": "pair_contact_state"},
    {"type": "forbidden_contact", "evaluator": "pair_contact_state"},
    {"type": "disturbance_budget", "evaluator": "entity_pose_displacement"},
    {"type": "path_manifold", "evaluator": "manifold_distance"}
  ],
  "output_schema": "precision_constraint_program_v1"
}
```

## 3. Frozen prompt

System prompt:

```text
Compile the instruction and supplied scene entities into one
precision_constraint_program_v1 JSON object. Use only supplied entity IDs and
the listed predicate/evaluator pairs. Represent the required geometric,
contact, disturbance, and path constraints and their stage order. Return JSON
only. Do not emit robot actions, numeric corrections, named skills, task IDs,
or unsupported predicates. Do not invent entities. If the instruction is
underspecified, encode only the constraints explicitly supported by the input.
```

User prompt:

```text
One canonical JSON object containing:
{
  "instruction": ...,
  "scene_entities": ...,
  "scene_geometry": ...,
  "frozen_primitives": ...,
  "output_schema": ...
}
```

The same prompt is used for every physical manifestation.  Prompt tuning on
held-out evaluation scenes is forbidden.

## 4. Deterministic validation

The compiler output is accepted for evaluation only when it:

- conforms to `precision_constraint_program_v1`;
- has a valid acyclic stage graph and valid references;
- reuses supplied entity IDs without inventing entities;
- preserves each supplied entity role, geometry reference and state source;
- uses vocabulary version `v1` and a frozen `(predicate, evaluator)` pair;
- emits no non-empty `available_action_primitives`; that optional field remains
  in the general program schema for hand-authored/oracle executor programs, but
  it is outside the semantic compiler role.

Invalid programs are recorded as compiler failures.  They are not repaired by
a task-specific parser or silently replaced with an oracle program.

The implementation is:

- `precision_layer/compiler_prompt.py` for deterministic request construction,
  request hashing and strict JSON response parsing;
- `precision_layer/compiler_metrics.py`;
- `scripts/precision_layer/build_constraint_compiler_request.py`;
- `scripts/precision_layer/score_constraint_compiler.py`;
- `config/precision_constraint_compiler_request.schema.json`;
- `config/constraint_compiler_sample.schema.json`.

The request builder embeds the exact frozen system prompt, canonicalized scene
input, primitive vocabulary and complete output schema.  It is provider
independent: Gemini, a local VLM/VLA or another model receives the same two
messages.  A SHA-256 digest detects prompt or input drift.  The response parser
accepts one strict JSON object only.  Markdown fences, prose, non-standard JSON,
invented entities, changed scene metadata, unsupported predicates and action
outputs are failures rather than silently repaired outputs.

This interface does not ask the semantic model to estimate pose, velocity,
contact, force or millimetre corrections.  Those quantities belong to the
continuous mechanics belief and deterministic metric execution layer.  The
compiler specifies only *which supplied entities and constraints matter, and
in what stage order*.

## 5. Independent compiler metrics

The scorer reports:

- valid-program rate;
- exact stage/predicate graph isomorphism rate (ID-agnostic structure);
- exact grounded-program rate (structure plus supplied entity identity);
- predicate/evaluator primitive precision, recall and F1;
- predicate-to-entity grounding precision, recall and F1;
- entity-mention precision, recall and F1;
- stage-count mean absolute error;
- invalid-output error categories.

Graph isomorphism ignores arbitrary IDs.  A separate grounded predicate metric
prevents swapping two objects with the same semantic role from receiving a
perfect score.  Entity mention alone is reported only as a diagnostic. Numeric
margin estimation is deliberately not a compiler metric; it belongs to the
active-constraint belief estimator.

## 6. Execution evaluation

Four conditions isolate semantic and metric errors:

| Condition | Program | Execution state/control | Interpretation |
| --- | --- | --- | --- |
| Oracle / oracle | oracle | privileged state/controller ceiling | apparatus ceiling only |
| Oracle / proposed | oracle | proposed belief and residual layer | metric execution core |
| Compiled / proposed | model output | proposed belief and residual layer | end-to-end semantic use |
| Direct VLA | no program | VLA action policy | separate action-policy baseline |

The compiler is useful only if compiled-program execution approaches the
oracle-program result on held-out geometry, layout and known-primitive graph
composition.  A high JSON validity rate alone is not evidence of manipulation
accuracy.

## 7. Generalization split

Training and validation may expose every frozen primitive.  Test scenes hold
out geometry family, layout generator and combinations/topologies of known
primitives.  This is Z1--Z4 evaluation.  An entirely unseen predicate is Z5
and is outside the primary claim.

No test-scene demonstrations, prompt edits, gradient updates or human program
corrections are allowed in the primary result.  Those may be reported only as
separate adaptation conditions.

## 8. Current evidence boundary

The schema, frozen request/response interface, validator and offline scoring
protocol are implemented and tested.  No language/VLA model has yet generated
a benchmark corpus, no direct VLA action baseline is connected, and no
compiled program has yet driven a real robot.  Therefore R6 remains incomplete.
