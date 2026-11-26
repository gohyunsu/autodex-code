# Structural-v3 corpus for manipulation-wide precision constraints

Date: 2026-11-27
Status: R0 structural evidence; R1 not passed

## 1. Why this corpus exists

The previous primitive corpus was too narrow to test a manipulation-wide
claim.  Every program had at most two environment entities, development used
only three graph families, test used one graph family, and contact counterpart
roles were effectively fixed.  An estimator could therefore exploit a small
state-machine prior even without receiving a task ID.

Structural-v3 changes the unit of data from a named task to a variable-size
constraint program.  A precision-critical interval is represented by:

- rigid entities and their roles;
- staged geometric/contact predicates;
- predicate activation dependencies;
- normalized physical tolerances;
- permitted residual action primitives;
- a frozen interaction-mode vocabulary.

Insertion, close-proximity extraction, narrow-gap transport, disturbance-
sensitive placement and guided contact are not emitted as labels or selected
as controller branches.  They are possible physical manifestations of the
same graph vocabulary.

## 2. Frozen structural contract

The generator is
`precision_layer/compositional_program_generator.py`; the command-line entry
point is
`scripts/precision_layer/generate_compositional_program_corpus.py`.

It emits the existing `precision_constraint_program_v1` schema with:

- 1 manipulated payload and 1 goal entity;
- 1--3 boundary entities;
- 1--3 movable-neighbour entities;
- `pose_equality`, `signed_clearance`, `required_contact`,
  `forbidden_contact`, `disturbance_budget` and `path_manifold` predicates;
- `cartesian_delta`, `tangent_delta` and `guarded_delta` action primitives;
- contact modes `separation`, `impact`, `sticking`, `sliding` and `transfer`.

The contact mode declaration is a hypothesis space, not a simulator label or
a deployable estimator.  Privileged mode supervision and deployment-visible
observations remain an R1/R2 requirement.

## 3. Zero-shot split

Development programs contain six composition families.  Test programs contain
three complete held-out stage/activation topologies.  Test simultaneously uses
held-out geometry-family, layout-generator and upstream-policy-class strings.
The audit rejects:

- geometry-family overlap (Z1);
- layout-generator overlap (Z2);
- upstream-policy overlap (Z3);
- any train/test graph that becomes isomorphic after arbitrary entity, stage
  and predicate identifier renaming (Z4);
- a predicate/evaluator primitive that appears only at test time.

Identifiers and task names are not estimator inputs.  Entity cardinality is
varied on both sides of the split, so number of entities alone is not the
intended composition cue.

## 4. Reproduced result

Command:

```bash
PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/generate_compositional_program_corpus.py \
  /tmp/precision_compositional_v3_20261127

PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  -m precision_layer.audit \
  /tmp/precision_compositional_v3_20261127/index.json
```

| Partition | Cases | Entities | Predicates | Non-isomorphic graphs |
| --- | ---: | ---: | ---: | ---: |
| Train | 48 | 4--8 | 2--6 | 28 |
| Validation | 12 | 4--8 | 2--7 | 11 |
| Test | 24 | 6--8 | 5--9 | 12 |

The split audit returned zero violations.  All six frozen
predicate/evaluator primitives occur in training.  The generated manifest is
explicitly marked `passes_R0: true` and `passes_R1: false`.

## 5. What this result does and does not establish

It establishes that a task-ID-free, variable-size constraint representation
and a non-isomorphic composition split can be generated and audited.  This
removes a structural blocker before collecting expensive physics and robot
data.

It does **not** establish that constraint belief is identifiable, useful for
control, or transferable in the physical world.  R1 still requires:

1. validated mesh-family instances and exact/validated clearances;
2. physics trajectories with rotation, collision and movable-object response;
3. privileged predicate, contact counterpart and interaction-mode labels;
4. deployment-visible image, pose, proprioception and wrench histories kept
   separate from privileged labels;
5. at least two independently implemented upstream policy families in
   development and a held-out policy class at test;
6. synchronized real sequences spanning more than one physical
   manifestation.

`precision_layer.compositional_mujoco` now provides the first variable-entity
physics binding, documented in
`R1_VARIABLE_ENTITY_PHYSICS_BINDING_20261127.md`.  It still uses diagnostic
primitives and uncalibrated trajectories, so the remaining sources above are
unchanged.  Another estimator architecture trained on the previous fixed-
entity corpus is not the next justified experiment.
