# Variable-entity physics binding for precision constraint programs

Date: 2026-11-27
Status: executable R1 precursor; R1 not passed

## 1. Purpose

Structural-v3 removed task labels and introduced variable entity/constraint
graphs, but the previous MuJoCo generator still hard-coded one `boundary` and
one `movable_neighbour`.  It could not execute the new program contract.

`precision_layer.compositional_mujoco` now compiles entity IDs directly from
predicate scopes into MuJoCo bodies, geoms and evidence bindings.  There is no
dispatch on insertion, extraction, placement or any other task name.

## 2. Executable contract

For every structural-v3 case, the backend creates:

- one free rigid payload with a train/test-disjoint primitive family;
- a metric target frame and contact support only when required contact is
  declared;
- one to three independently named static boundaries;
- one to three independently named free movable entities;
- a 61-waypoint SE(3) nominal trajectory from the declared policy class;
- exact MuJoCo bindings for every declared pose, clearance, contact,
  disturbance and path-manifold predicate;
- privileged margin, stage activation, exact contact counterpart, wrench and
  movable-entity pose labels.

The trajectory generator deliberately excites both sides of every predicate
in every partition.  This is system-identification support, not a runtime
success/failure rule.  A virtual pose goal has collision disabled; it produces
native contact only when `required_contact(payload, goal)` is declared.

Development payloads use sphere, box and cylinder primitives.  Held-out test
payloads use capsule, ellipsoid and composite-cross primitives.  Their actual
MuJoCo shape kinds—not merely family strings—are disjoint.

## 3. Reproduction

```bash
PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/generate_compositional_physics_corpus.py \
  /tmp/precision_compositional_physics_v1_20261127 \
  --physics-steps-per-waypoint 2

PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  -m precision_layer.audit \
  /tmp/precision_compositional_physics_v1_20261127/index.json
```

The default run produced 84 worlds and 5,124 privileged waypoints.  The split
audit returned zero violations.

Native contact waypoints:

| Counterpart | Count |
| --- | ---: |
| `goal` | 26 |
| `boundary_0/1/2` | 48 / 39 / 19 |
| `movable_0/1/2` | 199 / 165 / 85 |
| no payload contact | 4,543 |

Predicate support in training:

| Predicate | Active satisfied | Active violated | Cases with violation |
| --- | ---: | ---: | ---: |
| pose equality | 48 | 2,864 | 48 |
| signed clearance | 1,719 | 50 | 16 |
| required contact | 8 | 13 | 7 |
| forbidden contact | 1,108 | 51 | 8 |
| disturbance budget | 1,170 | 599 | 16 |
| path manifold | 480 | 8 | 8 |

Validation and held-out test also contain satisfied and violated active
samples for every predicate type that appears in the partition.  The complete
counts are stored in `physics_manifest.json` and the checked-in result summary.

## 4. Scientific boundary

This result proves that variable constraint graphs are executable and that
the new split has non-degenerate physical margin/contact support.  It does not
prove generalizable belief estimation or control.  The manifest remains
`passes_R1: false` because it still lacks:

1. validated mesh-family geometry rather than diagnostic primitives;
2. calibrated camera, robot, friction and compliance models;
3. privileged interaction-mode labels for separation, impact, sticking,
   sliding and transfer;
4. genuinely independent planner, imitation/diffusion and VLA upstream-policy
   implementations rather than trajectory-style strings;
5. synchronized real sequences across physical manifestations.

These missing sources are the next evidence target.  Estimator comparisons on
this corpus would still be diagnostics, not an RSS result.
