# R2-sigma: interaction-mode-complete compositional corpus revision

Date: 2026-11-27
Status: deterministic physics/support evidence for revision v2; superseded for
current support by `R2_TAU_MATCHED_INTERACTION_CORPUS_20261127.md`

## Purpose

The first compositional corpus contained contact onset, sustained contact and
movable-object transfer, but every contact sample was sliding.  Training an
interaction-mode belief on that corpus was therefore inadmissible.  This
revision changes the physical trajectories rather than relaxing the 10 um
sticking threshold or relabelling existing motion.

This is a manipulation-wide intervention.  It does not add insertion,
extraction or placement branches.  It adds reusable physical interaction
segments to the same task-label-free constraint programs.

## Generator change

Physics generator revision:

```text
compositional_mujoco_v2_interaction_segments
```

For every fixed counterpart selected by a declared pair constraint, the
generator now executes a matched segment with one unchanged contact identity:

1. contact onset at a fixed SE(3) pose;
2. an identical SE(3) dwell, producing sustained sticking; and
3. a 4 mm tangential translation at the same normal penetration, producing
   sustained sliding.

Payload orientation is held constant through the segment.  Movable
disturbance counterparts retain their normal push segment, preserving
counterpart transfer.  A required goal contact receives the same
onset--dwell--slide construction after pose equality has first been satisfied.

The corpus still has 61 waypoints per sequence.  The contact labels are
derived afterward from privileged MuJoCo states; the trajectory does not
write a mode label into observations.

## Independent corpus command

The revision was frozen after a 21-case development smoke test.  A separate
84-case corpus was then generated with seed 73:

```bash
PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/generate_compositional_physics_corpus.py \
  /tmp/precision_compositional_physics_v2_20261127 \
  --seed 73 --train-count 48 --validation-count 12 --test-count 24 \
  --physics-steps-per-waypoint 5

PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/generate_observation_corpus.py \
  /tmp/precision_compositional_physics_v2_20261127 \
  /tmp/precision_compositional_observations_v2_20261127 \
  --seed 73 --view-count 4 --view-dropout-probability 0.1 \
  --include-environment-entities \
  --environment-entity-dropout-probability 0.05 \
  --environment-entity-blackout-count 1 \
  --environment-entity-blackout-length-samples 8 \
  --sample-period-s 0.02

PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/export_compositional_interaction_modes.py \
  /tmp/precision_compositional_observations_v2_20261127 \
  /tmp/precision_compositional_interaction_modes_v3_20261127
```

## Support audit

The original thresholds remain unchanged:

```text
sticking: relative motion <= 1e-5 m
transfer: movable-counterpart motion > 1e-5 m
```

| Factor | Train | Validation | Joint-held-out test |
| --- | ---: | ---: | ---: |
| separation | 2,607 | 631 | 1,013 |
| contact onset | 92 | 26 | 138 |
| sustained contact | 229 | 75 | 313 |
| sticking | **35** | **8** | **60** |
| sliding | 286 | 93 | 391 |
| static counterpart contact | 152 | 42 | 233 |
| movable contact without transfer | 5 | 0 | 2 |
| movable contact with transfer | 164 | 59 | 216 |

All sticking samples have exactly 0 mm relative translation.  Sliding remains
well separated from the threshold:

| Partition | Sliding minimum | Sliding median | Sliding 90th percentile |
| --- | ---: | ---: | ---: |
| train | 1.635 mm | 4.924 mm | 19.386 mm |
| validation | 1.676 mm | 4.000 mm | 19.940 mm |
| test | 1.443 mm | 4.061 mm | 18.878 mm |

Thus sticking was created by a physical zero-relative-motion segment, not by
redefining millimetre-scale sliding.

The train split has non-zero support for every declared nontrivial factor.
However, five no-transfer samples are not enough to claim balanced or
statistically adequate mode learning, and validation has no no-transfer
sample.  The support gap is reduced, not solved completely.

## Determinism

The full generation/export sequence was repeated independently.  The
following ordered aggregate hashes match across both runs:

```text
physics labels (84):
  194d67951561ca6dca7bfb2bb7b0cc7f97e56f7613961f997b5aa20771fb8da6
physics trajectories (84):
  1e45c1c569b19878539901b70330c4db2c68184f8ccfda3d04f82d2f7ea07ab0
deployment observations (84):
  7e72cac025bbb0de0fe7be2f7cf4ee3dbaaf619d5165d63a521c8db932528ddd
interaction-mode sidecars (84):
  66d45e4eaef7294dd82a213c83ee0b1a4f460b1d80630702a286b91e265b2492
```

Program documents contain creation timestamps, so their byte hashes are not
expected to match.  Their generated trajectories, physics labels,
observations and interaction labels do match.

## Decision

Interaction-mode learning is now admissible for separation, onset,
sustained contact, sticking, sliding, static contact and transfer.  R2 still
does not pass: the mode estimator has not been trained, no-transfer support is
sparse, simulation observations are uncalibrated and no synchronized real
cross-manifestation histories exist.

The next evidence step is a matched variable-support mode estimator evaluated
against point-state and raw-history baselines.  Before treating no-transfer as
a headline factor, the generator must also create a better-balanced gentle
touch/withdraw segment in train and validation without changing the physical
threshold.
