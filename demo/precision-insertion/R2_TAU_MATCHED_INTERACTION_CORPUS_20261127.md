# R2-tau: matched interaction corpus with movable no-transfer support

Date: 2026-11-27
Status: deterministic physics/support evidence; estimator evaluation pending

## Decision addressed

Physics revision v2 introduced real sticking and sliding, but movable contact
without transfer occurred only 5 times in train, 0 times in validation and 2
times in test.  That was non-zero support, not a defensible learning set.

Revision v3 adds a distinct, physically specified shallow-touch segment for a
movable entity that must not be disturbed.  It retains the deeper push segment
for declared disturbance interactions.  Both use the same entity geometry and
MuJoCo contact model; the difference is the task-program-indexed interaction
intent, not a task name or a post-hoc class label.

## Physical construction

```text
fixed contact or intended transfer penetration: 0.5 mm
movable gentle-touch penetration:               0.1 mm
sticking threshold:                             0.01 mm
transfer threshold:                             0.01 mm
```

The shallow contact remains a native MuJoCo contact.  At five 2 ms physics
steps per waypoint it gives observable contact while keeping the counterpart
below the unchanged 10 um transfer threshold.  The fixed-contact
onset--dwell--tangential-slide segment from revision v2 is unchanged.

## Independent corpus

After a local contact-depth probe, the generator was frozen as
`compositional_mujoco_v3_matched_interactions`.  A new 84-case corpus was
generated with seed 97, not by editing revision-v2 labels:

```text
physics:
  /tmp/precision_compositional_physics_v3_20261127
observations:
  /tmp/precision_compositional_observations_v3_20261127
interaction modes:
  /tmp/precision_compositional_interaction_modes_v4_20261127
```

The commands and observation corruption settings are identical to the
revision-v2 report except for the new paths and seed 97.

## Support results

| Factor | Train | Validation | Joint-held-out test |
| --- | ---: | ---: | ---: |
| separation | 2,607 | 659 | 1,077 |
| contact onset | 94 | 21 | 126 |
| sustained contact | 227 | 52 | 261 |
| sticking | **45** | **8** | **52** |
| sliding | 276 | 65 | 335 |
| static counterpart contact | 151 | 24 | 180 |
| movable contact without transfer | **21** | **3** | **19** |
| movable contact with transfer | 149 | 46 | 188 |

Sticking remains exact zero-relative-motion contact.  Sliding remains
millimetres away from the 0.01 mm threshold:

| Partition | Sliding minimum | Sliding median | Sliding 90th percentile |
| --- | ---: | ---: | ---: |
| train | 1.623 mm | 4.000 mm | 19.295 mm |
| validation | 1.685 mm | 4.031 mm | 19.619 mm |
| test | 1.437 mm | 4.000 mm | 19.669 mm |

Every declared non-trivial factor now has support in every partition.  The
minority classes remain intentionally reported rather than balanced by label
resampling.

## Determinism

A complete second run with the same seed and arguments produced identical
content aggregates:

```text
physics labels (84):
  da1053a89c891b3f67711c49f2e4332194656c7910a869d1bf0801161146363a
physics trajectories (84):
  6d6aff8f899dd8ba730e7e01a2d295c5e72d2503ba650cf7abbb6d3a1472fc18
deployment observations (84):
  cee1c16c8e1ce773feb0ca7f41b52f9a9949f7ceec6eb277afa075fdaae5ab3d
interaction-mode sidecars (84):
  63690f20b9dc505cc76b99ce2cd8b3a7fb643495bf8b3a58f044b719532c5d25
```

## Scientific boundary

This closes a support defect; it does not establish the belief hypothesis.
The modes are still simulator-privileged labels, primitive dynamics are not
calibrated and the gentle-touch construction is only one manifestation of
no-transfer contact.  R1 and R2 therefore remain failed.

The next admitted experiment is a variable-support interaction-factor
estimator trained only on deployment-visible histories.  It must be compared
with point-state and matched raw-history baselines on the unopened model
selection protocol, and it must report per-factor calibration rather than
only aggregate accuracy.
