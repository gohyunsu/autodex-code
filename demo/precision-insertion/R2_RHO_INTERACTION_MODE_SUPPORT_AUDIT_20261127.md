# R2-rho: factored interaction-mode support audit

Date: 2026-11-27
Status: deterministic privileged-label audit of physics revision v1; preserved
as a negative baseline and superseded for current support by
`R2_SIGMA_INTERACTION_MODE_COMPLETE_CORPUS_20261127.md`

## Purpose

The manipulation-wide hypothesis includes contact/interaction mode in the
explicit physical belief.  The current compositional corpus previously
declared an interaction-mode vocabulary but emitted no mode labels.  Training
a mode estimator without first checking physical support would turn a missing
data problem into a misleading class-imbalance result.

This audit therefore derives a separate, evaluation-only sidecar from the
already privileged MuJoCo labels.  It does not edit observations or expose
mode labels to a deployed estimator.

## Factored mode contract

A single task-specific mode name is avoided.  Each waypoint is labelled by
three reusable physical factors:

```text
contact phase:
  separation | onset | sustained

relative payload/counterpart motion:
  not_applicable | sticking | sliding

counterpart response:
  not_applicable | static | no_transfer | transfer
```

`onset` is deliberately used instead of `impact`: contact identity changing
from `none` or another entity is observable in the privileged trace, whereas
normal impact velocity was not preserved in this corpus.  Calling this event
an impact would claim evidence that is not present.

For a contacted entity, relative motion is

```text
delta_relative = delta_payload - delta_counterpart.
```

Sticking requires `||delta_relative|| <= 1e-5 m`.  Transfer requires a movable
counterpart displacement greater than `1e-5 m`.  These thresholds and the
underlying motion magnitudes are stored in every sidecar, making the audit
repeatable rather than silently changing class definitions.

## Command and artifacts

```bash
PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/export_compositional_interaction_modes.py \
  /tmp/precision_compositional_observations_v1_20261127 \
  /tmp/precision_compositional_interaction_modes_v2_20261127
```

```text
manifest SHA256:
  e4eca85e2c6ae4ad488eecff237e0c02d8dff481be1e6a9b2e26ab9e8f1c5ac6
ordered sidecar aggregate SHA256:
  66e1983aaf16d820c0106bc1bc68e30264bdb8b8324e69f2ef0af613a77c6621
```

A second export produced an identical aggregate label hash and a semantically
identical manifest after excluding creation time.

## Support results

| Factor | Train | Validation | Joint-held-out test |
| --- | ---: | ---: | ---: |
| separation | 2,727 | 667 | 1,149 |
| contact onset | 85 | 25 | 129 |
| sustained contact | 116 | 40 | 186 |
| sticking | **0** | **0** | **0** |
| sliding | 201 | 65 | 315 |
| static counterpart contact | 37 | 9 | 86 |
| movable contact without transfer | 52 | 16 | 61 |
| movable contact with transfer | 112 | 40 | 168 |

Every contact sample is labelled sliding.  This is not an epsilon artefact.
Relative-motion distributions for contacted waypoints are:

| Partition | Minimum | Median | 90th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: |
| train | 2.659 mm | 5.913 mm | 20.009 mm | 21.954 mm |
| validation | 2.659 mm | 2.977 mm | 20.027 mm | 21.954 mm |
| test | 2.610 mm | 6.001 mm | 20.080 mm | 22.132 mm |

The smallest observed relative motion is more than 260 times the declared
sticking threshold.  Increasing the threshold enough to manufacture sticking
labels would redefine millimetre-scale sliding as sticking and is rejected.

## Decision

The current corpus cannot identify the full interaction-mode belief.  It has
useful support for contact onset, persistence and movable-object transfer, but
no sticking regime.  Consequently:

1. no interaction-mode model should be trained on this corpus;
2. the existing explicit belief remains incomplete and R2 remains failed;
3. the next physics generator must deliberately create sustained sticking and
   sliding under matched geometry/contact identities; and
4. the new generator must be audited before opening its final held-out split.

The cleanest generator change is not a larger classifier.  It is a physical
trajectory intervention: include contact holds and co-motion segments that
produce near-zero relative motion, alongside tangential slip segments and
movable-object transfer.  Real synchronized episodes must later verify that
the observable vision/proprioception/wrench histories distinguish those
regimes.
