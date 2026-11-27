# R2-chi: deployment-visible causal motion emissions

Date: 2026-11-27
Status: fresh joint-held-out synthetic diagnostic; R2 remains failed

## Question

Was the failure of relative-motion and movable-response identification in
`R2_PHI` caused by a missing observation contract rather than by insufficient
temporal model capacity?

The previous input exposed the current payload-to-candidate pose but not the
motion quantities that define the labels.  This revision adds, for every
variable-support contact candidate:

- one-step candidate-minus-payload translation and rotation increments;
- one-step candidate world-frame translation and rotation increments;
- propagated standard deviations for both increments;
- measured `delta_time_s`; and
- an explicit causal-history-present bit.

All values are computed from the deployment-visible filtered multi-view SE(3)
states.  No native contact, mode label, task, case, stage, predicate or entity
identifier is used.  Candidate and payload motion are differenced only against
the preceding sample, so the feature is causal.  The `none` candidate and the
first sample receive zeros with history absent.

A unit contract verifies the intended physics: if payload and candidate both
translate by 10 mm, candidate-relative translation is zero while candidate
world displacement is 10 mm.

## Matched model contract

The point-state and causal-history models still use the same candidate GRU,
factor heads, optimizer and 14,247 parameters.  The input grows from 75 to 101
channels.  The only architectural difference remains recurrent-state reset at
every sample versus one causal sequence.

## Development and frozen selection

The previous seed-131 test was not reused.  A new seed-149 corpus was used for
development:

```text
train / validation / generated-unread test: 48 / 12 / 12 cases
point model: seed 17, hidden 32, 80 epochs, Adam 1e-3
structured grid: the already-declared 135 configurations
selection partition: validation only
```

The selected config is frozen in
`config/structured_interaction_belief_motion_seed149.json`:

```text
none stay / contact stay / release: 0.20 / 0.20 / 0.20
relative / response stay:           0.55 / 0.55
contact / factor emission power:    4.0 / 1.0
```

On development validation, point state has a 60.87% declared mean and the
best structured setting has 59.01%.  The structured model was frozen anyway;
the test was not used to choose whether to report point, history or structured.
Oracle-contact relative-motion macro-F1 is 84.48% for both point and structured
emissions, while no-transfer recall remains 0%.

Development hashes:

```text
physics / observations / modes:
  779056ba69f1e7e82c5628b630bd0df2509df5a00e9f8cfe2c06a50a184c209b
  4a8c875f0a6cc3f30ded155464ed27a3662217ac1a0c2872ce41d8317e2afc7d
  4b0d9e9eb8a9c90ac1716ce6442741eef7736e414bb2a29921818c085e9c9094
point model:
  9838ac0c3f08f2e16a20e3e2b2ecc2286b9c7e05c2eb1275e259c2af643d2f1a
selected config / selection report:
  b0874c2709b6be3339afa37fb01672ac30a188eb1546cd5c68bb856fd5409220
  75749e6f2b2a4b04e9ca433c145f7c743098045d527da048067b66d8dad0574b
```

## Fresh final protocol

A separate seed-167 corpus was generated with 48/12/24 train/validation/test
cases.  The model settings and structured config were fixed before its test
labels were opened.

```text
physics / observations / modes:
  6671a398b145493d57d0894267e4525c98823579f35535c84bebc11174f7474e
  5f96a42fcf71c420c55ee11aaf8f90610cd151c2bf1248b0e21083119dbbcd02
  30da4d851833500ac166385285d53ee2b5edf89b53bbf3177fe5257af72b779d
point / history models:
  91f4b20a9fcedde63ba4316b452626faff5ca55831b8d17a5308bbfa1483ef99
  75664deac2fae328979e2050e6456e0cbb141dfb827a7443756f84ab027d13f7
point / history / structured samples:
  446fd2a099de1d709afe47b0df7f9cebf2f7e69a36b7ed31b643c8a6eed76b63
  4e8b82492e3d25ceec13dca20cecf8c7705ed9685467f4a705f7813d9eea34f7
  db2f313ffcb3325a7468e9903a55cc633b9fbe11aa38938e7f96653f2ef33765
```

## Test-only results

### End-to-end association and factor macro-F1

| System | Contact identity | Phase F1 | Relative F1 | Response F1 | Declared mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| point state | 80.22% | 46.41% | 52.06% | 58.56% | 59.31% |
| raw history | **85.22%** | 47.75% | **59.65%** | **60.31%** | 63.23% |
| structured belief | 78.26% | **74.90%** | 51.44% | 57.70% | **65.58%** |

The structured declared mean is highest because the transition-derived phase
factor remains strong.  This average must not conceal the response failure.

### Oracle-contact factor diagnostic

| Factor | Support | Point F1 / acc. | History F1 / acc. | Structured F1 / acc. |
| --- | ---: | ---: | ---: | ---: |
| phase | onset 140, sustained 320 | 52.14 / 73.04% | 52.14 / 73.04% | **85.93 / 86.96%** |
| relative | sticking 56, sliding 404 | 64.91 / 88.48% | **69.86 / 91.30%** | 64.63 / 88.26% |
| response | static 223, no-transfer 25, transfer 212 | 64.81 / 94.57% | 64.81 / 94.57% | 64.81 / 94.57% |

Compared with `R2_PHI`'s fresh final split, oracle relative-motion macro-F1
for the point emission rises from 15.01% to 64.91%.  The exact seeds differ, so
this is not a paired ablation, but the new independent result supports keeping
the causal relative-motion channel.

Per-class recall:

```text
structured phase: onset 98.57%, sustained 81.88%
point relative:   sticking 26.79%, sliding 97.03%
history relative: sticking 28.57%, sliding 100.00%
all responses:    static 100.00%, no-transfer 0.00%, transfer 100.00%
```

## Why response still fails

After the seed-167 test was exposed, it was used for diagnosis only.  The
one-step candidate world-displacement distribution is smaller than its pose
uncertainty and overlaps strongly:

```text
                         median displacement   median propagated std
no-transfer                    1.60 mm                 4.78 mm
transfer                       1.92 mm                 4.81 mm
```

An evaluation-only threshold sweep reaches only 65.7% balanced accuracy.
Summing causal displacement vectors over 3/5/11/21 samples produces best
balanced accuracies of 64.6/70.3/67.6/67.5%; a 100 ms-scale window is a useful
hypothesis, not evidence and not a threshold to freeze from this test.

## Decision

The causal relative-motion observation hypothesis passes this synthetic
replication and is retained.  The full R2 gate remains failed because
no-transfer is not identifiable under the current one-step noisy observation
and class support.  No factor-wise post-test hybrid is constructed.

The next development cycle should add a time-based, causal multi-scale
candidate displacement summary (for example a declared 100 ms horizon) and
evaluate class-balanced response training on a new development/final seed
pair.  It must keep transition-derived phase and the one-step relative-motion
channels fixed.  Real synchronized observations and calibrated noise are still
required before any real-robot or RSS generalization claim.
