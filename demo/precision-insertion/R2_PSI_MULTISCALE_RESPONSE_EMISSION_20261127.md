# R2-psi: time-based multi-scale response emission

Date: 2026-11-27
Status: fresh joint-held-out synthetic falsification; R2 remains failed

## Question

Can a longer causal displacement horizon make movable no-transfer/transfer
response identifiable under multi-view pose noise?

`R2_CHI` showed that a one-step relative SE(3) increment improves
sticking/sliding estimation, but one-step candidate displacement is smaller
than its propagated uncertainty.  This revision retains every one-step feature
and adds a second, time-based scale:

- for each candidate at time `t`, find the latest prior filtered pose whose
  timestamp is at least 100 ms old;
- compute candidate-minus-payload and candidate-world translation/rotation
  increments over that interval;
- propagate both endpoint covariances;
- expose the actual elapsed time and an availability bit; and
- use zero plus unavailable before 100 ms of causal history exists.

The window is defined in seconds rather than samples and uses no contact or
mode label.  It is compatible with variable camera rates.  The full feature
vector has 127 channels; point and history models remain matched at 16,743
parameters.

## Response weighting development contract

The response loss now accepts a class-frequency exponent while preserving the
old default:

```text
weight(class) proportional to count(class)^(-exponent)
0.5: original square-root balancing
1.0: full inverse-frequency balancing
```

Only the response head changes weight, and point/history receive identical
weights.  On seed-181 development validation, exponents 0.5 and 1.0 have
exactly the same point-state declared mean (69.18%), response macro-F1
(56.48%) and no-transfer recall (0%).  The stable first-config tie break keeps
0.5.  This rejects increased weighting as a development-supported fix.

The structured grid was then selected on the same validation partition.  The
frozen config is in
`config/structured_interaction_belief_multiscale_seed181.json`:

```text
none stay / contact stay / release: 0.20 / 0.20 / 0.20
relative / response stay:           0.55 / 0.55
contact / factor emission power:    4.0 / 1.0
```

Development declared means are point 69.18% and structured 69.73%.  The
generated seed-181 test partition is not used.

Development hashes:

```text
physics / observations / modes:
  1fb61898c69bad06ded08ea286009795e547ba67ddcbeeb5b07604feb67a899f
  bf5779ae5359d9ba5d258c1082d209c802d58f3a06c048c5fe33b2bcf75f074d
  2fe3ae5d6a9a1c6039796c5b37623be378022a4b7013b41f60ce2851f1a9e48b
point model, exponent 0.5 / 1.0:
  12292f480f9afebb4fd97caf65209e2947023ecdd34e3f7add1800cb464d3cac
  a5c53030a2c73dfa8bcfe5f8adb9354dabc8dc24a9702c069f01534ef05bd1da
selected config / selection report:
  b0874c2709b6be3339afa37fb01672ac30a188eb1546cd5c68bb856fd5409220
  6d35594463b7185c96a2fc2b6ccb53b440eed8963e3a8b8be66e51185841f241
```

## Fresh final protocol

A separate seed-199 corpus contains 48/12/24 train/validation/test cases.  The
response exponent, model settings and structured config were fixed before its
test labels were opened.

```text
physics / observations / modes:
  05c011586e5c7bdea0e5d4ca5dcc93b8bb93076aac316e1f839d2882aef42ff8
  6c4782f5404db6eee48b389de89743953b11459a22a6170c1758b948bca62dfc
  77a2a633c85b91450e84a905d636aa3d6675afab371148a5cb66b4c810433b24
point / history models:
  23945f0aea66b0f08a23c6832a0d33c97f116a1918bcc186fe6c1649dc9d6c93
  fa2625482eef9729bfed91702bbb32aa505cde057b21422514f18628bf64394d
point / history / structured samples:
  2d4df8ad981eb141e4de69a77d1313cf7143e13079c1db4de03558c08ba7d422
  4167570ef5a6dbad28c85676f0f5e58cb23328c02fa350e83c3cdd7b523b1e2f
  aa439df2c53f440df20e217f402f59d79e26b903d612500b9b020dd9adc2ce57
```

## Test-only results

### End-to-end association and factor macro-F1

| System | Contact identity | Phase F1 | Relative F1 | Response F1 | Declared mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| point state | **83.02%** | 23.78% | 47.47% | 29.49% | 45.94% |
| raw history | 82.33% | 44.52% | 12.69% | 29.42% | 42.24% |
| structured belief | 80.23% | **78.60%** | **47.46%** | **29.96%** | **59.06%** |

The structured mean remains highest only because transition-derived phase is
robust.  Response performance is worse than in `R2_CHI`.

### Oracle-contact factor diagnostic

| Factor | Support | Point F1 / acc. | History F1 / acc. | Structured F1 / acc. |
| --- | ---: | ---: | ---: | ---: |
| phase | onset 132, sustained 298 | 34.60 / 38.14% | 51.33 / 72.56% | **88.53 / 89.53%** |
| relative | sticking 57, sliding 373 | **63.29 / 86.51%** | 20.43 / 20.70% | **63.29 / 86.51%** |
| response | static 205, no-transfer 16, transfer 209 | 37.76 / 51.40% | **38.43 / 51.86%** | 37.76 / 51.40% |

The response recalls are decisive:

```text
                          static   no-transfer   transfer
point / structured       100%       100%           0%
history                  100%       100%           0.96%
```

On the previous fresh seed-167 experiment, all response models instead had
static 100%, no-transfer 0%, transfer 100%.  The model has not learned a stable
motion-conditioned response factor; it flips to one movable-response prior
across splits.

## Decision

The 100 ms multi-scale response-emission hypothesis fails.  Full inverse-class
weighting also has no development benefit.  Neither result justifies another
window or class-weight sweep on the exposed final split.

Transition-derived phase remains the only factor to pass three independent
fresh-seed evaluations.  One-step relative motion passed seed-167 but is not
stable under raw-history recurrence on seed-199; it remains a promising
emission rather than a completed R2 result.  The response variable itself now
needs redesign:

1. replace waypoint-local `no_transfer/transfer` with an interval-level causal
   state whose evidence accumulates over a declared contact episode;
2. evaluate candidate displacement relative to its posterior uncertainty,
   rather than asking a per-sample classifier to separate sub-noise motion;
3. keep response unknown until enough evidence is accumulated instead of
   forcing a binary label at every contact sample; and
4. test the revised state on another development/final seed pair and on
   synchronized real trajectories before any controller experiment.

R2 remains failed.  This is a state-definition and observability problem, not
evidence that a larger history network or additional task-specific branch is
needed.
