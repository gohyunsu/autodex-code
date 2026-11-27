# R2-upsilon: matched point-state versus causal-history interaction factors

Date: 2026-11-27
Status: joint-held-out synthetic diagnostic; R2 remains failed

## Question

Does causal deployment-visible history identify reusable interaction factors
better than the same model seeing only the current sample?

This experiment uses the revision-v3 corpus from
`R2_TAU_MATCHED_INTERACTION_CORPUS_20261127.md`.  It predicts:

- variable-support contact identity;
- contact phase: separation, onset or sustained;
- relative motion: not applicable, sticking or sliding; and
- counterpart response: not applicable, static, no-transfer or transfer.

## Matched comparison

Both baselines use exactly the same candidate features, candidate-conditioned
GRU, four heads, optimizer, class weights and 11,751 parameters.  The only
difference is recurrent-state handling:

```text
point state:    every sample is a sequence of length one
causal history: one forward causal sequence per candidate
```

Neither model receives a task, case, stage, predicate or entity identifier.
The contact head is anchored to the deployment-visible geometric contact
prior.  Held-out sidecars are opened only after all candidate outputs have
been materialized.

The primary deployed score marginalizes factor probabilities over predicted
contact identity.  A second evaluation-only diagnostic selects the already
materialized factor output for the true counterpart.  This
`oracle-contact-only` score separates factor identification from contact
association; oracle identity is never supplied to the model.

## Protocol

```text
corpus:     /tmp/precision_compositional_observations_v3_20261127
sidecars:   /tmp/precision_compositional_interaction_modes_v4_20261127
output:     /tmp/precision_compositional_interaction_factor_joint_v2_20261127
seed:       17
hidden:     32
epochs:     80
optimizer:  Adam, lr 1e-3
```

Validation was evaluated first.  The same frozen configuration was then run
once on validation plus the joint-held-out test.  The model hashes are
identical between validation-only and joint evaluation:

```text
point state:
  9781a8207899b27005dbba7c391f00809991f15ddb04ed7f612dc327b477f411
causal history:
  3536723db40cd966caeae50c2820b5078a75c72f7fa051b21dffef2f1e365a80
```

## Validation results

### End-to-end association

| Metric | Point state | Causal history |
| --- | ---: | ---: |
| contact identity, contact-only | **83.56%** | 78.08% |
| joint contact-and-factor accuracy | 96.17% | **96.31%** |

The high joint number is dominated by separation samples and must not be used
as evidence of contact-mode quality.

### Factor prediction with oracle contact identity

| Factor | Metric | Point state | Causal history |
| --- | --- | ---: | ---: |
| phase | accuracy | **100.00%** | 97.26% |
| phase | Brier | **0.0239** | 0.0542 |
| relative motion | accuracy | 89.04% | **95.89%** |
| relative motion | Brier | 0.1394 | **0.0983** |
| response | accuracy | 90.41% | **95.89%** |
| response | Brier | 0.1056 | **0.0831** |

Validation alone suggests that history helps relative motion and counterpart
response but not phase.

## Joint-held-out test results

### End-to-end association

| Metric | Point state | Causal history |
| --- | ---: | ---: |
| contact identity, contact-only | **79.59%** | 78.04% |
| joint contact-and-factor accuracy | 69.95% | **71.31%** |

### Factor prediction with oracle contact identity

| Factor | Metric | Point state | Causal history |
| --- | --- | ---: | ---: |
| phase | accuracy | 40.83% | **71.58%** |
| phase | Brier | 0.6206 | **0.4856** |
| relative motion | accuracy | **86.05%** | 21.19% |
| relative motion | Brier | **0.3943** | 0.8445 |
| response | accuracy | 55.04% | **95.09%** |
| response | Brier | 0.3137 | **0.1056** |

Per-class recalls expose the failure rather than averaging it away:

```text
phase onset:       point 100.00%, history 12.70%
phase sustained:   point  12.26%, history 100.00%
sticking:          point  28.85%, history 100.00%
sliding:           point  94.93%, history   8.96%
no-transfer:       point  57.89%, history   0.00%
transfer:          point  11.70%, history 100.00%
```

The history model has learned persistent-regime priors that transfer well for
sustained contact and physical transfer, but collapse onset into sustained,
sliding into sticking and no-transfer into transfer on held-out geometry and
graph composition.  Point state has the complementary bias.  Aggregate
accuracy would conceal this failure.

Artifacts:

```text
point samples:
  b897e304d69d02004cee4be08728d960b44ce631b18051603b22cf31a1ba6273
history samples:
  cca83d3e4f72f102c9d104446f5105d854972300d03ae76541dabcec5db13d54
```

## Decision

The raw-history hypothesis does not pass.  History contains valuable
information for phase and transfer, but an unconstrained recurrent latent
does not preserve the instantaneous relative-motion evidence needed for
held-out sliding.  Selecting point state for relative motion and history for
response after reading this test would be test-set tuning and is rejected.

R2 remains failed.  The next explicit model must encode factor transition and
compatibility structure while retaining the point-state emission as an
anchor.  It must be developed on a newly generated development corpus and
opened on a new sealed final split; this exposed test cannot be reused to
claim improvement.
