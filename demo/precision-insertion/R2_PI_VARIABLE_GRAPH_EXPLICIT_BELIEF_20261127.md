# R2-pi: variable-graph explicit active-constraint belief

Date: 2026-11-27
Status: first matched explicit-belief diagnostic; R2 remains failed

## Question

Does an explicit, task-ID-free posterior over predicate activation, signed
margin and contact identity transfer better than the analytical point-state
and matched implicit-history baselines on joint-held-out graph compositions?

This is the first comparison in the current variable-entity SE(3) corpus that
contains all three required method classes.  It remains a synthetic diagnostic:
the camera hypotheses and wrench are simulator-derived and do not establish
real manipulation-wide performance.

## Explicit state

The estimator exposes two normalized latent structures.

### Predicate belief

Each predicate node carries

```text
P(active),
P(rho | inactive),
P(rho | active).
```

A shared recurrent graph model exchanges messages through three identifier-
invariant relations:

- shared entity;
- activation dependency; and
- predecessor stage.

The active and inactive margins are Gaussian residuals anchored to the same
analytical point-state mean and uncertainty used by the required baseline.
Violation is not an independently learned success classifier:

```text
P(violation) = P(active) P(rho < 0 | active).
```

### Contact belief

Contact identity is a categorical posterior over the variable entity set plus
`none`.  One shared factor scores every candidate.  It combines the current
geometry posterior, action/wrench/visibility evidence and a tempered Markov
prior; there is no candidate-specific head or identifier embedding.

The current implementation does not yet expose interaction/contact mode.  It
therefore implements only part of the final method hypothesis.

## Leakage boundary

- No task, case, stage, predicate or entity identifier is an input feature.
- Train labels are opened only for train cases.
- All validation/test prediction sequences are materialized before their
  privileged labels are opened.
- The same frozen model handles different predicate and entity counts.
- The held-out test was not used to select a hyperparameter after this
  diagnostic.  A future final benchmark must use a newly generated and sealed
  test split because this development split has now been inspected.

An earlier implementation diagnostic replaced the point-state uncertainty
with a train residual scale and yielded only 27.9% coverage for a nominal 90%
test interval.  That result was rejected as an unfair baseline comparison.
The authoritative model below anchors both point mean and uncertainty.

## Command and artifacts

```bash
PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/run_compositional_explicit_belief.py \
  /tmp/precision_compositional_observations_v1_20261127 \
  /tmp/precision_compositional_explicit_belief_anchored_v1_20261127 \
  --partitions validation test --seed 0 \
  --hidden-size 32 --contact-hidden-size 16 --epochs 120
```

```text
model SHA256:
  9750fe6c30df05b6404eb5cb6a1d783c79f26573f2fc25cede53b8515bb12a86
belief samples SHA256:
  fa22c9de9a9c78b894969e973b3ba72ba2b5318a4d1f5d833b807a950d8914ce
summary SHA256:
  a13b77626d79c22284b8e69db32c1dff8a568f60150d7ac68cc823f5edf14ca0
```

The output contains 2,196 held-out samples and 12,444 predicate predictions.
A second complete run produced byte-identical model and belief artifacts and
identical losses, metrics and semantic summary after excluding only creation
time and output path.

## Results

### Explicit belief

| Metric | Validation | Joint-held-out test |
| --- | ---: | ---: |
| normalized-margin MAE | 0.7084 | 1.5503 |
| margin Gaussian NLL | 0.9302 | 7.7532 |
| active-set Brier | 0.00123 | 0.01849 |
| violation Brier | 0.02976 | 0.05144 |
| violation ECE | 0.03576 | 0.05814 |
| false-safe rate | 0.01267 | 0.02667 |
| false-alarm rate | 0.06765 | 0.08672 |
| contact top-1 accuracy | 0.9754 | 0.9112 |
| contact macro recall | 0.5076 | 0.7433 |
| contact-only top-1 accuracy | 0.7231 | 0.7778 |
| contact-only NLL | 0.4269 | 0.3856 |
| 50% interval coverage | 0.4795 | 0.3995 |
| 90% interval coverage | 0.8967 | 0.7177 |
| 95% interval coverage | 0.9447 | 0.7648 |

### Joint-held-out comparison

| Metric | Point state | Anchored raw history | Explicit belief | Best |
| --- | ---: | ---: | ---: | --- |
| margin MAE | **1.4701** | 1.7828 | 1.5503 | point |
| margin NLL | **2.9936** | 26.4536 | 7.7532 | point |
| violation Brier | 0.03637 | **0.03381** | 0.05144 | history |
| false-safe rate | 0.04522 | 0.11853 | **0.02667** | explicit |
| false-alarm rate | 0.05448 | **0.01891** | 0.08672 | history |
| contact top-1 | 0.8982 | **0.9160** | 0.9112 | history |
| contact-only top-1 | **0.8667** | 0.6444 | 0.7778 | point |
| 90% interval coverage | 0.9921 | 0.9048 | 0.7176 | history is closest |

No method uniformly dominates.  The explicit belief produces the lowest
false-safe rate but does so with more false alarms, worse violation Brier and
under-covered margin intervals.  Its contact posterior improves aggregate
accuracy over point state but misses more actual contact events.

### Validation-only relation ablation

The no-graph model was trained with identical data, seed, capacity and epochs,
and evaluated on validation only.

| Validation metric | Graph relations | Relations removed |
| --- | ---: | ---: |
| margin MAE | 0.7084 | **0.7071** |
| margin NLL | **0.9302** | 0.9362 |
| violation Brier | **0.02976** | 0.02996 |
| false-safe | **0.01267** | 0.01373 |
| 90% coverage | **0.8967** | 0.8963 |

The effect is too small and mixed to claim that graph message passing is
responsible for the result.  Static predicate descriptors and the analytical
anchor may already explain most validation variation, or the current relation
operators may be insufficient.

## Decision

R2 remains failed.  An interpretable latent state is not enough: the explicit
belief must outperform both complementary baselines in held-out calibration,
contact-event inference and margin prediction.  The next model iteration must
be selected without further access to this development test and should target
the missing physics rather than increase generic network capacity:

1. explicit interaction-mode posterior and mode-conditioned entity motion;
2. calibrated observation/dynamics noise from synchronized real histories;
3. likelihoods that distinguish sensor evidence from posterior probabilities;
4. a newly generated sealed final split; and
5. only after R2 passes, a matched posterior-aware control experiment.

Complete `tests/precision_layer` result after this implementation:

```text
164 passed
```
