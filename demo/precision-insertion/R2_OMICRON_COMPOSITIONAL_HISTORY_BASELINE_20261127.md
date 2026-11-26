# R2-omicron: matched variable-graph history baseline

Date: 2026-11-27
Status: reproducible required baseline; R2 remains failed

## Purpose

This experiment supplies the matched learned-history comparison required by
the manipulation-wide active-constraint-belief hypothesis.  It consumes the
same deployment-visible variable-entity SE(3), action and proprioceptive
history as the proposed estimator, but represents history implicitly in GRUs
rather than exposing a structured posterior over active constraint state.

The model is task-ID-free.  It receives no case, stage, manifestation,
predicate or entity identifier feature and has no insertion, extraction,
placement or guided-motion branch.  This makes held-out performance a test of
shared physical representation rather than task-name memorization.

## Model and leakage boundary

Two shared recurrent models are used:

1. a predicate GRU shared across every predicate instance; and
2. a candidate-contact GRU shared across the variable set of possible contact
   entities and normalized across that set at each time step.

Inputs contain:

- the frozen predicate type, evaluator, activation and terminal-role schema;
- the analytical point-state prediction;
- scoped relative SE(3), covariance and visibility;
- six-dimensional Cartesian nominal action;
- joint position, velocity, tracking error and wrench when present; and
- candidate role, movability, geometry descriptor and relative state.

The learned outputs are residuals anchored to the geometry point-state
baseline:

```text
margin = point margin + learned recurrent residual
activation logit = point activation logit + learned recurrent residual
violation logit = point violation logit + learned recurrent residual
contact logit = log(point contact probability) + learned recurrent residual
```

Anchoring is essential for a fair baseline.  An earlier development-only
absolute classifier fit validation histories but discarded the available
geometric evidence under the joint holdout.  It predicted `none` for almost
all held-out contacts and had a 99.38% false-safe rate.  That architecture was
replaced before treating the comparison as authoritative; its failure is not
used as evidence for the proposed method.

Training labels are read only for the train partition.  Every held-out
prediction sequence is materialized before its privileged labels are opened.

## Corpus and command

```bash
PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/run_compositional_history_baseline.py \
  /tmp/precision_compositional_observations_v1_20261127 \
  /tmp/precision_compositional_history_anchored_v1_20261127 \
  --partitions validation test --seed 0 --hidden-size 32 --epochs 120
```

The architecture and defaults were not selected on the held-out metrics:

```text
hidden size:   32
epochs:        120
learning rate: 0.001
seed:          0
```

Artifacts:

```text
model SHA256:
  fb8cabbaefcbbefb610b0775b9dafcab2a0cd42018972adb4f233a06abd0cfbe
belief samples SHA256:
  8ee97d8fcd7ca48af19f5160d1b79230bd8d9e7b0d38469d244605e5b0067a7f
summary SHA256:
  0409f72ecda76f30385625dd31ef46488c161303e2b3e6389b33deb8eb1ea45d
```

The run contains 2,196 held-out samples and 12,444 predicate predictions.
A second complete run produced byte-identical model and belief artifacts and
identical losses, metrics and semantic summary after excluding only creation
time and output path.

## Results

### Anchored history model

| Metric | Validation | Joint-held-out test |
| --- | ---: | ---: |
| normalized-margin MAE | 0.6815 | 1.7828 |
| margin Gaussian NLL | 0.9573 | 26.4536 |
| active-set Brier | 0.00123 | 0.01849 |
| violation Brier | 0.02262 | 0.03381 |
| violation ECE | 0.01991 | 0.01507 |
| false-safe rate | 0.05280 | 0.11853 |
| false-alarm rate | 0.01474 | 0.01891 |
| contact top-1 accuracy | 0.9959 | 0.9160 |
| contact macro recall | 0.8690 | 0.5611 |
| contact-only top-1 accuracy | 0.9538 | 0.6444 |
| contact-only NLL | 0.0963 | 0.5328 |
| 50% interval coverage | 0.4873 | 0.4865 |
| 90% interval coverage | 0.8725 | 0.9048 |
| 95% interval coverage | 0.9262 | 0.9404 |

### Required held-out comparison

| Metric | Analytical point state | Anchored raw history | Better result |
| --- | ---: | ---: | --- |
| margin MAE | **1.4701** | 1.7828 | point state |
| margin NLL | **2.9936** | 26.4536 | point state |
| violation Brier | 0.03637 | **0.03381** | history |
| false-safe rate | **0.04522** | 0.11853 | point state |
| false-alarm rate | 0.05448 | **0.01891** | history |
| contact top-1, all samples | 0.8982 | **0.9160** | history |
| contact macro recall | **0.8323** | 0.5611 | point state |
| contact-only top-1 | **0.8667** | 0.6444 | point state |
| 90% interval coverage | 0.9921 | **0.9048** | history |
| 95% interval coverage | 0.9961 | **0.9404** | history |

The coverage values closer to their nominal levels do not by themselves make
the history model better.  Its held-out margin NLL is very poor because a
small set of large errors receives intervals that are too narrow.  Similarly,
the improved overall contact accuracy is partly due to the dominant
no-contact class: recall on actual contacts drops from 86.67% to 64.44%.

## Interpretation

Implicit history is useful in-distribution.  On validation it improves margin
error, violation scores and contact inference over the analytical point
state.  Those gains do not transfer uniformly to the joint holdout.  The model
retains good aggregate violation calibration and reduces false alarms, but it
misses more genuine violations and contacts and extrapolates margin residuals
poorly.

This is the required strong negative result, not support for the proposed
belief.  It shows that merely adding recurrent visual/proprioceptive history
does not yet provide a transferable precision state.  An explicit belief must
beat both complementary baselines:

- the point state on held-out margin, false-safe and contact-event transfer;
- the recurrent history model on nominal interval coverage, false alarms and
  aggregate violation calibration.

No architecture may be selected using the reported joint-held-out test.
Future model selection must use validation only and the final physical
manifestation holdout must remain unopened until the method is frozen.

## Gate status

R2 remains failed.  The point-state and matched recurrent baselines now exist,
but there is no explicit variable-graph active-constraint belief that beats
them.  The corpus observations also remain simulator-state-derived and
uncalibrated against synchronized real histories.

Complete `tests/precision_layer` result after this implementation:

```text
161 passed
```
