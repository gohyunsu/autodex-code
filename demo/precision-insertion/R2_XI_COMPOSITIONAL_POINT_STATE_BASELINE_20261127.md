# R2-xi: variable-entity SE(3) analytical point-state baseline

Date: 2026-11-27
Status: reproducible required baseline; R2 remains failed

## Purpose

This experiment establishes the task-ID-free analytical point-state baseline
that any proposed active-constraint belief must beat.  It operates on the
structural-v3 variable-entity corpus and does not dispatch on insertion,
extraction, placement or any other manifestation name.

The run is not evidence of real-world or zero-shot superiority.  Its
multi-view hypotheses are generated from simulator state with synthetic noise.

## Estimator

For every declared entity, the baseline:

1. fuses weighted translations and a sign-consistent Markley quaternion mean;
2. combines within-view covariance and between-view disagreement in six
   dimensions;
3. propagates the payload through missing visual observations with the
   recorded six-dimensional Cartesian delta;
4. retains the last estimate for temporarily unobserved environment entities;
5. writes every entity pose into the same MuJoCo constraint backend used by
   the corpus and evaluates the frozen predicate vocabulary;
6. propagates SE(3) covariance into each normalized margin through a central
   finite-difference Jacobian; and
7. predicts contact identity from the probability that each payload/entity
   signed separation is non-positive, conditioned on zero or one dominant
   contact.

There is no learned history, contact mode, task identifier or privileged
label input.  Declarative stage activation is propagated deterministically
from predicted mean margins.  Privileged margins and native-contact labels are
opened only after a case's entire prediction sequence has been formed.

Default parameters were declared before this run and were not selected on the
test partition:

```text
translation process std: 0.0005 m
rotation process std:    0.005 rad
normalized margin floor: 0.05
```

## Corpus and command

```bash
PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/run_compositional_point_state_baseline.py \
  /tmp/precision_compositional_observations_v1_20261127 \
  /tmp/precision_compositional_point_state_v1_20261127 \
  --partitions validation test
```

Inputs:

```text
physics manifest:
  3d3a08a6d467dc4a721dad112c819a7ebe1448c5718dc3dcaa89a1f388e22e0e
estimator manifest:
  05da71278cccd9e7e5ce3b21711436663c2a7295092151603a07b9394a092968
```

Outputs:

```text
belief samples: 2,196 rows
belief SHA256:
  f8e68b5b35d7193213af9fd69c8ecd54c815804a39a826adf353c7dd5e947b55
summary SHA256:
  22c4b3613382e7b7ea0420967e7cb208134f4ca36d5559ed427f1a346555de05
```

A second complete run produced byte-identical belief and summary files.

## Results

| Metric | Validation | Joint-held-out test |
| --- | ---: | ---: |
| samples | 732 | 1,464 |
| predicate predictions | 2,440 | 10,004 |
| normalized-margin MAE | 0.7461 | 1.4701 |
| margin Gaussian NLL | 1.3585 | 2.9936 |
| active-set Brier | 0.00123 | 0.01849 |
| active-set recall at true count | 1.0000 | 0.9850 |
| violation Brier | 0.03931 | 0.03637 |
| violation ECE | 0.05601 | 0.02707 |
| false-safe rate | 0.00739 | 0.04522 |
| false-alarm rate | 0.10114 | 0.05448 |
| contact top-1 accuracy | 0.8798 | 0.8982 |
| contact macro recall | 0.7372 | 0.8323 |
| contact-only top-1 accuracy | 0.8769 | 0.8667 |
| contact-only NLL | 0.2812 | 0.2938 |
| 50% margin interval coverage | 0.7447 | 0.7278 |
| 90% margin interval coverage | 0.9975 | 0.9921 |
| 95% margin interval coverage | 0.9996 | 0.9961 |

## Interpretation

The baseline is strong on this synthetic corpus.  On the joint-held-out test,
it predicts the dominant contact identity in 89.8% of all samples and 86.7% of
actual-contact samples, while its violation false-safe rate is 4.52%.  An
explicit belief model therefore cannot claim novelty merely by fitting this
dataset or by outperforming a translation-only baseline.

The margin estimator is not well calibrated.  Its nominal 50%, 90% and 95%
intervals cover 72.8%, 99.2% and 99.6% of held-out targets, respectively.  The
local linearized covariance is over-dispersed, and test margin MAE is nearly
twice validation MAE.  These are concrete targets for a learned sequential
belief, but hyperparameter tuning on the test set is prohibited.

The near-perfect active-set score is not evidence of hidden-state inference.
It is largely supplied by the known declarative stage graph and deterministic
mean-margin tracker.  Similarly, synthetic contact accuracy measures
geometric overlap in the primitive simulator; it does not establish contact
identity under real dynamics, friction, occlusion or sensor bias.

## Gate status

R2 remains failed.  This run supplies a valid comparison baseline but does not
supply:

- raw-image-to-pose observation errors;
- calibrated robot/contact dynamics and force/torque sensing;
- real synchronized histories across physical manifestations;
- interaction-mode supervision;
- a matched learned raw-history estimator; or
- an explicit belief that beats this baseline in calibration and decision
  value.

Tests: `157 passed` for the complete `tests/precision_layer` suite.
