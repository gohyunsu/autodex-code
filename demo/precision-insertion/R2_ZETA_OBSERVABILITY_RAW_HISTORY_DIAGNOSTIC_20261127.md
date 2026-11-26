# R2-zeta: observability calibration and matched raw-history diagnostic

Date: 2026-11-27
Status: negative diagnostic; R2 does not pass

## Question

R2-epsilon showed a rare but important failure. During a contiguous visual
blackout while the payload contacted a movable constrained entity, the raw
contact transition carried useful disturbance evidence. A single global
validation calibrator suppressed that evidence and produced 100% false-safe
predictions on the 37 physically violated samples in that subset.

This diagnostic tests two possible explanations without changing the test
labels or introducing task IDs:

1. Is the failure only a calibration mismatch between visible and occluded
   interaction states?
2. Can an ordinary recurrent history model exploit the same observations more
   effectively than the explicit belief?

## Changes

### Observable conditional calibrator

The explicit model retains the shared validation-fitted scale and bias and
adds one scalar term:

```text
gate = (1 - measurement_used) * P(bound_entity_contact)
calibrated_logit = global_calibrated_logit + beta * gate
```

Only `beta` is newly selected on validation NLL. The gate is available before
evaluation labels are opened. It contains no entity, predicate, case, stage or
task identifier. Validation provides 96 samples with non-zero gate weight and
selects `beta = 0.70`.

### Matched raw-history baseline

The existing shared predicate GRU now receives the same constrained-entity
pose observation available to the explicit filter:

- displacement from the first causally available constrained-entity pose;
- translation uncertainty;
- visibility and hypothesis count;
- the existing nominal action, payload/goal pose summary, robot history,
  tracking error and wrench.

The GRU remains shared across every predicate and program. It does not receive
task, case, stage, predicate or entity identifiers. Five deterministic seeds
use 32 hidden units and 120 epochs. Every held-out prediction is materialized
before its evaluation label is opened.

## Results

### Explicit belief

| Calibration | Aggregate Brier | Rare-subset Brier | False-safe | False-alarm |
| --- | ---: | ---: | ---: | ---: |
| none | 0.0900 | 0.2317 | 0.0% | 73.7% |
| global | 0.0454 | 0.4168 | 100.0% | 0.0% |
| observable gate | 0.0449 | 0.3805 | 91.9% | 36.8% |

The conditional term slightly improves aggregate and rare-subset Brier, but
does not recover useful rare-state decisions. It trades a small recall gain
for a large false-alarm increase. Calibration alone is not the missing method.

### Raw-history GRU, mean ± sample standard deviation over five seeds

The held-out `occluded_bound_contact` subset has 56 samples, of which 37 are
violations.

| Metric | Raw-history GRU | Observable explicit belief |
| --- | ---: | ---: |
| violation Brier | **0.1752 ± 0.0324** | 0.3805 |
| false-safe | **4.86 ± 9.44%** | 91.9% |
| false-alarm | 50.53 ± 26.99% | **36.8%** |
| normalized-margin MAE | 2.226 ± 0.274 | 2.218 |

The raw-history model detects the rare occluded interaction much better than
the current explicit filter. However, it remains seed-sensitive, raises many
false alarms and has poor global disturbance-margin calibration. It is a
strong negative control, not a successful estimator.

## Interpretation

The proposed explicit belief has not earned its central claim. Its current
factorization loses temporal response information that a small GRU can retain.
Conversely, the GRU's poor global calibration shows that opaque recurrence is
not sufficient either.

The next model must combine both strengths rather than add another calibrator:

1. an action-conditioned temporal likelihood over robot response and entity
   motion;
2. explicit posterior outputs for entity displacement, contact counterpart,
   active margin and violation risk;
3. a validation-frozen calibration objective that weights declared
   observability regimes without using test subsets;
4. comparison against the same five-seed GRU and the uncalibrated/calibrated
   explicit variants;
5. held-out graph composition and real synchronized observations before any
   RSS claim.

## Reproducibility

- corpus manifest:
  `f62cf78086aaf38bdd47f334eef5d877e9a99a60cb3eece8516ecced13b6b6b0`
- observable explicit report:
  `326259437cce1a0b6e644ab8cfbb304a5ac840e8e52ec565c76905c23e66f9ab`
- complete five-seed report hashes and metrics:
  `research_results/r2_zeta_observability_raw_history_20261127/summary.json`
