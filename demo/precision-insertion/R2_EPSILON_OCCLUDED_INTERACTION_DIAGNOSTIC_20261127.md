# R2-epsilon: occluded interaction belief diagnostic

Date: 2026-11-27
Status: synthetic falsification experiment; **not an R2 pass**

## Question

Can task-ID-free proprioceptive/contact evidence predict the motion of a
constraint-relevant entity while direct multi-view pose measurement is absent?

This experiment does not add another named manipulation task. It excites the
shared physical mechanism required by dense extraction, narrow placement,
guided contact and assembly: a robot action creates contact and moves an
environment entity while that entity is temporarily unobservable.

## Leakage control

Two non-overlapping eight-sample blackouts are sampled per sequence from only
the corpus seed, case ID, sequence length and entity ID. The schedule is fixed
before and without reading contact, margin or success labels. Predictions are
materialized before privileged labels are opened. Only the evaluation scorer
uses those labels to report the `occluded` and `occluded_bound_contact`
subsets.

## Physical support

The earlier gamma profile held the commanded payload at a fixed penetration.
Increasing its training cases from 12 to 60 still produced only eight visible
contact-motion transitions. The epsilon profile instead approaches the entity,
executes nine incremental pushes in the local interaction direction and then
retracts. This increases the train-only contact-motion support to:

- `69` transitions for the contact-normal model;
- `369` non-contact transitions;
- `56` held-out samples with both blackout and true bound-entity contact,
  including `37` disturbance violations.

The profile is generated identically for every split and contains no task
label or test-specific parameter.

## Models

The preserved `action_vector` transition copies the full Cartesian action into
the predicted entity displacement. The new `contact_normal` transition uses
known relative geometry to retain only the action component closing along the
instantaneous payload-to-entity direction:

```text
n = normalize(p_entity - p_payload)
phi(u) = max(u dot n, 0) n
delta p_entity = P(contact_entity) * g * phi(u).
```

The scalar gain `g=0.27070` and process variances are fit from train only. No
entity, case, task, stage or predicate ID is a feature.

## Held-out test result

The first table uses the existing validation-only scalar logit calibration and
reports metrics over every predicate. The vision-only row uses the identical
continuous filter with its contact transition disabled.

| Method | Violation Brier down | ECE down | False safe down | False alarm down | Margin MAE down | Margin NLL down |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| binary disturbance | 0.04639 | 0.05447 | **3.62%** | 4.87% | 2.1885 | 36.965 |
| contact-only, contact normal | 0.07198 | 0.05782 | 6.66% | 10.13% | 2.4466 | 4.132 |
| vision-only continuous | 0.04614 | 0.05014 | 4.76% | **3.27%** | 1.3925 | 4.021 |
| vision + contact normal | **0.04537** | **0.04987** | 4.59% | **3.27%** | **1.3861** | **3.886** |

The aggregate gain is real but small. The evaluation-only disturbance subsets
show why this is not yet an R2 result:

| Subset | Model | Count | Violation Brier down | False safe down | Margin MAE down | Margin NLL down |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all active disturbance | vision only | 1230 | 0.07162 | 23.43% | 2.8019 | 6.623 |
| all active disturbance | vision + contact | 1230 | **0.06774** | **22.34%** | **2.7702** | **5.951** |
| occluded | vision only | 481 | 0.12465 | 45.00% | 5.4299 | 13.568 |
| occluded | vision + contact | 481 | **0.11930** | 45.00% | **5.3792** | **12.074** |
| occluded and bound contact | vision only | 56 | 0.44504 | 100.00% | **2.0467** | 2.371 |
| occluded and bound contact | vision + contact | 56 | **0.41677** | 100.00% | 2.2176 | **2.043** |

Before scalar calibration, contact-normal evidence lowers
`occluded_bound_contact` Brier from `0.26534` to `0.23167` and false-safe from
`24.32%` to `0%`, but both models have `73.68%` false alarms. The one shared
calibrator fitted over all validation contexts suppresses that weak rare-event
signal and produces `100%` false-safe in the calibrated interaction subset.

## Falsification result

Progressive interaction and an interaction-frame transition make contact
information detectable, but the current belief is not decision-ready:

1. direct entity tracking remains the dominant source of accuracy;
2. contact evidence helps probability quality during blackout but does not
   cross a useful calibrated decision threshold;
3. one global scalar calibration cannot represent the different conditional
   distributions of visible, occluded-free and occluded-contact intervals;
4. a next estimator must model observability/contact context in the belief
   itself and be compared against an equally expressive raw-history baseline;
5. no physical, rotational SE(3), cross-policy or cross-manifestation claim is
   supported by this corpus.

The next experiment must fit any contextual calibration on validation only,
freeze it, and report both calibration and decision metrics on test. It must
not select a threshold on the `occluded_bound_contact` test subset.

## Reproducibility anchors

- epsilon observation manifest:
  `f62cf78086aaf38bdd47f334eef5d877e9a99a60cb3eece8516ecced13b6b6b0`
- contact-normal full calibrated report:
  `d023751550ecb4d22c6bc46ac8a94ad2f133bd3f5c8bfdeb1936c3012a396708`
- contact-normal vision-only calibrated report:
  `72bebd5967680907aae8ff4dc94639ef10b3a39394b4b0bc65839d4ff004be8d`
- contact-normal contact-only calibrated report:
  `51e011ddbdfc1d4e0a0fa682e15c5fef64ab16475ae575eb3e04d09574763d1f`
- binary calibrated report:
  `5c8168b72f193544cb99a8452d7442fad770d7f9aee62f7e6b4f1ad0e86cbe14`
