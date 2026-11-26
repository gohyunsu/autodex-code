# R2-gamma: joint contact/constraint belief diagnostic

Date: 2026-11-27
Status: synthetic falsification evidence; **not an R2 pass**

## Question

Can an explicit, task-name-free contact belief improve prediction of active
constraint violations when the observation model cannot directly observe all
environment motion?

The unit is a constraint interval, not an insertion or extraction example.
Programs combine pose, clearance, path, required-contact and
disturbance-budget predicates without exposing task, case, stage or predicate
identifiers as estimator features.

## Why the previous corpus was invalid for this question

The beta corpus did not contain both active outcomes needed to learn the joint
state:

- train and validation had no active `disturbance_budget` violations;
- `required_contact` became active only after it was already satisfied.

The resulting support audit failed with four issues. A model comparison on
that corpus could not support an identifiability claim.

## Gamma corpus contract

The gamma generator chooses the physical contact counterpart from the
declarative predicate composition rather than a task label. It also separates
pre-contact alignment from contact and gives movable-neighbour contact enough
dwell and penetration to produce both satisfied and violated disturbance
budgets.

The train/validation support audit passes with no issues:

| Split | Required contact active satisfied / violated | Disturbance active satisfied / violated |
| --- | ---: | ---: |
| train | 10 / 20 | 245 / 165 |
| validation | 4 / 8 | 75 / 48 |
| test | 2 / 10 | 301 / 191 |

Contact identities in train are `none=1039`, `boundary=128`, `goal=10`, and
`movable_neighbour=53`; validation contains every identity as well. This is a
support condition, not evidence that the synthetic distribution matches the
real robot.

## Compared estimators

All methods use the same train/test cases, known geometry, pose Gaussian,
shared-contact HMM, action history and selected emission power (`0.5`).

1. **Independent:** pose-derived margins, independent contact HMM and
   probabilistic activation graph.
2. **Contact semantic:** contact posterior directly evaluates
   required/forbidden-contact predicates.
3. **Joint contact/disturbance:** method 2 plus a two-state
   satisfied/violated disturbance HMM. Its transition is conditioned only on
   posterior contact with the entity bound by the disturbance predicate. One
   transition model is shared across programs; task/case/stage/predicate IDs
   are not features.
4. **Validation calibrated joint:** method 3 plus one shared scalar logit map.
   Its scale and bias minimize NLL over active disturbance predicates in the
   validation split, then remain frozen for test.

The third model makes the physical chain explicit:

```text
contact counterpart posterior
        -> affected entity disturbance state
        -> predicate satisfaction probability
        -> activation-graph transition and violation risk
```

Only train labels fit transition counts. Test predictions are frozen before
test labels are opened.

## Test result

| Metric | Independent | Contact semantic | Joint | Calibrated joint |
| --- | ---: | ---: | ---: | ---: |
| violation Brier (lower) | 0.09464 | 0.09395 | 0.06040 | **0.05333** |
| violation ECE (lower) | 0.07968 | 0.07791 | 0.09098 | **0.04962** |
| false-safe rate (lower) | 16.84% | 16.76% | **4.05%** | 5.72% |
| false-alarm rate (lower) | **3.50%** | 3.50% | 5.08% | 5.00% |
| contact macro recall | 91.67% | 91.67% | 91.67% | 91.67% |
| contact top-1 | 94.51% | 94.51% | 94.51% | 94.51% |

Predicate-specific effects:

| Predicate | Metric | Independent | Joint |
| --- | --- | ---: | ---: |
| disturbance budget | violation Brier | 0.29698 | **0.12923** |
| disturbance budget | false safe | 100.00% | **16.23%** |
| disturbance budget | false alarm | **0.00%** | 6.31% |
| required contact | violation Brier | 0.01407 | **0.01065** |
| required contact | false safe | 90.00% | **80.00%** |

Pose equality, path manifold and signed clearance are unchanged, as required:
the added transition has no task-name or global calibration side channel with
which to change unrelated predicates.

The validation calibrator selects logit scale `3.35` and bias `-0.55` from 123
active disturbance samples (48 violated). On validation it lowers disturbance
Brier `0.12151 -> 0.08974` and ECE `0.20426 -> 0.09175`. On test it lowers
disturbance Brier `0.12923 -> 0.09386` and ECE `0.21583 -> 0.13112`; however,
disturbance false-safe increases `16.23% -> 27.23%`. Calibration therefore
improves probabilistic quality but does not dominate the uncalibrated detector
at the fixed `0.5` alert threshold.

## Interpretation

The result supports one limited mechanistic claim: contact identity must be
propagated into the state of the affected constraint, rather than merely
concatenated with a pose estimate. This sharply reduces false-safe decisions
for persistent neighbour disturbance.

It does **not** yet support the RSS belief claim:

- validation calibration improves aggregate ECE, but thresholded disturbance
  detection still exposes a calibration/recall trade-off;
- the disturbance HMM predicts a binary state but does not yet maintain a
  distribution over displacement magnitude;
- contact identity support is fixed to the primitive synthetic entities;
- observations are synthetic pose hypotheses and simulated wrench, not raw
  multiview images and real proprioception;
- decision value under a matched closed-loop controller has not been rerun;
- no real geometry/layout/composition or upstream-policy holdout is present.

The next estimator should maintain a distribution over the affected entity's
relative SE(3) displacement and model-form uncertainty, with contact as one
likelihood/transition factor. Calibration must be selected on validation and
evaluated once on test before returning to R3 control.

## Reproduction

```bash
PY=/home/hyunsu/miniconda3/envs/autodex_bodex/bin/python

PYTHONPATH=. "$PY" scripts/precision_layer/generate_physics_corpus.py \
  /tmp/precision_physics_gamma_20261127 --seed 0 \
  --train-count 30 --validation-count 10 --test-count 12 \
  --physics-steps-per-waypoint 5 --contact-profile gamma

PYTHONPATH=. "$PY" scripts/precision_layer/generate_observation_corpus.py \
  /tmp/precision_physics_gamma_20261127 \
  /tmp/precision_obs_gamma_20261127 --seed 0 --view-count 4 \
  --translation-noise-mm 1.5 --rotation-noise-deg 0.86 \
  --view-dropout-probability 0.1 --sample-period-s 0.02

PYTHONPATH=. "$PY" scripts/precision_layer/audit_joint_belief_support.py \
  /tmp/precision_obs_gamma_20261127 \
  --output /tmp/precision_obs_gamma_20261127/joint_support_report.json

PYTHONPATH=. "$PY" scripts/precision_layer/export_structured_graph_beliefs.py \
  /tmp/precision_obs_gamma_20261127 \
  /tmp/r2_gamma_structured_shared_test_20261127 \
  --partition test --transition-tying shared_contact

PYTHONPATH=. "$PY" scripts/precision_layer/export_structured_graph_beliefs.py \
  /tmp/precision_obs_gamma_20261127 \
  /tmp/r2_gamma_contact_disturbance_coupled_test_20261127 \
  --partition test --transition-tying shared_contact \
  --couple-contact-semantics

PYTHONPATH=. "$PY" scripts/precision_layer/export_structured_graph_beliefs.py \
  /tmp/precision_obs_gamma_20261127 \
  /tmp/r2_gamma_joint_calibrated_test_20261127 \
  --partition test --transition-tying shared_contact \
  --couple-contact-semantics --calibrate-disturbance-on-validation
```

SHA-256 anchors:

- estimator manifest: `25e191076fc4a2a413e007bfb99dab8d500d5fd7449149a621d85aa66d694744`
- support report: `8c2af3c3686128b6b30e643c7917ff43c048bf1f54233d892c140dae69049ba9`
- independent report: `4a9977030dcf94fe213ee52463fccdfa2133e69edd7400816c19b0ef1a3e59b4`
- joint report: `64923eef405725999ebd6d2f00809ff137f05edcc72608f8276ad7db49f56a91`
- calibrated joint report: `7acc88d023be964aa307b3b63da2fe5e1cd827b63f2f10dfa160587c87fa4dd7`
