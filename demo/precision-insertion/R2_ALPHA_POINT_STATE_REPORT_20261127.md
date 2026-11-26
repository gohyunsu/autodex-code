# R2-alpha point-state baseline smoke report

Date: 2026-11-27
Status: interface smoke result; not R2 evidence and not a paper result

## 1. Question

Before training an explicit active-constraint belief, test whether a current
multi-view pose point estimate plus known geometry already explains the
procedural margins. The baseline receives no privileged labels while forming
predictions and has no learned history state.

## 2. Reproduction

```bash
python scripts/precision_layer/generate_physics_corpus.py \
  /tmp/precision_physics_v2_smoke \
  --seed 9 --train-count 3 --validation-count 1 --test-count 1 \
  --physics-steps-per-waypoint 1

python scripts/precision_layer/generate_observation_corpus.py \
  /tmp/precision_physics_v2_smoke /tmp/precision_obs_smoke \
  --seed 17 --view-count 4 --translation-noise-mm 1.5 \
  --view-dropout-probability 0.15

python scripts/precision_layer/export_point_state_beliefs.py \
  /tmp/precision_obs_smoke /tmp/point_state.jsonl

python scripts/precision_layer/score_active_constraint_beliefs.py \
  /tmp/point_state.jsonl --output /tmp/point_state_metrics.json

python scripts/precision_layer/export_pose_gaussian_beliefs.py \
  /tmp/precision_obs_smoke /tmp/pose_gaussian.jsonl \
  --process-noise-mm 0.5

python scripts/precision_layer/score_active_constraint_beliefs.py \
  /tmp/pose_gaussian.jsonl --output /tmp/pose_gaussian_metrics.json

python scripts/precision_layer/export_constraint_ensemble_beliefs.py \
  /tmp/precision_obs_smoke /tmp/constraint_ensemble.jsonl \
  --particles 256 --seed 23 --process-noise-mm 0.5

python scripts/precision_layer/score_active_constraint_beliefs.py \
  /tmp/constraint_ensemble.jsonl \
  --output /tmp/constraint_ensemble_metrics.json

python scripts/precision_layer/train_geometry_history_baseline.py \
  /tmp/precision_obs_smoke /tmp/geometry_history \
  --seed 31 --epochs 120 --hidden-size 32
```

The evaluation contains 82 validation/test waypoints and 328 predicate
predictions. The test case jointly holds out geometry family, layout generator,
constraint composition and nominal policy class, but the corpus is too small
and synthetic for a generalization claim.

## 3. Diagnostic result

| Metric | Primitive prior | Current point state | Gaussian pose belief | Constraint ensemble |
| --- | ---: | ---: | ---: | ---: |
| normalized-margin MAE | 79.1601 | 2.3822 | **2.0197** | 2.7946 |
| normalized-margin Gaussian NLL | 5327.7174 | **3.5865** | 4.2017 | 5309.5987 |
| violation Brier | 0.1841 | 0.1074 | **0.0965** | 0.2013 |
| violation ECE | 0.1585 | **0.1009** | 0.1191 | 0.2397 |
| false-safe rate at 0.5 | 0.4203 | 0.2899 | 0.2971 | **0.2681** |
| false-alarm rate at 0.5 | **0.0105** | 0.1263 | **0.0105** | 0.1474 |
| 95% interval coverage | 0.5640 | **0.9116** | 0.9024 | 0.8262 |
| active-constraint Brier | 0.00595 | 0.00610 | **0.00305** | 0.00574 |

The point-state baseline sharply improves metric margin prediction and reduces
false-safe errors, so a proposed belief cannot claim novelty by merely
recomputing geometry from a tracked pose. Ordinary action propagation and a
diagonal Gaussian update improve margin MAE, violation Brier and false alarms
again. Therefore temporal pose filtering is also a required baseline, not a
component that can be counted as the proposed contribution.

The Gaussian baseline's NLL and calibration do not uniformly improve and its
false-safe rate is slightly worse than the current point estimate. This is the
remaining measurable target for richer uncertainty and physical evidence, not
evidence that the proposed belief already succeeds.

The non-learned constraint ensemble samples the multi-source pose mixture and
propagates every particle through the same frozen geometry and declarative
stage state. It modestly lowers the false-safe rate, but is worse on margin
error, Brier score, calibration, false alarms and interval coverage. Its huge
Gaussian NLL exposes severe overconfidence: current pose covariance does not
capture model error, temporal ambiguity, contact identity or activation
uncertainty. Merely renaming pose sampling as a constraint belief is therefore
not a viable contribution. The proposed estimator must learn or otherwise
calibrate those missing uncertainty sources from history while beating all
three geometry baselines under the same observations.

The near-perfect active-state scores are not informative: this alpha corpus
has a simple declarative stage progression and no ambiguous contact identity.

### 3.1 Larger deterministic repetition

To check that the five-case smoke result was not only a small-sample accident,
the same code was rerun with seeds 29/31, 30 train cases, 10 validation cases,
12 joint-held-out test cases, four pose sources, 1.5 mm observation noise and
15% source dropout. Validation plus test contains 902 waypoints and 3,567
predicate predictions. The ensemble uses 256 particles and seed 23.

| Metric | Prior | Point | Gaussian | Ensemble | Shared history GRU |
| --- | ---: | ---: | ---: | ---: | ---: |
| normalized-margin MAE | 69.6841 | 2.1620 | **1.7229** | 2.2307 | 2.1230 |
| normalized-margin Gaussian NLL | **6.0228** | 9.0391 | 9.6994 | 1426.7073 | 77.4948 |
| violation Brier | 0.1605 | 0.1016 | **0.0926** | 0.1711 | 0.1337 |
| violation ECE | 0.1132 | 0.0673 | **0.0672** | 0.1820 | 0.0676 |
| false-safe rate at 0.5 | 0.4352 | 0.1855 | 0.1797 | **0.1662** | 0.3318 |
| false-alarm rate at 0.5 | **0.0110** | 0.1274 | 0.0423 | 0.2255 | 0.0876 |
| 95% interval coverage | 0.7639 | **0.9392** | 0.9333 | 0.8623 | 0.8862 |
| active-constraint Brier | 0.00438 | 0.00336 | **0.00308** | 0.00393 | 0.01278 |

The ordering is stable: the temporal Gaussian pose baseline is strongest on
margin MAE and violation Brier, while the ensemble trades a small false-safe
gain for severe false alarms and miscalibration. The primitive prior's lower
NLL is not useful precision—it predicts extremely broad margins and has about
40 times the Gaussian baseline's MAE. These diagnostics establish three
separate targets for the proposed model: preserve the Gaussian baseline's
accuracy, reduce false-safe errors without the ensemble's false alarms, and
calibrate interval width rather than winning NLL by becoming uninformative.

The shared history GRU uses no task, case, stage or predicate identifier. One
shared recurrent encoder consumes the analytical point belief and the
deployment-visible action, vision and proprioception summaries; frozen
predicate semantics condition its output head. Its train loss falls from
1.2850 to -0.3782, but its held-out predictions do not beat the analytical
Gaussian baseline. In particular, false-safe rate and active-state Brier are
substantially worse. This rules out a second weak paper idea: recurrence plus
semantic tokens alone is not an active-constraint belief contribution.
Contact-bearing histories, explicit graph activation inference and calibrated
multimodal likelihoods must add measurable information beyond pose filtering.

### 3.2 Contact-observability audit

`audit_contact_observability.py` replays the same native MuJoCo trajectories
and counts payload-involving contacts and force magnitudes without an
acceptance threshold. The expanded corpus has:

| Partition | Cases | Cases with positive payload force | Positive-force samples / trajectory samples |
| --- | ---: | ---: | ---: |
| Train | 30 | 0 | 0 / 1,230 |
| Validation | 10 | 0 | 0 / 410 |
| Test | 12 | 4 | 26 / 492 |

The only observed payload counterpart class is `movable_neighbour`. Therefore
the alpha corpus cannot train or validate contact-identity inference: contact
is absent from development and appears only in a held-out subset. Adding a
wrench channel to the model would not fix this missing support. R2-beta must
generate contact-bearing train/validation histories for multiple counterpart
roles while keeping geometry/layout/composition holdouts independent.

## 4. Evidence boundary

This run does **not** pass R2 because:

- pose hypotheses are synthetic perturbations, not rendered multi-view images
  or a tracker output distribution;
- the point backend is translation-only in the alpha worlds;
- there is no robot dynamics, joint history or contact identity evidence;
- native payload contact has zero train/validation support and only one
  counterpart role in test;
- the development set has only three cases and the test set one case;
- the shared history model receives synthetic pose histories without real
  contact/proprioceptive evidence and does not pass the analytical baselines;
- the nominal policy classes are trajectory corruption patterns, not three
  independently implemented policies.

The result is useful as a falsification threshold and a verified end-to-end
data/evaluator smoke test only.
