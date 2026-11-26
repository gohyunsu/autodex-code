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
```

The evaluation contains 82 validation/test waypoints and 328 predicate
predictions. The test case jointly holds out geometry family, layout generator,
constraint composition and nominal policy class, but the corpus is too small
and synthetic for a generalization claim.

## 3. Diagnostic result

| Metric | Training-only primitive prior | Geometry point state |
| --- | ---: | ---: |
| normalized-margin MAE | 79.1601 | 2.3822 |
| normalized-margin Gaussian NLL | 5327.7174 | 3.5865 |
| violation Brier | 0.1841 | 0.1074 |
| violation ECE | 0.1585 | 0.1009 |
| false-safe rate at 0.5 | 0.4203 | 0.2899 |
| false-alarm rate at 0.5 | 0.0105 | 0.1263 |
| 95% interval coverage | 0.5640 | 0.9116 |
| active-constraint Brier | 0.00595 | 0.00610 |

The point-state baseline sharply improves metric margin prediction and reduces
false-safe errors, so a proposed belief cannot claim novelty by merely
recomputing geometry from a tracked pose. Its larger false-alarm rate and
remaining false-safe rate leave a testable role for calibrated temporal and
physical evidence.

The near-perfect active-state scores are not informative: this alpha corpus
has a simple declarative stage progression and no ambiguous contact identity.

## 4. Evidence boundary

This run does **not** pass R2 because:

- pose hypotheses are synthetic perturbations, not rendered multi-view images
  or a tracker output distribution;
- the point backend is translation-only in the alpha worlds;
- there is no robot dynamics, joint history or contact identity evidence;
- the development set has only three cases and the test set one case;
- no raw-history or learned explicit-belief model has been trained;
- the nominal policy classes are trajectory corruption patterns, not three
  independently implemented policies.

The result is useful as a falsification threshold and a verified end-to-end
data/evaluator smoke test only.
