# R2 diagnostic: response-only sparse-patch likelihood

Date: 2026-11-27  
Status: joint-held-out synthetic failure; R2 remains failed

## Question

Can command, measured motion and proprioceptive/wrench history supply a
geometry-prior-free likelihood ratio for each possible interaction patch?

This is the missing observation term in the Bayesian update

```text
logit P(contact | geometry, history)
  = logit P(gap <= 0 | pose, shape)
  + log p(history | contact) / p(history | no contact).
```

The experiment tests only the second term.  It does not run a controller and
does not establish R2.

## Leakage boundary

The shared candidate GRU does **not** receive:

- the analytical contact probability;
- current candidate-relative translation;
- current pose covariance or visibility; or
- task, case, stage, predicate or entity identifiers.

It receives candidate physical attributes, relative/counterpart motion
increments, the nominal action, robot state and response, and six-axis wrench.
It predicts one binary marginal per real candidate, not a softmax over one
contact identity.  Revision-v4 privileged sparse-patch lists supervise train
samples and permit simultaneous positive candidates.

An unweighted proper binary loss is used on train.  Raw validation logits are
materialized before labels are opened.  One ranking-preserving Platt map is
fit on validation, and the validation contact prior is subtracted from the
calibrated logit to obtain a response-history log-likelihood ratio.  Sealed
test predictions are then materialized before test labels are opened.

## Frozen run

```text
generator seed:       307
programs:             48 train / 12 validation / 24 test
physics:              compositional_mujoco_v4_sparse_contact_patches
views:                4
translation noise:    1.5 mm
rotation noise:       0.86 deg
view dropout:         0.10
environment dropout:  0.10
blackouts:             2 x 5 samples per sequence
model:                 shared 32-unit candidate GRU
epochs:                100
optimizer:             Adam, 1e-3
```

Durable artifacts:

```text
/home/hyunsu/shared_data/AutoDex/precision_insertion/research/
  rss_patch_response_seed307_20261127/
```

Manifest/report SHA256:

```text
physics_manifest.json
  5908504553dcb17e5ed5fe28c25ab77863963b19fe829f2c851c815e1b99ba83
estimator_manifest.json
  bdce56faf12f3e7833901b8c49d667f41e97e41f54f4c35bc8ae63c7f30d8584
patch_response_likelihood_report.json
  aa8b9c9cd8f58917e7a57a6143993a5cf7f57bba042e5042d87daa24b499d1d0
```

## Results

| Metric | Validation | Joint-held-out test | Test constant validation-prior baseline |
| --- | ---: | ---: | ---: |
| contact prevalence | 2.07% | 4.97% | 4.97% |
| Brier | 0.0182 | **0.0743** | **0.0480** |
| NLL | 0.0837 | **0.2921** | **0.2124** |
| ECE, 10 bins | 0.0021 | **0.1532** | **0.0289** |
| AUROC | 0.7787 | 0.5971 | 0.5000 |
| average precision | 0.2199 | 0.0616 | 0.0500 |
| contact recall at 0.5 | 12.35% | **0.48%** | 0.00% |
| separation recall at 0.5 | 99.76% | 99.36% | 100.00% |

The model retains only weak ranking information on the joint holdout.  More
importantly, its probability is worse than a constant validation-prior
predictor in Brier, NLL and ECE.  It therefore cannot be used as the response
likelihood in the Bayesian interaction posterior.

The result also shows why high accuracy is misleading: predicting separation
almost everywhere gives 94.45% test accuracy while recovering only 0.48% of
true contact patches.

## Decision

The hypothesis “generic raw response history is already a transferable
contact likelihood” fails on this split.  Do not tune on the exposed test.

The next development model must express response in the **candidate patch
frame** supplied by the new geometry-patch module: action, measured relative
motion and wrench decomposed into patch-normal and tangential components,
while keeping signed gap exclusively in the prior.  It must model nuisance
physics uncertainty and be validation-selected on a fresh development seed.
Only a newly generated sealed seed may support a subsequent claim.

Required comparisons remain:

1. constant prior and geometry-only posterior;
2. matched response-only point state;
3. matched causal raw history;
4. patch-frame explicit likelihood plus Bayesian geometry fusion; and
5. a privileged patch/contact upper bound.

The test must report patch calibration, false-safe probability, contact recall,
likelihood NLL, and downstream oracle residual-action regret.  Controller
training remains premature until this estimator gate passes.
