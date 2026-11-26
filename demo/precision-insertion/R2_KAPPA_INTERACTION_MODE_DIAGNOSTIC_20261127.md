# R2-kappa: latent interaction-mode diagnostic

Date: 2026-11-27
Status: synthetic falsification experiment; **not an R2 pass**

## Question

Can a task-ID-free latent interaction mode close the rare-state gap between
the explicit active-constraint belief and a matched causal raw-history GRU?

R2-eta/theta/iota showed that one contact gain, exact radial probability, and
one linear action/response regression were insufficient.  Kappa therefore
models contact with a constrained environment entity as a conditional mixture:

```text
z_t in {contact_without_transfer, contact_with_transfer}
p(z_t | z_t-1, local action, tracking error, wrench, visible motion)
delta p_entity | z_t ~ N(F_local g_z, sigma_z^2 I).
```

The mode names are assigned only after fitting by expected transfer magnitude.
No task, case, stage or predicate ID and no physical displacement threshold is
used.

## Leakage boundary

`evaluate_scene` now writes exact environment-entity positions into the
privileged label stream.  They are used only to fit the train motion target and
never appear in a deployable observation sequence.  The observation corpus
audit passes, and all 108 observation JSON files are byte-identical to the
R2-epsilon corpus.  The only corpus change is the additional privileged label.

At deployment the filter uses:

- the learned contact-entity probability;
- the previous interaction-mode posterior;
- a rotation-invariant local frame from payload to constrained entity;
- normal/tangential commanded motion;
- normal/tangential tracking error and force;
- consecutive entity motion only while the entity is visible.

During occlusion it receives no entity-motion target or evaluation label.

## Fitted train-only modes

EM uses 131 exact contact transitions from the train split.  The two hard
assignment counts are 21 and 110.  Ordered by predicted transfer magnitude,
the fitted normal/tangential gains are:

| Conditional contact mode | Normal gain | Tangential gain | Prior |
| --- | ---: | ---: | ---: |
| contact without transfer | 0.0249 | -0.0117 | 0.1603 |
| contact with transfer | 0.7769 | -0.0041 | 0.8397 |

Thus the latent fit discovers physically distinct transfer behavior rather
than collapsing to two identical regressions.

## Five-seed held-out result

The decisive subset contains the same 56 test samples that are both visually
occluded and in true contact with the constrained movable entity; 37 are true
disturbance violations.  Reported variation is sample standard deviation.

| Model | Brier down | False safe down | False alarm down | Margin MAE down | Margin NLL down |
| --- | ---: | ---: | ---: | ---: | ---: |
| causal raw-history GRU | **0.1752 ± 0.0324** | 4.86 ± 9.44% | **50.53 ± 26.99%** | **2.226 ± 0.274** | **2.179 ± 0.319** |
| eta: scalar contact transition | 0.2317 ± 0.0001 | **0%** | 73.68% | 2.212 ± 0.016 | **2.047 ± 0.003** |
| iota: global linear response transition | 0.2684 ± 0.0004 | **0%** | 84.21% | 4.029 ± 0.814 | 2.897 ± 0.037 |
| **kappa: latent interaction mixture** | 0.2487 ± 0.0001 | **0%** | 84.21% | 2.336 ± 0.007 | 2.684 ± 0.030 |

Kappa recovers all true violations at the fixed 0.5 decision threshold, but
does so by labeling too many negatives as violations.  It is worse than the
raw-history model on Brier, false alarms, margin MAE and margin NLL, and worse
than the simpler eta transition on all rare-subset metrics except the tied
false-safe rate.

## Falsification conclusion

The hypothesis that an explicit two-mode contact transition is sufficient is
rejected.  The privileged train motion can separate low/high transfer, but the
current factorized deployment likelihood cannot infer that mode reliably from
one-step local action, tracking error and force.  Adding more hand-factored
Gaussian terms would not answer the representation question.

The next defensible estimator should:

1. learn the temporal mode posterior from causal deployment-visible history;
2. condition on geometry and constraint arguments without task IDs;
3. export calibrated mode, entity-motion and constraint-margin distributions;
4. be trained jointly enough that the explicit outputs retain the useful
   temporal evidence found by the raw-history GRU;
5. still be compared to that GRU under identical hidden size, history and
   training budget.

R2 remains failed.  Controller training must not be used to hide the failed
identifiability test.

## Reproducibility anchors

- kappa observation manifest:
  `d69a18b73f1cbb06121e56d986d97b6f4808d5f28eeec8116bf2186b81b287d7`
- seed-0 report:
  `bb5567beccd6079dffe49e6913e9d6ccf25802c7f58c81a2fbf2186b81b287d7`
- seed-1 report:
  `287d52fabec9fe53e8b6729ca27afab20e87334e645ab691ad9ce5031ae986c2`
- seed-2 report:
  `fcaa0da7a1b8117076b3ad32b545adf0d2d24b2564a090bc62b62245105b3b12`
- seed-3 report:
  `fc93f1d0ce5bc8c21808afd35ad0cc5ac2e4ff763f445e5b36507711b454bb23`
- seed-4 report:
  `c63b96f4575ae45844ced6543c93704644670d2280591e931f8004c261c0efef`
