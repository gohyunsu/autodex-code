# R2-nu: recurrent predicate-graph belief diagnostic

Date: 2026-11-27
Status: synthetic falsification experiment; **not an R2 pass**

## Question

Does a permutation-equivariant recurrent graph over task-specified predicates
provide a more transferable explicit belief than the shared per-predicate
raw-history GRU?

Nu consumes the same deployment-visible predicate history as the strengthened
raw-history baseline.  Identifier values are used only to construct graph
relations and never enter a numeric feature.  At every timestep, shared
message functions operate over:

- predicates sharing a program entity;
- explicit predicate activation dependencies;
- stage-predecessor relations.

The model exports a categorical activation posterior and conditional Gaussian
margin distributions:

```text
p(a_k, rho_k) = p(a_k) p(rho_k | a_k)
P(violation_k) = P(a_k = 1) P(rho_k < 0 | a_k = 1).
```

This corrects the invalid marginal-independence approximation
`P(active) * P(margin < 0)` used in the first prototype.  There is no direct
success or violation logit.  The architecture is tested for predicate-order
equivariance and predicate-identifier renaming invariance.

## Matched ablation

The no-graph ablation uses the identical token encoder, recurrent cell,
conditional margin heads, losses, inputs, hidden size and training budget.  It
sets only the three relation matrices to zero.  Both variants use hidden size
32 and 120 epochs over the same train split as the raw-history reference.

## Five-seed held-out result

The decisive subset remains 56 visually occluded samples in true contact with
the constrained movable entity, including 37 physical disturbance violations.
Variation is sample standard deviation.

| Model | Brier down | False safe down | False alarm down | Margin MAE down | Margin NLL down |
| --- | ---: | ---: | ---: | ---: | ---: |
| causal raw-history GRU | **0.1752 ± 0.0324** | **4.86 ± 9.44%** | 50.53 ± 26.99% | 2.226 ± 0.274 | 2.179 ± 0.319 |
| nu without graph edges | 0.2660 ± 0.0522 | 77.84 ± 22.32% | 2.11 ± 2.88% | **2.063 ± 0.185** | 2.402 ± 0.997 |
| **nu predicate graph** | 0.2671 ± 0.0404 | 93.51 ± 8.24% | **0%** | **2.107 ± 0.109** | **2.039 ± 0.531** |

The graph model is conservative in the wrong direction: it avoids false
alarms by declaring almost every rare violation safe.  Removing graph messages
helps false-safe rate but still misses most positive cases.  Relation messages
therefore add no supported value on this corpus, and the explicit conditional
factorization remains less decision-useful than the raw-history baseline.

## Scientific conclusion

R2 remains failed.  The result rejects two shortcuts:

1. graph message passing alone does not make a task-ID-free estimator
   transferable;
2. mathematically explicit factorization alone does not guarantee useful
   rare-event calibration.

The present corpus has too few distinct graph structures, contact entities and
interaction transitions to identify the intended relational state.  Training
another larger model on it risks fitting architecture to one synthetic
manifestation.  The next justified action is to strengthen R1/R2 data with
procedural mesh families, variable entity counts, genuinely varied graph
compositions, conditional contact modes and real synchronized observations.
Only then should a joint entity/predicate graph estimator be retrained.

This stopping decision is important for the manipulation-wide claim: task
breadth must come from held-out constraint composition and physical evidence,
not from renaming a fixed primitive rollout as several tasks.

## Reproducibility anchors

- graph report hashes by seed 0--4:
  - `fca2c3cedfe0896a8ad3b1742564fcec1852128156d56e57d940cd982b72e4d9`
  - `86cc3fb8c7afe27cfbcb8fe7ed87491bae59dc8ee7314baf2fb9f51957ed6018`
  - `af6a405a7c50a145432896b2ea5512f752bce0115b7fd09d4370758dbebb3c6b`
  - `5f0f19b56d5b551a9b40176a663b7484dcfb6e15fe0be1f702c051adc2a50ada`
  - `060578e7e9dacaf583e92b7e994000087cb9411de28ceccff91dbb13cb2822ba`
- no-graph report hashes by seed 0--4:
  - `1c23c1c1396efd939f7777622060a90955d5b193a1c6ad329f22645d9fb91aa0`
  - `bcedb5f3db41eb423730bd6e7e64984e8bdcb9c30d5e4f03d89f02a0e34ec2b4`
  - `d3c0352b6b5fcdbd916281cc2bddc048fafd43360cc2d1a20740bedf8c0d9f50`
  - `193dc6837b0d1a372c834e406e7d51595ea3f3325d2f63eda9db7f6e7fc11d83`
  - `07cedebd145c30f494b24fce694868056d752c47fb0e8c9e9240032541135627`
