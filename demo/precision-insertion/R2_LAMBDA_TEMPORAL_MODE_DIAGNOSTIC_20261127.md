# R2-lambda: causal temporal interaction-mode posterior

Date: 2026-11-27
Status: synthetic falsification experiment; **not an R2 pass**

## Question

Can the useful causal history discovered by the raw-history GRU be distilled
into an explicit, task-ID-free posterior over physically meaningful
interaction modes?

Lambda keeps the kappa train-only motion mixture but replaces its one-step
analytical mode update with a causal temporal model.  For every constrained
environment entity it consumes only deployment-visible local features:

```text
P(bound contact), normal/tangential action,
normal/tangential tracking error and force,
entity visibility, visible entity displacement,
measurement uncertainty, payload--entity distance.
```

It outputs only
`P(contact_without_transfer)` and `P(contact_with_transfer)`.  It has no action
head and receives no task, case, stage, predicate or manifestation identifier.
The explicit entity-motion filter consumes this posterior before exporting
signed disturbance-margin and violation distributions.

## Supervision and leakage boundary

The teacher posterior is formed on the train split from the exact simulated
environment-entity displacement and the already fitted kappa response/motion
mixture.  Exact positions never enter a deployment observation or held-out
prediction.  Held-out labels are read only after every posterior is frozen.

The temporal mode GRU uses hidden size 32 and 120 epochs, matching the hidden
size and temporal training budget of the raw-history reference.  The learned
contact factor remains hidden size 16, so the comparison changes only the
explicit interaction-mode factor rather than silently enlarging contact
association.

The total pipelines are not parameter-count matched: lambda additionally
retains the analytical pose/graph filter and learned contact factor.  This
favours, rather than disadvantages, lambda for this diagnostic; the raw-history
reference still wins the decisive Brier and false-alarm criteria.

## Five-seed held-out result

The decisive subset is unchanged: 56 test samples with the constrained
movable entity visually occluded while true contact is active; 37 are true
disturbance violations.  Variation is sample standard deviation.

| Model | Brier down | False safe down | False alarm down | Margin MAE down | Margin NLL down |
| --- | ---: | ---: | ---: | ---: | ---: |
| causal raw-history GRU | **0.1752 ± 0.0324** | 4.86 ± 9.44% | **50.53 ± 26.99%** | 2.226 ± 0.274 | 2.179 ± 0.319 |
| kappa: analytical interaction mixture | 0.2487 ± 0.0001 | **0%** | 84.21% | 2.336 ± 0.007 | 2.684 ± 0.030 |
| **lambda: temporal explicit mode** | 0.2296 ± 0.0009 | **0%** | 78.95% | **1.713 ± 0.011** | **2.124 ± 0.031** |

Lambda substantially improves the explicit factorization's margin estimate
and likelihood and modestly improves Brier and false alarms relative to kappa.
It also preserves zero false-safe decisions at the fixed 0.5 threshold.
However, it still does not beat the raw-history GRU on violation Brier or false
alarms.  Its very low train teacher loss (`0.0028--0.0043`) together with weak
held-out classification is evidence of a teacher/domain or representation
gap, not successful identification.

## Conclusion

The temporal interaction posterior is a useful explicit state, but this
supervised distillation is not sufficient to establish the central
representation hypothesis.  R2 remains failed.  The next estimator should not
add another task-specific rule or named-task branch.  It should jointly train
contact association, interaction mode and signed margin under held-out
constraint compositions, while preserving calibrated explicit outputs.  A
matched raw-history model remains the mandatory reference.

This negative result strengthens the manipulation-wide scope: the scientific
state is a generic physical interaction belief over constrained entities, not
an insertion phase or a peg-specific latent.  It does not yet show that the
state transfers.

## Reproducibility anchors

- corpus manifest: `d69a18b73f1cbb06121e56d986d97b6f4808d5f28eeec8116bf5a71dfee8b31f`
- seed-0 report: `c112e3cbf0e937de55664d4817457ef043c1d1e842c0c60bcdb896af823759e5`
- seed-1 report: `fca936eccc3efd46650ba238add841ac5a4de78314ffb92c8c78826526920faa`
- seed-2 report: `b76bdde272800ac1130e2fa6a50d66c65ffc76db38e35bf63dbe5ff964e034dd`
- seed-3 report: `40ad02b388c33fbbdc73ace5776290e25fcd564afa76c3caa86836958785bdc0`
- seed-4 report: `0c32e0059b047b3595042c36669dc7ebd988e63d43d5b69cbf9d2d2d7139e3f8`
