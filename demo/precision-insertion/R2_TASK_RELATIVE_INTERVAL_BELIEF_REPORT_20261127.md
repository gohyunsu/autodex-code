# R2: task-relative interval interaction belief

Date: 2026-11-27
Status: synthetic identifiability gate passed on two fresh final seeds; full R2 remains open

## Question

Can one task-name-free interaction belief recover reusable contact phase,
relative motion and counterpart response across held-out constraint graphs?

The earlier relative-motion label was a one-waypoint displacement threshold of
10 um.  That was far below the 1.5 mm observation noise and did not represent
the interval state needed by control.  It is rejected.  Both reusable motion
factors now have task-relative contact-interval semantics:

```text
precision scale = minimum positive metric tolerance in the constraint program

sticking -> sliding:
  accumulated payload/counterpart relative displacement from contact onset
  exceeds the precision scale; sliding then latches until release

no_transfer -> transfer:
  accumulated counterpart world displacement from contact onset exceeds the
  same scale; transfer then latches until release
```

Every interval begins in `sticking` and, for a movable counterpart,
`no_transfer`.  The scale is available to every learned baseline.  No task,
case, stage, predicate or entity identifier is an input.

## Development-only selection

Seed 211 is the only model-selection corpus.  Validation selected:

- 32 hidden units, 80 epochs, learning rate 0.001 and model seed 17;
- fully balanced movable-response loss (`exponent = 1.0`); and
- the structured transition configuration in
  `config/structured_interaction_belief_interval_seed211.json`.

The validation relative-motion support is 40 sticking and 53 sliding samples,
from 9 sticking-final and 18 sliding-final independent contact intervals.
Seed 229 was opened during diagnosis of shared-head negative transfer and is
therefore excluded from final evidence.  No setting was changed after final
seeds 251 and 263 were generated.

## Fresh final evidence

All numbers below condition on oracle contact identity so that the physical
factor observation model is not confounded by contact association.  The
end-to-end report remains in the immutable result artifacts.

### Macro-F1

| Seed | System | Phase | Relative motion | Response |
| --- | --- | ---: | ---: | ---: |
| 251 | point state | 52.34% | 29.60% | 60.40% |
| 251 | causal raw history | 52.34% | 64.70% | 57.38% |
| 251 | structured belief | **85.48%** | **65.90%** | **87.04%** |
| 263 | point state | 51.72% | 48.55% | 61.72% |
| 263 | causal raw history | 51.72% | 47.29% | 61.72% |
| 263 | structured belief | **85.88%** | **79.92%** | **89.49%** |
| mean | point state | 52.03% | 39.08% | 61.06% |
| mean | causal raw history | 52.03% | 56.00% | 59.55% |
| mean | structured belief | **85.68%** | **72.91%** | **88.27%** |

### Calibration ECE, lower is better

| System | Phase | Relative motion | Response |
| --- | ---: | ---: | ---: |
| point state, two-seed mean | 13.70% | 15.16% | **2.86%** |
| causal raw history, two-seed mean | 12.92% | 19.74% | 8.40% |
| structured belief, two-seed mean | **7.05%** | **8.44%** | 7.07% |

The structured model is not uniformly best on every calibration cell: the
point response head has lower ECE while failing to recall any transfer on both
final seeds.  The structured belief instead preserves transfer recall of
66.67% and 60.00% on seeds 251 and 263 while maintaining no-transfer recall of
91.95% and 100.00%.  This is the relevant accuracy/calibration trade-off and
must not be hidden behind aggregate success.

## Decision

The synthetic **interaction-state identifiability** gate is passed: under two
fresh graph/geometry/layout splits, one explicit interval belief outperforms
matched point-state and raw-history estimators on all three physical-factor
macro-F1 means, with materially better phase and relative-motion calibration.

Full R2 is not passed.  Observations and contact dynamics remain synthetic,
the upstream policy diversity is procedural rather than independently
implemented, and there is no synchronized real cross-manifestation history.
The next valid step is to freeze this estimator and replay real multi-view,
proprioceptive and force histories from at least two physical precision
mechanisms before using the belief in R3 control.
