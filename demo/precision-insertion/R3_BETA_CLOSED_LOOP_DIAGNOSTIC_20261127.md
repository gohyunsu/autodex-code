# R3-beta closed-loop controller diagnostic

Date: 2026-11-27
Status: closed-loop simulation falsification diagnostic; **R3 is not passed**

## What changed from R3-alpha

R3-alpha evaluated each correction independently. R3-beta now rolls every
selected action into the next MuJoCo state. Consequently a residual changes:

- the next payload position;
- payload contact and native wrench;
- movable-neighbour displacement;
- the next synthetic multi-view pose observations;
- the next constraint-margin distribution; and
- probabilistic and oracle stage activation.

No task or skill name selects a controller. Every mode consumes the same
constraint program, nominal Cartesian increments, known-geometry evaluator
and observation noise realization. The adaptive modes share 26 candidates: a
5-by-5 grid in the two-dimensional plane transverse to nominal motion plus one
bounded belief-to-next-waypoint tracking correction. Goal and intervention
costs are normalized by the minimum hard-failure tolerance before being
combined with normalized constraint violations.

A predicate is a chance constraint and counted violation only when the
program declares both `hard=true` and `terminal_role=failure`. Hard success
predicates such as required contact are evaluated through terminal stage
completion instead of being mislabelled as violations before completion.

## Validation-only chance-level selection

The comparison used the beta primitive corpus, 32 particles, 1.5 mm synthetic
view noise, 0.5 mm process noise, four views and five MuJoCo substeps per
action. Because the synthetic views are independent observations with known,
equal covariance, they are fused into one Gaussian whose mean is the average
of the visible view measurements and whose covariance is divided by the
number of visible views. This avoids treating views as alternative pose modes
and then adding the same observation noise a second time. This calibration is
valid only for the synthetic generator; it is not evidence that a real
tracker posterior is calibrated.

Chance level was selected only on ten validation cases with the fixed
lexicographic rule:

1. maximize episode success;
2. minimize episodes with a hard-failure violation;
3. maximize terminal completion;
4. minimize normalized violation magnitude;
5. minimize final goal error;
6. choose the lower chance level on an exact tie.

| Alpha | Success | Any hard-failure violation | Terminal completion | Normalized violation | Final goal error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 30% | 70% | 60% | 1.130 | 1.201 mm |
| 0.25 | 30% | 70% | 60% | 1.128 | 1.156 mm |
| 0.50 | 30% | 70% | 80% | 1.133 | 1.010 mm |
| **0.75** | **30%** | **70%** | **80%** | **1.124** | **0.998 mm** |

This selects `alpha=0.75`, which is frozen before reading the test result. The
machine-readable selection record is
`research_results/r3_beta_closed_loop_test_20261127/chance_alpha_selection.json`.

## Joint-held-out test result

The twelve test cases jointly hold out geometry family, layout generator,
constraint composition and upstream policy class.

| Mode | Strict success | Terminal completion | Any hard-failure violation | Mean normalized violation | Final goal error | Mean max neighbour displacement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base only | 0% | **66.67%** | 100% | 6.256 | 2.468 mm | 32.839 mm |
| MAP point | 0% | 33.33% | 100% | **4.142** | 1.399 mm | 6.818 mm |
| Posterior mean | 0% | 33.33% | 100% | **4.142** | 1.399 mm | 6.818 mm |
| Posterior chance | 0% | 41.67% | 100% | 4.169 | **1.200 mm** | **6.681 mm** |

All strict successes are zero. Therefore neither the posterior controller nor
any baseline passes R3. The adaptive controllers substantially reduce
neighbour displacement and normalized violation magnitude, but they do not
eliminate every hard-failure violation and often sacrifice terminal
completion. Posterior chance improves final goal error, neighbour displacement
and terminal completion relative to posterior mean, but slightly worsens
normalized violation magnitude and still produces no strict successes. This
is not sufficient decision-value evidence.

## Scientific interpretation

This result rejects a weak version of the hypothesis: propagating synthetic
pose particles through a chance-constrained one-step selector is not by itself
enough to produce general precision execution. Correctly fusing independent
views narrows the posterior and changes the selected chance level, but does
not change that conclusion. The result does not reject the full
active-constraint-belief hypothesis because the benchmark still lacks:

- full SE(3) geometry and rotations;
- rendered multi-view tracking and calibrated tracker covariance;
- a learned vision/proprioception/contact belief;
- wrench-conditioned belief updates;
- a short-horizon optimizer that predicts contact and movable-body dynamics;
- a matched recurrent residual baseline;
- multiple seeds and tolerance curves; and
- real-robot evidence.

R3-gamma has now executed the immediate short-horizon diagnostic proposed
here. A three-step MuJoCo branch improves some posterior-controller terminal
and goal metrics but still obtains 0/12 strict successes and 100% episodes
with a hard failure. The next controller experiment must therefore propagate
contact identity and constraint activation jointly with full SE(3) state,
rather than adding a larger residual network or a longer pose-only horizon.
Point-state, posterior-mean, posterior-aware and recurrent controllers must
then be retuned on validation separately and compared over identical held-out
seeds and declared compute budgets. See
`R3_GAMMA_SHORT_HORIZON_DIAGNOSTIC_20261127.md`.

Machine-readable held-out metrics are in
`research_results/r3_beta_closed_loop_test_20261127/report.json`.
