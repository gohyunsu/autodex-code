# R3-gamma short-horizon contact-dynamics diagnostic

Date: 2026-11-27
Status: closed-loop simulation falsification diagnostic; **R3 is not passed**

## Question

R3-beta showed that a one-step posterior chance selector can reduce some
disturbance metrics but cannot complete the held-out precision programs
without hard failures. R3-gamma tests the next narrower hypothesis:

> Does predicting three steps of contact and movable-body response make a
> calibrated pose posterior decision-useful, when task names are absent and
> all controllers receive the same constraint program and nominal motion?

This is not a claim that oracle MuJoCo dynamics are deployable. It is a
falsification test for whether horizon alone repairs the one-step failure.

## Matched comparison

At every decision, the horizon controllers receive the same 26 first-step
residual candidates, three nominal increments, constraint evaluator and
MuJoCo state. The point controllers branch one exact MAP or posterior-mean
state. Both posterior modes use the same deterministic eight-particle subset
of the 32-particle belief. The one-step posterior mode is a horizon ablation;
its action, belief and candidate budgets are matched, while its shorter
physics rollout necessarily requires less computation.

Each physics branch preserves the current movable-neighbour state, replaces
the payload pose with the candidate state hypothesis, executes the candidate
residual only on the first increment, and then follows the shared nominal
increments. A hard predicate's chance risk is the posterior probability that
its normalized margin becomes negative at least once within the branch.

The synthetic multi-view measurements use the generator-consistent Gaussian
fusion from R3-beta. Current active-predicate probabilities are held fixed
inside each three-step branch; this limitation is important because the
proposed method ultimately needs joint state/contact/activation transitions.

## Validation-only chance-level selection

The chance level was selected on ten validation cases by the preregistered
lexicographic rule: maximize strict success, minimize any hard failure,
maximize terminal completion, minimize normalized violation, minimize final
goal error, then choose lower alpha on an exact tie.

| Alpha | Success | Any hard-failure violation | Terminal completion | Normalized violation | Final goal error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 30% | 70% | 70% | 1.211 | 1.077 mm |
| 0.25 | 30% | 70% | 70% | 1.218 | 1.083 mm |
| **0.50** | **30%** | **70%** | **70%** | **1.207** | **1.092 mm** |
| 0.75 | 30% | 70% | 70% | 1.222 | 1.045 mm |

This selects and freezes `alpha=0.50` before the test report is read. The
machine-readable selection record is
`research_results/r3_gamma_short_horizon_test_20261127/chance_alpha_selection.json`.

## Joint-held-out test

The twelve test cases jointly hold out geometry family, layout generator,
constraint composition and upstream policy class.

| Mode | Strict success | Terminal completion | Any hard failure | Violation-step rate | Mean normalized violation | Final goal error | Neighbour displacement | Mean decision time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base only | 0% | 66.67% | 100% | **59.58%** | 6.256 | 2.468 mm | 32.839 mm | 3.06 ms |
| MAP horizon | 0% | 33.33% | 100% | 61.46% | **4.148** | 1.450 mm | **6.750 mm** | 11.52 ms |
| Posterior-mean horizon | 0% | 33.33% | 100% | 61.46% | **4.148** | 1.450 mm | **6.750 mm** | 11.22 ms |
| Posterior chance, one step | 0% | 25.00% | 100% | 61.04% | 4.214 | 1.419 mm | 6.767 mm | 19.63 ms |
| Posterior chance, three steps | 0% | **41.67%** | 100% | 64.38% | 4.205 | **1.246 mm** | 6.791 mm | 79.93 ms |

All strict successes remain zero and every mode violates at least one active
hard predicate in every test episode. The posterior horizon improves terminal
completion, final goal error and normalized violation magnitude relative to
its belief/action-matched one-step ablation, but increases the fraction of
violating steps and slightly increases neighbour displacement. It also
does not beat the point horizon on normalized violation magnitude. Therefore
R3 remains failed.

The reported decision times were measured on the current workstation and are
diagnostic, not real-time guarantees. Geometry evaluation dominates the
one-step posterior cost, while adding short MuJoCo branches raises mean
posterior latency from 19.63 to 79.93 ms in this primitive world.

## Consequence for the research hypothesis

This result rejects another weak paper direction: adding a short physics
horizon to pose-particle chance control is not sufficient. The missing state
is not just farther-future payload position. The next experiment must model
the coupled transition of:

- constraint activation and stage completion;
- contact identity and mode;
- geometry/model-form uncertainty;
- vision/proprioception/wrench evidence; and
- full SE(3) state under a shared compute budget.

A matched recurrent residual remains necessary to test whether explicit
belief semantics have decision value beyond raw history. No controller should
be trained until the physical and simulated belief interfaces expose those
variables without task IDs.

Machine-readable held-out metrics are in
`research_results/r3_gamma_short_horizon_test_20261127/report.json`.
