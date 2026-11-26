# R3-alpha posterior-controller diagnostic

Date: 2026-11-27
Status: interface and falsification diagnostic; **R3 is not passed**

## Question

Can a posterior-aware decision rule improve the next local Cartesian
correction when every adaptive comparator receives the same nominal action,
residual candidates, geometry evaluator and action/time budget?

This is deliberately independent of insertion or any named manipulation
skill.  The controller receives only:

- a nominal Cartesian action from an upstream policy;
- weighted payload-position hypotheses;
- active probabilities for the hard predicates in a constraint program;
- normalized signed margins from a supplied geometry/physics evaluator; and
- a shared local residual candidate set.

`precision_layer.posterior_controller` implements three reductions of the
same belief:

1. `map_point`: evaluate the most likely state hypothesis;
2. `posterior_mean`: evaluate the weighted mean state;
3. `posterior_chance`: evaluate violation probability over all particles.

The base policy uses only the zero residual.  The adaptive modes use the same
nine residual candidates: zero and four tolerance-scaled displacements along
each of two axes transverse to the nominal motion.  If no candidate satisfies
the chance condition, the selector returns the least-violating candidate and
records infeasibility; it does not add an execution abort.

## Evidence separation

`precision_layer.controller_diagnostic` first freezes every decision from the
deployment-visible observation, known geometry and constraint program.  Only
after all decisions are fixed does it open privileged waypoint labels to
evaluate the selected action.  This is the same observation/label separation
used by R2.

The committed aggregate report is:

`research_results/r3_alpha_20261127/report.json`

Reproduction command:

```bash
PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/run_controller_diagnostic.py \
  /tmp/precision_obs_beta_contacttruth2_20261127.0yKj74 \
  demo/precision-insertion/research_results/r3_alpha_20261127 \
  --particle-count 64 --seed 17 --summary-only
```

The input manifest SHA256 is
`36bd62efa9b49a85937b34e0b366ebeff77a1a6ceb3b49d1ae59d3d32667c73d`.

## Result on validation plus joint-held-out test cases

There are 22 cases and 880 one-step decisions per mode.  `alpha=0.1`, pose
noise is 1.5 mm, process noise is 0.5 mm and the program tolerance scales the
candidate actions.

| Mode | Any active hard violation | Mean normalized violation | Mean intervention | Chance-feasible set exists |
| --- | ---: | ---: | ---: | ---: |
| Base only | 39.43% | 3.114 | 0.000 mm | 16.02% |
| MAP point | 54.20% | 3.141 | 1.508 mm | 61.82% |
| Posterior mean | 41.02% | **2.939** | **1.005 mm** | 72.05% |
| Posterior chance | 46.14% | 3.020 | 1.413 mm | 19.89% |

This is a negative result for the current posterior-aware control claim.
Posterior chance reduces violation magnitude relative to the base and MAP
point rules, but it increases binary violation rate and is worse than the
posterior mean.  The result therefore does not establish decision value for
uncertainty.

Chance constraints and violation metrics include only predicates declared
`hard=true` and `terminal_role=failure`. A hard success predicate such as
required contact is evaluated by terminal stage completion; it is not counted
as a violation merely because contact has not yet been achieved.

## Why this does not decide R3

- The diagnostic is one-step counterfactual, not a closed-loop rollout.
- Predicate activation used for scoring is fixed to the nominal trajectory.
- The local evaluator does not propagate contact or movable-neighbour
  dynamics after a residual action.
- Pose hypotheses are synthetic and not a calibrated tracker posterior.
- The belief is the non-learned constraint ensemble baseline, not the proposed
  active-constraint graph belief.
- The residual basis is local and analytical; no matched recurrent residual
  baseline exists yet.

The next valid R3 experiment must replace this diagnostic with closed-loop
rollouts in which each selected residual changes the subsequent state,
observation, contact mode and predicate activation.  It must compare the
proposed calibrated belief against point-state, posterior-mean and matched
raw-history controllers under the same rollout seeds and budgets.  Until then,
the correct conclusion is that the controller interface is executable but the
scientific R3 hypothesis remains unverified.
