# R2 partial-observation action-alias contract

Date: 2026-11-27
Status: privileged information contract passed; learned-estimator R2 remains open

## Question

Can a shared action–observation history contain decision information that is
absent from the current pose, current wrench and current contact category?

This is the next diagnostic after the clean action-alias contract. It is not a
learned estimator result, controller result or real-robot result.

## Construction

Four MuJoCo scenes contain a hidden static boundary at `-X`, `+X`, `-Y` or
`+Y`. The payload executes the same cross-shaped probe in every scene and
returns to the same centre pose. At the final decision instant all scenes have:

- the same payload pose;
- zero measured wrench;
- no current contact;
- the same categorical interaction summary; and
- the same action history.

One earlier probe waypoint touches the hidden boundary. Wrench direction and
contact-event timing therefore reveal the hidden side. The oracle residual
moves along the historical contact normal, away from the boundary.

The boundary pose and MuJoCo contact patch are evaluation-only. The deployed
history contains only commanded Cartesian deltas, payload pose, six-axis
wrench and a contact-event channel. The latter is an analytical ablation, not
a required proposed-method input.

## Deterministic action ceiling

| Representation | Unique states | Conflicting states | Best deterministic oracle-action accuracy | Conditional entropy |
| --- | ---: | ---: | ---: | ---: |
| current pose + current wrench + current category | 1 | 1 | 25% | 2.0 bits |
| current state + action history | 1 | 1 | 25% | 2.0 bits |
| contact-event history | 4 | 0 | 100% | 0.0 bits |
| wrench history | 4 | 0 | 100% | 0.0 bits |
| privileged hidden geometry | 4 | 0 | 100% | 0.0 bits |
| privileged patch memory | 4 | 0 | 100% | 0.0 bits |

The result establishes only that sequential physical response can resolve an
instantaneously aliased scene. It also falsifies another weak novelty claim:
this clean probe does not require a rich sparse belief, because contact-event
timing or raw wrench history already identifies the answer exactly.

## Consequence

The learned R2 experiment must make raw response history non-trivial while
remaining physically identifiable:

1. randomize camera occlusion, force bias/noise, friction, compliance and
   boundary geometry;
2. vary probe timing and upstream nominal action so contact time is not a task
   identifier;
3. include multi-contact cases whose net wrench is ambiguous;
4. train only on development geometry/mechanism generators;
5. compare current point state, instantaneous wrench, event history, matched
   recurrent raw history and explicit hybrid mechanics belief; and
6. score action regret, posterior NLL/calibration, false-safe rate and latency
   on held-out geometry, layout and mechanism compositions.

An explicit belief supports the paper only if it improves held-out decision
value or calibration over the matched raw-history model. Merely decoding this
probe is insufficient.

## Reproduction

```bash
PYTHONPATH=. /path/to/python-with-mujoco \
  scripts/precision_layer/audit_partial_observation_action_aliasing.py \
  demo/precision-insertion/research_results/\
r2_partial_observation_alias_contract_20261127/report.json
```

The report must remain marked `not_R2`, `not_R3` and
`not_real_robot_evidence`.
