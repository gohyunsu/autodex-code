# R2 action-aliasing representation contract

Date: 2026-11-27
Status: privileged microbenchmark contract passed; learned-estimator R2 remains open

## Question

Can the proposed representation distinguish physical states that have the
same payload pose, nominal action and categorical interaction summary, but
require opposite residual corrections?

This is a necessary interface test, not evidence that a learned sparse-patch
belief works.  Every contact patch and oracle residual in this diagnostic is
read directly from MuJoCo privileged state.

## Construction

Four MuJoCo scenes share:

- the same spherical payload pose;
- zero nominal action;
- the same environment counterpart role; and
- `sustained / sticking / static` categorical interaction state.

One static boundary contacts the payload from `-X`, `+X`, `-Y` or `+Y`.
MuJoCo supplies the world contact normal on the payload.  Five residual
candidates are shared across all cases: zero and plus/minus 2 mm on X/Y.  The
oracle action is the candidate with the greatest displacement along that
measured normal.

The compositional MuJoCo labels now preserve a privileged sparse patch for
each contacted entity:

- force-weighted world and object-local centroid;
- payload-local patch covariance;
- normal on the payload;
- minimum and force-weighted signed gap; and
- integrated force and torque about the payload centre.

These quantities are evaluation-only.  They are not added to the deployable
observation sequence.

## Deterministic action ceiling

| Representation | Unique represented states | Conflicting states | Best deterministic oracle-action accuracy | Conditional entropy |
| --- | ---: | ---: | ---: | ---: |
| categorical interaction | 1 | 1 | 25% | 2.0 bits |
| categorical + payload pose | 1 | 1 | 25% | 2.0 bits |
| geometry point state | 4 | 0 | 100% | 0.0 bits |
| instantaneous world wrench | 4 | 0 | 100% | 0.0 bits |
| privileged sparse patch | 4 | 0 | 100% | 0.0 bits |

The result proves only that the existing categorical belief and payload pose
discard a variable required by this correction.  It does **not** establish a
sparse-patch contribution: both a known-geometry point state and the current
privileged world wrench solve the clean four-case contract perfectly.  This
scene is therefore a useful categorical-representation falsifier but an
inadmissible demonstration of structured multimodal inference.

## Consequence

The next admissible experiment must add partial observability and history
without changing the physical pair:

1. corrupt or occlude payload/counterpart pose so current geometry alone is
   ambiguous;
2. provide the same multi-view, action, proprioception and wrench history to
   every deployable estimator;
3. compare geometry point, instantaneous wrench, pose Gaussian, categorical
   interval belief, matched recurrent raw history and learned sparse hybrid
   belief;
4. hold out geometry family and layout generator; and
5. report action regret, candidate violation calibration, patch/contact NLL
   and inference latency under matched budgets.

If the learned sparse belief does not beat the geometry-conditioned point and
matched raw-history baselines, the representation novelty fails.  A longer
pose-only controller horizon is not a substitute for this test.

## Reproduction

```bash
PYTHONPATH=. /path/to/python-with-mujoco \
  scripts/precision_layer/audit_interaction_action_aliasing.py \
  OUTPUT/report.json
```

Authoritative machine-readable output:
`research_results/r2_action_alias_contract_20261127/report.json`.
