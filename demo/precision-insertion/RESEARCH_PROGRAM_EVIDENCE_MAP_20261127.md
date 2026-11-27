# Evidence map: staged generalizable precision-manipulation program

Date: 2026-11-27  
Status: authoritative progress and transition contract

This document connects the undergraduate cylinder study to the separate RSS
program without treating cylinder insertion as evidence of task
generalization.  The scientific unit of the RSS work is a normalized
constraint margin and its calibrated posterior, not a named task.

Authoritative specifications:

- undergraduate protocol: `UNDERGRADUATE_THESIS_PROTOCOL_20261127.md`;
- manipulation-wide research decision and go/no-go gates:
  `RSS_MANIPULATION_WIDE_PRECISION_RESEARCH_DECISION_20261127.md`;
- RSS method hypothesis: `RSS_ZERO_SHOT_PRECISION_LAYER_20261127.md`;
- RSS method implementation contract:
  `RSS_ACTIVE_CONSTRAINT_BELIEF_METHOD_20261127.md`;
- RSS novelty stress test: `RSS_NOVELTY_STRESS_TEST_20261127.md`;
- RSS benchmark: `RSS_ZERO_SHOT_PRECISION_BENCHMARK_20261127.md`;
- semantic compiler protocol: `VLA_CONSTRAINT_COMPILER_PROTOCOL_20261127.md`;
- sparse interaction/action-alias contract:
  `R2_ACTION_ALIASING_CONTRACT_20261127.md`.

## 1. Claim tree

### Undergraduate claim

For one cylindrical key/socket system, determine whether continuous visual
pose correction, proprioceptive contact adaptation and their fixed handoff
resolve different phases of physical uncertainty.

This is a phase-observability claim.  It is not zero-shot geometry, task or
policy generalization.

### RSS claim

For rigid-body manipulation specified by compositional geometric/contact
constraints, determine whether one frozen, policy-agnostic execution layer can
improve precision on held-out geometry, layout, constraint composition and
upstream policy by maintaining a calibrated belief over active constraint
margins.

The research object is a precision-critical interval inside a general
manipulation rollout, not a family of named tasks.  Insertion, dense-clutter
extraction, narrow-gap placement and guided contact are deliberately treated as
held-out physical manifestations of shared failure mechanisms rather than as
separate skill heads.  Generality must be shown by one frozen estimator and
controller with no task ID or manifestation-specific branch.

The RSS claim is not established by adding more cylinder clearances.  It
requires a task-ID-free representation, leakage-free held-out splits and
cross-manifestation real evidence.

## 2. Stage and evidence matrix

| Gate | Required artifact or observation | Evidence that passes the gate | Current status |
| --- | --- | --- | --- |
| U0: instrumentation contract | frozen end effector, fixture, physical clearance, `T_tool_key`, calibration and synchronized logger | digested configuration plus one replayable synchronized episode | incomplete: static camera/robot assets exist; the final end-effector/contact-policy match is not frozen |
| U1: visual commissioning | same-session localization initializes MV-GoTrack before pickup | continuous tracker log and video through pickup, lift, transfer and stopped pre-contact hold | latest NAS audit: 0/24 complete; only one run has episode video and none has accepted initialization, native first pose, pose stream or continuity audit. Four 2026-11-27 plan-only attempts exited 1 before recording/tracker evidence, with no preserved diagnostic. Commit `6552282` adds non-blocking local pipeline-log capture for future receipts; it does not retroactively diagnose these runs. |
| U2: contact commissioning | frozen proprioceptive policy and matching physical tool/key support | shadow, zero-action and real contact-start rollouts with robot state/action logs | gap-5 simulation passed; no policy-controlled real rollout and current hardware model mismatch remains |
| U3: autonomous handoff | shared guarded approach from both nominal and visually corrected states | no human repositioning; identical handoff event contract in `O`, `V`, `P`, `VP` | missing |
| U4: commissioning pilot | blinded outcome labels and invalid-trial accounting | pilot estimates effect size, runtime and invalid rate without entering the final analysis | missing |
| U5: undergraduate final study | frozen randomized `O/V/P/VP` matrix | preregistered trial count, paired evidence, Wilson intervals and declared contrasts | missing |
| R0: task-agnostic program contract | constraint-program schema and split audit | structural tests plus rejection of Z1--Z4 leakage | passed structurally: v3 generates 48/12/24 train/validation/test programs with 4--8 entities, six frozen predicate primitives, 28 train and 12 test non-isomorphic graph classes, and zero split-audit violations; it emits no task/archetype label |
| R1: procedural constraint world | generator for geometry, layouts, graph compositions and corrupted nominal trajectories | train/validation/test index whose joint hold-out passes the leakage audit | not passed: structural-v3 is now bound to 84 variable-entity MuJoCo worlds with SE(3) trajectories, train/test-disjoint physical primitive kinds, exact evidence bindings, native contact for every counterpart index and satisfied/violated support for every predicate type. Physics revision v4 adds evaluation-only sparse contact-patch centroids, normals, signed gaps, covariance and integrated wrench to the existing matched fixed-contact dwell/slide, shallow movable touch/no-transfer and deeper movable push/transfer segments; these labels are not deployment inputs. The interaction sidecar defines both relative motion and movable response as task-relative contact-interval states normalized by the smallest declared metric tolerance and latched until release. Fresh seeds 251 and 263 have non-zero interval-level sticking, sliding, no-transfer and transfer support in train and test. Validated mesh families, calibrated observations/dynamics, independently implemented upstream policies and real cross-manifestation sequences remain missing. |
| R2: active-constraint identifiability | point-state, raw-history and explicit-belief estimators | calibrated margin/contact predictions on held-out graph compositions | synthetic categorical-identifiability gate passed; full R2 remains open. Seed-211 validation freezes the model weighting and transitions before fresh seeds 251 and 263. With oracle contact, the two-seed structured phase/relative/response macro-F1 means are 85.68/72.91/88.27%, versus point 52.03/39.08/61.06% and causal history 52.03/56.00/59.55%. In the clean action-alias contract, categorical state and pose have a 25% deterministic action ceiling, while known geometry, instantaneous privileged wrench and privileged sparse patch each reach 100%. In the partial-observation contract, all cases return to the same pose, zero wrench and no-contact state after the same cross probe: current state and action history remain at 25%, but raw wrench history and binary contact-event timing both reach 100%. A backend-independent first-order geometry propagator maps pose mixtures to signed-gap and sparse-patch moments, and a minimal Bayesian primitive combines that prior with an externally calibrated response likelihood without threshold heuristics or single-contact normalization. The first geometry-prior-free patch-response GRU fails the joint holdout: test contact recall is 0.48%, ECE 0.1532 and NLL 0.2921, worse than the constant-prior NLL 0.2124. It must not enter the posterior or controller. The next frozen development step is a patch-frame normal/tangential likelihood on a fresh seed. Policy diversity and synchronized real cross-manifestation histories remain missing. |
| R3: decision value of belief | matched controllers and action/time budgets | posterior-aware controller beats point-state MPC and implicit recurrent residual | analytical one-step and three-step MuJoCo diagnostics are implemented; R3-gamma validation selects `alpha=0.50`, but every controller still has 0/12 strict successes and 12/12 episodes with a hard failure on the joint-held-out test; with the same eight-particle/action budget, the posterior horizon improves terminal completion and final goal error over its one-step ablation but worsens violation-step rate, costs roughly four times the decision latency and does not beat the point horizon on normalized violation. R3 remains failed. The next gate is not a longer pose-only horizon: the estimator must first pass paired action-alias cases with joint SE(3), sparse patch/contact topology, activation and nuisance-physics transitions, against categorical and matched recurrent baselines. |
| R4: policy-agnostic zero-shot transfer | at least three upstream interfaces with one policy class held out | the same frozen layer improves planner, imitation/diffusion and held-out VLA/policy class | missing |
| R5: real modular benchmark | reproducible manifestations spanning at least four constraint motifs | tolerance sweeps, violation metrology and complete episode evidence without test-task updates | missing |
| R6: semantic compiler | language/scene to constraint-program model | graph-generation error separated from execution error; frozen executor unchanged | deterministic provider-independent request builder, hashed frozen prompt, strict no-repair response parser, evaluation schemas, vocabulary/grounding validator and graph/entity scorer are implemented and tested; model benchmark outputs, direct-VLA baseline and physical compiled-program execution remain missing |

## 3. Dependency order

```text
U0 -> U1 -> U3 -> U4 -> U5
  \-> U2 -/

R0 -> R1 -> R2 -> R3 -> R4 -> R5 -> R6
```

The two tracks may run in parallel after their contracts are frozen, but
evidence cannot be substituted across them.  In particular:

- a successful MV-GoTrack cylinder episode does not pass R2;
- a simulation proprioceptive policy does not pass U2 without matched real
  hardware evidence;
- a VLA that selects a named skill does not pass R6 unless its generated
  constraint program is evaluated independently;
- average task success does not pass R3 without a matched point-state control
  baseline and belief calibration.

## 4. Undergraduate experiment outputs that legitimately inform RSS

The thesis contributes measurements, not generality claims:

1. phase-resolved failure and latency distributions;
2. visual residual versus physical outcome under visibility changes;
3. proprioceptive recovery versus fixed stroke from a matched contact-start
   distribution;
4. cases where visual and contact evidence agree or conflict;
5. synchronized raw records suitable for designing the RSS observation model.

These results determine sensor history length, required update rate, useful
contact labels and the handoff boundary for R1--R2.  They do not determine the
RSS architecture or held-out split.

## 5. RSS hypothesis ladder

Test the cheapest falsifiable hypothesis first.

| Step | Hypothesis | Required comparison | Stop or narrow when |
| --- | --- | --- | --- |
| H1 | constraint margin is a transferable state interface | geometry-conditioned point state versus task-specific state | the shared evaluator needs task IDs or task-specific heads |
| H2 | distributional belief is identifiable | explicit belief versus raw history and posterior mean | held-out calibration/contact identity is no better |
| H3 | uncertainty has decision value | posterior-aware MPC versus point-state MPC | matched point-state control is equivalent |
| H4 | one residual interface transfers across base policies | seen and held-out policy classes | gains occur for only one policy/backbone |
| H5 | composition transfers zero-shot | held-out constraint graph topology and geometry/layout | test-specific training or controllers are required |
| H6 | the simulation result survives physics | preregistered real tolerance sweeps | gains vanish without test-fixture tuning |

Only after H1--H3 pass should a learned residual controller be introduced.
Otherwise a larger policy can conceal an invalid belief claim.

## 6. Shared measurement vocabulary

Every RSS manifestation reports the same quantities, even when its visual
appearance and task semantics differ:

- signed residual `rho_k` and normalized margin `rho_k / tau_k`;
- posterior violation probability `P(rho_k < 0)`;
- active constraint/contact identity;
- nominal and residual Cartesian actions in declared frames;
- measured constraint violation magnitude and duration;
- environment disturbance where applicable;
- success across a physical tolerance sweep;
- residual intervention count, norm, latency and path/time overhead.

This vocabulary prevents the benchmark from becoming a collection of
unrelated task-specific success criteria.

## 7. Immediate next evidence

### Undergraduate track

1. freeze the physical end effector and `T_tool_key` contract;
2. record one same-session FoundPose-to-MV-GoTrack physical sequence through
   the pre-contact hold;
3. commission the matched proprioceptive contact policy;
4. execute a small balanced `O/V/P/VP` pilot and freeze the final trial plan.

Once U1 produces a pose journal, export it without changing the live pipeline:

```bash
PYTHONPATH=. /path/to/python \
  scripts/precision_layer/export_physical_observation.py \
  RUN/mvgotrack/mvgotrack_pose_stream.jsonl PROGRAM.json EXPORT_DIR \
  --case-id physical_episode_0001 --partition validation \
  --entity-id payload --object-name TRACKER_CAD_OBJECT \
  --controller-trace RUN/controller_traces/lift_*/controller_trace.json \
  --controller-trace RUN/controller_traces/transfer_*/controller_trace.json
```

The resulting `observation.json` contains deployment-visible inputs only;
`physical_export_manifest.json` records hashes, missing modalities and clock
pairing skew. No pose covariance is invented when MV-GoTrack does not publish
one. When a controller trace exists its measured arm state and six-axis wrench
are preserved; no controller trace is required merely to inspect the tracker
stream.

Audit the exported sequence before fitting or scoring an estimator:

```bash
PYTHONPATH=. /path/to/python \
  scripts/precision_layer/audit_physical_observation.py \
  EXPORT_DIR/observation.json PROGRAM.json \
  --entity-id payload \
  --export-manifest EXPORT_DIR/physical_export_manifest.json \
  --output EXPORT_DIR/admission_audit.json
```

This is an evidence-availability report, not an execution blocker.  In
particular, the existing Franka traces expose joint state and wrench but not a
Cartesian payload delta.  The estimator can use a current tracker pose as a
measurement-only update, but must not treat the first three joint deltas as
XYZ.  If both Cartesian propagation and the current visual pose are absent,
that interval is scientifically unidentifiable until FK or another measured
motion source is supplied.

The latest accessible AutoDex controller record
`20261022_105828_126084` contains two measured lift/transfer traces with 466
deduplicated samples and 466/466 six-axis wrench samples over 64.51 s.  It has
no MV-GoTrack pose journal and no per-sample causal command.  Measured `q`
differences are therefore retained as response rather than relabelled as
`base_action`.  The record demonstrates controller-state/wrench availability
only and cannot be scored as a physical active-constraint belief episode.

### RSS track

1. replace the beta primitive worlds with validated mesh-family generators,
   observation/calibration corruption and genuinely independent upstream
   policy implementations; the variable-entity compositional backend is now
   the executable binding target rather than the legacy fixed-entity world;
2. generate each candidate joint Z1--Z4 split and run `python3 -m
   precision_layer.audit INDEX.json`;
3. extend the privileged world state with variable-size sparse interaction
   patches: object-local coordinates, covariance, normal, signed gap, relative
   motion, contact topology and observable integrated wrench;
   deployment-visible exports must satisfy
   `config/precision_mechanics_world_belief.schema.json`, which permits
   unknown values but forbids simulator contacts, exact contact force and
   pointwise pressure from entering the estimator interface;
4. extend the passed clean and partial-observation action-alias contracts into
   learned paired histories with the same current pose, wrench and categorical
   state but opposite oracle corrections under noisy/occluded multi-contact,
   randomized probe timing and held-out mechanism generators;
5. compare point state, pose Gaussian, the frozen categorical interval belief,
   matched raw history, pose-plus-contact-centroid, sparse hybrid belief and a
   dense/privileged upper bound under matched action and compute budgets;
6. require the sparse hybrid belief to improve margin/contact predictive NLL,
   calibration and oracle residual-action regret on fresh held-out generators;
   only then resume R3 controller training with action-conditioned joint
   SE(3)/patch/topology/activation transitions.

The current MuJoCo adapter can be checked against the independent cylinder
environment with `scripts/precision_layer/validate_blind_assembly_adapter.py`.
That check validates frame and metric semantics only. It does not pass R1,
because one cylinder family contains neither the required geometry diversity
nor held-out constraint compositions.

The R1-alpha corpus is generated with:

```bash
PYTHONPATH=. /path/to/python-with-mujoco \
  scripts/precision_layer/generate_physics_corpus.py OUTPUT_DIR
```

It deliberately records `passes_R1: false`. Primitive shape holdout and
task-name-free margin traces prove that the data contract is executable, but
they are not a publishable zero-shot benchmark by themselves.

## 8. Completion rule

The undergraduate thesis is complete only at U5.  The RSS research program is
not supported by real evidence until R5.  R6 strengthens semantic usability
but is not necessary for the core precision-execution claim.  Status prose,
software readiness and demonstration videos are supporting evidence, not
substitutes for the gate-specific artifacts above.
