# Research decision: a manipulation-wide precision layer

Date: 2026-11-27
Status: research design; no empirical superiority is claimed

## 1. Decision

The RSS project should not be framed as a collection of insertion, extraction,
narrow-gap placement and guided-motion skills.  It should study one shared
problem that appears inside many manipulation rollouts:

> During a precision-critical interval, infer which geometric/contact
> constraints are active and how close they are to violation, then refine a
> nominal action using the posterior uncertainty over those constraint states.

The scientific object is therefore a **precision-critical interval**, not a
named task.  A rollout is precision-critical when the uncertainty of a
task-relevant quantity is not small relative to its admissible tolerance.  A
peg entering a hole, an item leaving dense clutter, an object passing through
an aperture and a tool following a guide can instantiate the same research
problem without sharing a task label.

This is deliberately narrower than “all manipulation.”  The defensible first
domain is rigid or approximately rigid manipulation with measurable geometry,
contact and disturbance constraints.  Deformable objects, dynamic throwing,
unknown articulations and semantic task discovery are out of scope for the
low-level precision claim.

## 2. Proposed working title

**Constraint-Belief Precision Layer for Zero-Shot Manipulation Execution**

Alternative short name: **PrecisionLayer**.

The title should not contain insertion, assembly, clutter or VLA.  Those are
evaluation manifestations or upstream components, not the proposed method.

## 3. Central hypothesis

Let a task program define signed normalized margins

```text
rho_k(x, G, C) > 0  satisfied
rho_k(x, G, C) = 0  boundary
rho_k(x, G, C) < 0  violated
```

for geometric/contact predicate `k`, geometry `G` and constraint program `C`.
The method first maintains a task-independent physical posterior

```text
B_world,t = p(S_t, H_t, Theta | vision_0:t,
                                 proprioception_0:t,
                                 action_0:t-1,
                                 G),
```

where `H_t` is a variable-size set of sparse geometry-conditioned
proximity/contact-patch hypotheses.  The task-relative belief is then the
push-forward of that posterior through the supplied constraint program:

```text
B_C,t = (rho_C)_# B_world,t
      = p({rho_k, dot_rho_k, a_k, J_k}_k | B_world,t, G, C).
```

The task program changes the query and decision objective, not the estimate of
what is physically happening.  Contact topology is a discrete latent event,
but `sticking`, `sliding`, `transfer` and `jam` are derived from patch gap,
relative velocity, wrench and task progress rather than used as the primary
state vocabulary.

The falsifiable hypothesis is:

> An action-conditioned posterior over physically admissible, object-centric
> interaction patches is a more transferable decision state for local
> precision correction than a visual point pose, categorical contact modes,
> global pose covariance, or matched-capacity raw observation history.  Task
> margins are queries of this task-independent world posterior rather than a
> second task-specific physics estimator.

The novelty is not “using belief,” naming contact modes, or inserting a
differentiable simulator.  It is the combination of:

1. variable-size, geometry-induced hybrid mechanics belief whose continuous
   variables obey shared gap, motion, wrench and unilateral-contact structure;
2. sequential fusion of visual and proprioceptive/contact evidence;
3. task-program projection into calibrated constraint risk without changing
   the physical posterior;
4. policy-agnostic residual correction derived from that posterior; and
5. transfer to held-out geometry, layout, constraint composition and upstream
   policy without test-instance learning.

If the explicit belief does not outperform point-state and raw-history
baselines under those holdouts, the central claim fails even if average task
success increases.

The word `hybrid` is essential rather than cosmetic.  Gap, relative velocity,
wrench and physical parameters are continuous, but contact creation and
destruction change the feasible-motion manifold.  A single smooth latent can
average incompatible left/right or single/multiple-contact hypotheses.  The
method therefore preserves a mixture over geometry-induced active sets while
deriving `contact`, `stick/slide`, `transfer` and `jam` only as diagnostic
queries.  It never uses those human-readable categories as the sufficient
state supplied to the controller.

### 3.1 Precision-criticality is relative, not a task label

The layer must not be enabled because a rollout has been named insertion,
extraction, placement or assembly.  Given a short nominal rollout, define

```text
r_k,t = P(rho_k(x_t+H, G, C) < 0 | b_t, u_nom,t:t+H)
chi_t = max_k r_k,t.
```

An interval becomes precision-critical when `chi_t` exceeds a declared risk
level, or equivalently when state uncertainty is not small relative to a
relevant tolerance.  This definition includes pre-contact narrow passages,
disturbance-sensitive motion and contact transitions; it is not restricted to
contact-rich skills.  Easy free-space motion should pass through the upstream
policy unchanged.

This is not a claim about all manipulation physics.  The zero-shot claim is
restricted to unseen geometry, layout, graph composition, upstream policy and
physical manifestation **within a frozen physical-predicate vocabulary**.
Unseen deformable dynamics, articulations or new predicate semantics require a
separate extension and cannot be counted as zero-shot evidence here.

### 3.2 Accuracy is constraint satisfaction, not endpoint pose error

The target is not a universally smaller Cartesian pose error.  The same pose
error can be harmless in free space, catastrophic near a neighbour, or useful
while establishing required contact.  Manipulation accuracy is therefore
defined by the distribution of task-relevant normalized margins over the
whole precision-critical interval:

```text
precision quality = low violation probability and severity
                    + low unintended disturbance
                    + completion under a declared intervention budget.
```

This definition covers pre-contact and contact-rich motion with one interface.
It also prevents the benchmark from becoming a bag of named tasks: insertion,
clutter extraction and narrow-gap transfer are different physical
manifestations of shared margin and contact-state estimation problems.  A new
manifestation counts as zero-shot evidence only when it can be expressed with
the frozen predicate vocabulary and is executed without a task-specific head,
controller branch or test-instance update.

### 3.3 Representation richness is not the contribution

A denser state is not automatically a better belief.  Exact pointwise contact
pressure is not identifiable from ordinary multi-view vision and robot
proprioception, and a full surface field can be unnecessary for rigid-body
control.  The primary representation therefore uses sparse interaction-patch
hypotheses with distributions over object-local position, normal, signed gap,
relative motion and observable integrated wrench.  A dense contact field is a
matched upper bound or ablation, not the default method.

The scientific criterion is decision sufficiency.  The benchmark must include
paired histories with the same current pose, nominal action and categorical
contact label but opposite optimal corrections due to contact side, normal,
counterpart identity or active constraint.  If the proposed belief cannot
separate those pairs and lower oracle action regret relative to categorical
and raw-history baselines, no controller result supports the representation
claim.

## 4. Why this is manipulation-wide without being vague

The method never receives `insertion`, `extraction`, `placement`, `sliding` or
`wiping` as a controller input.  It receives entities, geometry and predicates
from a frozen vocabulary.

| Precision mechanism | Example normalized margin |
| --- | --- |
| relative-pose alignment | tolerance minus weighted SE(3) residual |
| clearance | signed separation minus required clearance |
| required contact | contact tolerance minus pair separation |
| forbidden contact | signed separation of forbidden pair |
| disturbance | allowed environment motion minus measured motion |
| path/manifold following | tolerance minus distance to manifold |
| terminal region | allowed pose-set distance margin |

Named tasks are only human-readable combinations of these mechanisms.  A
dense-object extraction may activate clearance, forbidden-contact and
disturbance predicates.  Narrow-gap placement can activate the same three in a
different order.  A mating operation adds relative-pose and required-contact
predicates.  A guided motion may share the contact and manifold predicates
without sharing object geometry.

Generalization is supported only when the same frozen estimator and controller
handle a held-out composition.  Adding more task names with task-specific
heads or branches is not evidence of generality.

## 5. System boundary

### 5.1 Upstream policy

A planner, diffusion policy or VLA produces a meaningful nominal Cartesian
action or short trajectory.  It owns long-horizon semantics and coarse motion.

### 5.2 Semantic compiler

A VLA or VLM may compile language and scene descriptions into the frozen
constraint-program schema.  It does not emit millimetre corrections in the
primary method.  Oracle programs are used for the core scientific evaluation;
learned compilation is evaluated separately so semantic parsing errors do not
confound low-level precision.

### 5.3 Precision layer

The shared layer:

1. recognizes the interval in which declared margins can become small;
2. updates the active-constraint belief from multi-view 6D evidence,
   proprioception and action history;
3. estimates calibrated violation risk and local constraint sensitivity;
4. refines only the local Cartesian action; and
5. returns the refined action, intervention magnitude and posterior risk.

It does not rediscover the task, replace grasp planning or retrain the base
policy at test time.

## 6. Research questions

### RQ1 — representation

Does explicit active-constraint belief predict signed margins, activation and
contact identity better on held-out compositions than:

- visual point pose;
- geometry-conditioned point state;
- pose Gaussian;
- matched-capacity recurrent raw-history latent; and
- task-specific belief upper bound?

### RQ2 — calibration

Do posterior violation probabilities remain calibrated under independent
changes in geometry family, layout/tolerance, visibility and contact regime?

Primary measures are Brier score, NLL, expected calibration error, false-safe
rate and credible-set coverage.  Mean pose error alone is insufficient.

### RQ3 — decision value

Under the same action, latency and intervention budget, does posterior-aware
control outperform:

- the frozen base policy;
- visual pose servo;
- point-state constrained MPC;
- matched recurrent residual;
- posterior-mean constrained MPC; and
- a task-specific adapted residual as a non-zero-shot upper bound?

### RQ4 — transfer

Do gains persist when holding out:

- Z1: geometry generator family;
- Z2: layout generator and physical tolerance;
- Z3: upstream policy class;
- Z4: predicate combination and graph topology; and
- Z5: a complete physical manifestation assembled from the known vocabulary?

The joint Z1–Z5 condition is the headline zero-shot test.  An unseen mesh from
the same generator or a random seed is not sufficient.

## 7. Clean primary apparatus

Use a Franka with a surveyed rigid payload mount for the primary causal study.
Removing the gripper and fixing the payload removes grasp/slip as a nuisance
variable.  Grasping is reintroduced only as a secondary robustness condition.

The workspace should use a modular datum plate with interchangeable geometry
and independently movable neighbours.  Multi-view RGB and standard Franka
proprioception are method inputs.  External metrology is evaluation-only and
must not enter the policy.

The real benchmark should span multiple physical mechanisms, for example:

1. narrow free-space passage;
2. disturbance-sensitive extraction and placement among movable neighbours;
3. terminal alignment followed by contact transition;
4. required-contact tangent motion; and
5. constrained path/manifold following.

These are experimental manifestations, not model branches.  At least one
complete manifestation and one predicate-graph topology are held out from all
training and model selection.

## 8. Training and evaluation protocol

### 8.1 Procedural corpus

Generate variable-size entity/constraint graphs, geometry, layouts, contact
modes and base-policy perturbations.  The same predicate evaluators produce
privileged simulator labels but are unavailable to the deployed estimator.

Train on primitive geometry families and graph classes that are disjoint from
test families.  Split by generators and graph isomorphism, not by random
trajectory.

### 8.2 Evaluation unit

Pair every base rollout with its precision-layer rollout using the same scene,
initial state and base action.  Report:

- minimum normalized active margin;
- total and worst constraint violation;
- false-safe and false-alarm rates;
- intervention count and magnitude;
- path/time/latency overhead;
- environment disturbance;
- tolerance-success curve; and
- task completion as a secondary outcome.

This avoids reducing all phenomena to one binary success label.

### 8.3 Base-policy diversity

Use at least three sources of nominal actions:

1. model-based planner;
2. imitation/diffusion policy; and
3. language-conditioned/VLA policy.

Hold out one entire policy class while training the precision layer.  Otherwise
“policy agnostic” means only that several policies were seen during training.

## 9. Required ablations

1. vision only;
2. proprioception only;
3. naive feature concatenation;
4. point pose plus uncertainty;
5. raw-history recurrent latent;
6. explicit margins without activation/contact identity;
7. full active-constraint belief;
8. posterior mean only versus posterior-aware risk;
9. oracle constraint program versus learned VLA/VLM compilation; and
10. rigid mount versus grasped payload.

The essential result is not that all modalities help.  It is that their value
changes with observability and that one posterior correctly expresses that
change without task-specific switching.

## 10. Novelty boundary against current work

Recent insertion world models already show one learned model across many part
geometries; insertion breadth is not enough.  Geometry-aware VLA residuals
already improve generic spatial action prediction; wrapping a VLA is not
enough.  Bayesian manipulation methods already show that belief can resolve
state aliasing or fuse vision and contact for uncertain pose; using a belief is
not enough.  Constraint interfaces already map language to geometric
trajectory constraints; a constraint language is not enough.

The gap remains only if the work demonstrates that a **constraint-indexed
physical posterior** is the transferable interface between these components,
and that its calibrated uncertainty changes decisions across held-out physical
mechanisms and upstream policies.

Closest comparisons include:

- GeoManip: https://arxiv.org/abs/2501.09783
- Generalizable Robotic Insertion with World Models:
  https://arxiv.org/abs/2609.28258
- InsertAnything: https://arxiv.org/abs/2609.24511
- BEACON: https://arxiv.org/abs/2609.22730
- BayesContact: https://arxiv.org/abs/2607.16123
- CaPTURe: https://proceedings.mlr.press/v329/marques26a.html
- GeoBridge-VLA: https://arxiv.org/abs/2610.05026
- Supply Geometry, Learn Execution: https://arxiv.org/abs/2611.32797

## 11. Undergraduate thesis versus RSS

### Undergraduate thesis

Use the existing cylinder setup to answer a deliberately narrow question:

> Can continuous multi-view 6D tracking and trial-to-trial correction improve
> fixed-geometry precision insertion over one-shot perception, and when does
> proprioceptive/contact adaptation add value?

This validates sensing, latency, execution and failure taxonomy.  It does not
claim manipulation-wide transfer.

### RSS project

Rebuild the apparatus and dataset around constraint compositions.  Use the
rigid payload mount, multiple physical mechanisms, disjoint procedural splits,
several upstream policies and calibrated evaluation.  The cylinder system is
an engineering pilot, not training evidence for the headline claim.

## 12. Go/no-go gates

Proceed to an RSS claim only if:

1. explicit belief beats point-state and raw-history baselines in held-out
   estimation and calibration;
2. posterior-aware control beats both point-state and posterior-mean control;
3. gains survive Z4 graph-composition and Z3 base-policy holdouts;
4. at least four distinct real precision mechanisms show improved tolerance
   curves without test-instance updates; and
5. the result remains when the learned semantic compiler is replaced by an
   oracle program, proving that low-level precision—not VLM prompt quality—is
   responsible.

If these gates fail, narrow the paper to a valid result such as multimodal
insertion, contact belief for one mechanism, or a benchmark.  Do not relabel a
multi-task controller as general precision manipulation.
