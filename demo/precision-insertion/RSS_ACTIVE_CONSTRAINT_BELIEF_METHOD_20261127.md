# Method specification: active-constraint belief for precision execution

Date: 2026-11-27  
Status: prospective method specification; no empirical result is claimed

This document makes the scientific core of
`RSS_ZERO_SHOT_PRECISION_LAYER_20261127.md` implementable. It defines the
belief, observation model, controller and VLA boundary without introducing
task IDs or named-task control branches.

## 1. Scope

The method refines a meaningful nominal Cartesian action or short trajectory
for rigid-body manipulation. It does not discover the long-horizon task,
replace grasp planning, or claim open-world physics. At test time it receives:

- a frozen base-policy action `u_base`;
- known CAD or calibrated reconstruction of relevant geometry;
- a valid constraint program from the frozen vocabulary;
- synchronized multi-view RGB and ordinary robot proprioception;
- no test-task demonstrations, gradient updates or residual RL.

The primary claim is zero-shot transfer across held-out geometry, layout,
constraint composition and upstream policy, not across an undefined new
constraint primitive.

### 1.1 Precision-critical manipulation domain

The paper is not scoped to insertion and does not claim all of manipulation.
Its defensible domain is rigid or approximately rigid manipulation in which a
small state error can violate an explicit geometric or contact constraint.
Task names are only physical manifestations of a shared constraint vocabulary:

| Manifestation | Shared constraint structure |
| --- | --- |
| move one dense-clutter item without disturbing neighbours | signed clearance + forbidden contact + disturbance budget |
| place an item into a narrow empty gap | terminal pose region + clearance corridor + disturbance budget |
| insert, mate or thread parts | relative pose equality + contact-mode transition + path manifold |
| slide along a rail or guide | path-manifold membership + contact maintenance + terminal pose region |
| wipe, scrape or trace a surface | required contact + force/contact bound + path manifold |
| transport through an aperture | swept-volume clearance + orientation/pose bound |

The method receives no manifestation label and contains no insertion, clutter,
sliding or wiping branch. Generalization is demonstrated only when one frozen
estimator and residual controller improve held-out geometries, layouts,
constraint-graph compositions and upstream policies. A new physical behavior
requiring an evaluator outside the frozen vocabulary is out of scope rather
than silently called zero-shot.

This scope is broader than a task family but narrower—and more falsifiable—
than “general manipulation accuracy.” It deliberately excludes deformable
objects, dynamic throwing, unknown articulation and semantic task discovery
from the low-level precision claim.

### 1.2 Research object: a precision-critical interval, not a task class

The unit presented to the method is a **precision-critical interval** inside an
otherwise arbitrary manipulation rollout.  An upstream planner, learned policy
or VLA may produce the nominal motion before and after that interval.  The
shared layer is activated only while one or more normalized constraint margins
can become small, and it returns a refined local Cartesian action together with
the posterior risk of violating those constraints.

Consequently, the method is not trained or dispatched using labels such as
`insertion`, `extraction`, `placement` or `wiping`.  Those names are evaluation
metadata only.  Two visually different rollouts belong to the same scientific
problem when their active constraint graphs and uncertainty mechanisms are the
same; two instances of the same named task are different problems when they
activate different constraint mechanisms.

The required zero-shot axes are therefore:

1. unseen entity geometry, scale, tolerance and layout;
2. unseen composition and activation order of known constraint predicates;
3. unseen upstream policy class producing the nominal action;
4. a held-out physical manifestation assembled from the same frozen predicate
   vocabulary; and
5. changed visibility and contact observability without estimator updates.

The primary outcome is not mean success pooled over named tasks.  It is the
change in normalized active-constraint violation, calibrated violation risk
and nominal-to-refined intervention cost under matched rollouts.  Task success
is reported as a secondary, physically interpretable consequence.

This also fixes what "manipulation-wide" means.  The method does not enumerate
an insertion branch, a clutter branch and a placement branch, nor does it
receive those words as inputs.  It transfers only when the same entity- and
constraint-token functions explain a precision-critical interval drawn from a
previously unseen physical manifestation.  Expanding a table of named skills
without holding out graph structure is breadth of demonstration, not evidence
for a general precision method.

The unit of generalization is therefore not an object category or a named
task. It is a held-out composition of precision mechanisms: relative-pose
alignment, swept-volume clearance, required or forbidden contact, path-
manifold membership and environment-disturbance bounds. Insertion is one
manifestation used to commission the system; dense-clutter extraction,
narrow-gap placement and guided motion are independent manifestations used to
test whether the same frozen accuracy layer transfers. Aggregate task success
is insufficient evidence unless normalized margins, contact association and
constraint violations improve under the same frozen estimator and controller.

## 2. Constraint token

For each program predicate `k`, construct one token:

```text
c_k = [
  predicate-type embedding,
  ordered entity-role embeddings,
  local geometry embeddings,
  reference-frame encoding,
  declared tolerance tau_k,
  nominal signed margin rho_k(x_hat),
  local Jacobian J_k,
  activation dependencies,
  hard/soft and terminal roles
].
```

Entity and predicate IDs are excluded. The encoder is permutation equivariant
over entity and predicate sets while preserving ordered predicate arguments and
the directed stage/activation graph. The same vocabulary evaluator computes
`rho_k` in all physical manifestations.

Examples of the signed convention are:

- clearance: separation minus required clearance;
- pose equality: tolerance minus weighted SE(3) residual;
- disturbance: allowed displacement minus measured displacement;
- path manifold: tolerance minus distance from the manifold;
- required contact: contact tolerance minus separation when active;
- forbidden contact: signed separation from the forbidden pair.

Positive means satisfied, zero is the boundary and negative is violated.

## 3. Latent state and belief

The method separates a task-independent physical posterior from the
task-program query.  Otherwise changing the requested goal could incorrectly
change the model's estimate of what is physically happening.

The world posterior is

```text
B_world,t = p(S_t, H_t, Theta | z_vision,0:t,
                                     z_prop,0:t,
                                     u_0:t-1, G),
```

where `S_t` contains object-relative SE(3) poses and twists, `Theta` contains
uncertain nuisance physics, and `H_t` is a variable-size set of sparse
proximity/contact-patch hypotheses.  A patch hypothesis contains

```text
h_l = [
  ordered entity pair,
  object-local surface coordinates and covariance,
  contact normal,
  signed gap,
  normal and tangential relative velocity,
  integrated normal/tangential impulse or wrench distribution
].
```

The task-relative precision belief is the push-forward of that same physical
posterior through the supplied predicates:

```text
B_C,t = (rho_C)_# B_world,t
      = p({rho_k, dot_rho_k, a_k, J_k}_k | B_world,t, G, C).
```

The constraint program therefore selects which physical quantities matter to
the next decision; it does not define a new physics estimator.  Continuous
state and patch variables use particles or a mixture distribution.  Contact
topology remains an inherently discrete latent event because contacts appear
and disappear, but `sticking`, `sliding`, `transfer` and `jam` are derived
summaries rather than primitive state labels:

```text
P(mode_l | B_world,t) = derive(g_l, v_l, lambda_l, Theta).
```

### 3.1 Physical generative core, not a mode taxonomy

The primary state is grounded in quantities shared by rigid and
approximately rigid manipulation.  For object pair `(i, j)` and a queried
surface location `x`, define

```text
z_ij(x) = [g, dot_g, v_t, lambda_n, lambda_t],
```

where `g` is signed separation, `dot_g` is normal relative velocity, `v_t` is
tangential relative velocity and `lambda` is the local impulse or wrench.  The
world transition is constrained by

```text
M(q) dot_v + h(q, v) = B u + J(q)^T lambda + w_ext,
g >= 0,  lambda_n >= 0,  g * lambda_n = 0,
||lambda_t|| <= mu * lambda_n,
```

together with maximum dissipation or an identified compliant constitutive
law.  Known kinematics, momentum balance and unilateral-contact structure are
fixed.  Learning is reserved for geometry completion, friction/compliance,
sensor bias and model residuals.  A learned residual must not replace
non-penetration or invent energy-producing contact behavior.

This does **not** make the system globally smooth.  Configuration is
continuous but impact can change velocity discontinuously, and making or
breaking a contact changes the dimension of feasible motion.  A single
Gaussian continuous latent would average physically distinct hypotheses such
as left- and right-side contact.  The estimator therefore retains a mixture
over geometry-induced active sets while keeping pose, gap, relative motion,
wrench and nuisance physics continuous inside each hypothesis.  The active
set may be returned implicitly by a contact solver or particles; it is not a
manually enumerated semantic mode sequence.

Human-readable events are posterior queries, not state variables.  For
example,

```text
P(contact at x) = P(g(x) <= eps_g AND lambda_n(x) > eps_f | history),
friction margin = mu * lambda_n - ||lambda_t||,
contact power = lambda^T v_relative.
```

`sticking` and `sliding` summarize tangential velocity and friction-margin
posteriors.  `transfer` summarizes object twist caused by an interaction.
`jam` is not a local contact mode: it is a task-relative diagnosis combining
low progress, reaction wrench and the absence of a feasible desired motion.
Thresholds may be used for reporting, but the controller consumes the
continuous distributions and predicted constraint risk.

### 3.2 Sparse patches and the observability contract

A dense force value at every mesh point is not identifiable from ordinary
RGB, joint state and a wrist wrench: many pressure distributions can produce
the same net wrench.  The primary representation therefore keeps a
variable-size set of geometry-induced patch hypotheses.  Each patch stores
object-local centroid and covariance, normal, gap, relative motion and the
posterior over the *observable integrated wrench*.  Surface-point fields are
allowed as a numerical parameterization or tactile/oracle upper bound, not as
claimed measured ground truth.

The modality contract is:

- multi-view vision constrains geometry, pose, free-space gap and motion;
- commands and proprioception constrain expected versus realized response;
- joint torque or wrist F/T constrains net reaction wrench but not a unique
  pressure map;
- tactile sensing, when present, can localize local patches and pressure; and
- action history is required because the same instantaneous observation can
  imply different interaction states under different commanded excitation.

Unknown friction, compliance, mass/inertia, grasp compliance and geometry
error remain in `Theta`.  If the available actions do not excite a parameter,
the posterior must retain that ambiguity rather than manufacture a point
estimate.

This is not a dense pressure-field claim.  Without tactile sensing, multiple
contact-force distributions can explain the same camera, joint and wrist
signals.  The posterior must preserve that ambiguity; it must not report a
pointwise force map as measured ground truth.  Dense surface fields are an
ablation or upper bound.  Sparse patch moments are the primary representation
for rigid-body precision control.

The executable deployment boundary is specified by
`config/precision_mechanics_world_belief.schema.json` and enforced by
`precision_layer.mechanics_belief`.  It distinguishes measured evidence,
geometry-derived candidates and inferred hypotheses, permits unknown motion
or integrated wrench to remain `null`, and rejects simulator contact,
pointwise pressure and exact contact-force fields from deployment-visible
beliefs.  The accompanying
`RSS_MECHANICS_BELIEF_OBSERVABILITY_CONTRACT_20261127.md` explains the intended
semantics.  Passing this contract only prevents privileged-information
leakage; it is not evidence that the estimator is accurate or useful.

Symmetry is represented by equivalence classes in the geometry contract
rather than duplicated as conflicting pose modes.

For continuous axial symmetry, pose equality compares the task-relevant axis
and translation while quotienting axial yaw. If the two object ends are also
physically interchangeable, axis sign is quotiented explicitly; otherwise the
axis remains directional. This declaration belongs to geometry/predicate
parameters and never follows from a task name.

The exported belief token for constraint `k` is

```text
b_k = [
  E[rho_k], Var[rho_k], quantiles(rho_k),
  P(rho_k < 0), P(a_k = 1),
  relevant patch/entity probabilities and derived P(mode_l),
  local sensitivity E[J_k]
].
```

For evaluation and control, an execution violation is the joint event
`a_k = 1 AND rho_k < 0`. A negative margin for an inactive future predicate
is retained for margin calibration but is not counted as a task violation.

An unconstrained recurrent feature is allowed inside the observation encoder,
but it is not itself the claimed belief and cannot replace these calibrated
outputs.

## 4. Observation interfaces

### 4.1 Multi-view vision

The current multi-view 6D stack supplies timestamped object/environment pose
hypotheses and measurement quality in a common calibrated frame. The RSS
method consumes a distribution or multiple hypotheses, not only one pose.
Object symmetry is reduced before constraint evaluation.

Vision is expected to dominate free-space relative pose and environment
displacement. Occlusion, motion blur and tracker disagreement increase the
posterior uncertainty; they do not select a task-specific fallback.

### 4.2 Proprioception and contact evidence

Use a fixed-rate history of signals genuinely available on the Franka:

```text
q, dq, commanded Cartesian/joint action,
tracking error, measured/estimated joint torque when available.
```

The history encoder is conditioned on candidate geometry, the commanded local
motion and candidate sparse interaction patches. It estimates a likelihood
ratio

```text
r_phi(H_t, y, U, G) ~= p(H_t | y, U, G) / p(H_t | U, G).
```

This asks whether the physical response supports a candidate constraint/contact
state. It does not directly predict a task action. The ratio updates the same
belief initialized by vision.

### 4.3 VLA/task reasoning

The VLA consumes language and scene/entity descriptions and emits a constraint
program in the frozen JSON schema. A deterministic validator rejects malformed
references or unsupported primitives. The VLA never emits millimetre offsets
for the primary method and cannot choose a hidden task-specific controller.

Evaluate separately:

1. program/entity grounding accuracy;
2. predicate type, scope and stage-graph accuracy;
3. execution given an oracle program;
4. end-to-end execution given the compiled program.

This separation prevents semantic parsing errors from being reported as
low-level precision failures.

## 5. Bayesian update

At every synchronized control step:

1. generate or retain only geometry-proximal sparse interaction hypotheses;
2. propagate scene, patch and nuisance-physics hypotheses with the commanded
   action through an implicit contact model plus a learned constitutive
   residual;
3. apply the multi-view pose/environment likelihood;
4. apply the proprioceptive likelihood ratio to the candidate interaction
   hypotheses;
5. normalize, resample or merge physically and symmetry-equivalent
   hypotheses;
6. push the world posterior through every program margin and local Jacobian;
7. calibrate exported violation probabilities using a frozen validation-only
   mapping.

The transition must be action-conditioned.  A belief that only smooths the
current contact category cannot predict whether two candidate corrections
will create different future constraints and is not sufficient for control.
Known SE(3) kinematics, unilateral contact, non-penetration and force
aggregation are not learned.  Unknown friction, compliance, hysteresis,
geometry completion and small model residuals may be learned.  A smoothed
differentiable contact model is not assumed to be exact; contact-topology
mixtures are retained across discontinuities.

The estimator processes variable-size entity and predicate graphs. Task name,
human description and benchmark archetype are unavailable model inputs.

## 6. Learning objective

Training data come from procedurally generated geometry/constraint programs and
contain privileged state only for supervision. The deployment actor never
receives privileged labels.

Use a composite objective:

```text
L = lambda_pose     * NLL(relative transform and twist)
  + lambda_patch    * patch association/localization NLL
  + lambda_physics  * NLL(gap, relative motion and observable wrench moments)
  + lambda_margin   * NLL(signed constraint margins)
  + lambda_topology * CE(active contact topology)
  + lambda_ratio    * binary ratio-estimation loss
  + lambda_cal      * calibration loss
  + lambda_cons     * graph/geometry/mechanics consistency loss.
```

Mode labels may be scored as derived diagnostics, but they are not required as
the primary supervision target.  Unobservable pointwise force is masked rather
than filled with simulator truth and presented as a deployable estimate.

Hard negatives must share the same nominal action, categorical interaction
summary and similar current image or joint response while differing in the
decision-relevant patch geometry, constraint gradient or margin sign.
Otherwise a large encoder can solve the dataset from task or layout shortcuts.

Calibration is selected on validation families only. Test geometry,
constraint graphs and policy rollouts are never used for temperature scaling,
threshold selection or early stopping.

## 7. First controller: analytical and posterior-aware

Do not initially train a large residual policy. Linearize each active margin
under a Cartesian correction `delta_u`:

```text
rho_k(x_next) ~= rho_k(x) + J_k B (u_base + delta_u).
```

Solve a short-horizon constrained optimization:

```text
min_delta_u
    E_b[L_goal(x_next)]
  + lambda_r ||delta_u||^2
  + lambda_i intervention_cost

subject to, for every hard constraint k,
    P_b(rho_k(x_next) >= 0) >= 1 - alpha_k,
    delta_u in actuator/action limits.
```

For an approximately Gaussian margin, the chance constraint becomes

```text
mu_rho,k - z_(1-alpha_k) sigma_rho,k >= 0.
```

The controller remains close to the base policy when margins are comfortably
positive and intervenes when the posterior predicts violation. Information-
gathering actions are a later ablation and must use expected *decision* value,
not entropy reduction alone.

## 8. Required estimator experiment before control

Compare under exactly the same generated histories:

1. vision point state;
2. geometry-conditioned point state;
3. raw-history recurrent state;
4. categorical interaction-mode belief;
5. object pose plus contact centroid/normal;
6. proposed sparse hybrid interaction belief;
7. dense surface-field or privileged-physics upper bound;
8. task-specific belief upper bound; and
9. privileged state oracle.

Report:

- normalized signed-margin `(rho/tau)` MAE and NLL;
- sparse contact-patch localization and association NLL;
- action-conditioned multi-step predictive NLL;
- active predicate/contact identity accuracy;
- Brier score and expected calibration error;
- credible-set coverage;
- false-safe rate `P(predicted safe | physically violated)`;
- inference latency;
- gaps for Z1 geometry, Z2 layout and Z4 composition.

### 8.1 Mandatory action-aliasing gate

Before aggregate controller training, construct paired histories whose
categorical interaction labels, current object pose and nominal action match,
but whose contact patch, normal or active constraint requires an opposite
correction.  Examples include left-versus-right boundary contact, different
neighbour identities under the same minimum clearance, and multimodal contact
topologies with the same posterior mean.

For each pair report:

- whether the representation distinguishes the two states;
- optimal residual-action top-1 and regret relative to a privileged oracle;
- predicted violation probability for every shared candidate action; and
- calibration and latency under a matched particle/action budget.

The categorical belief is expected to fail this gate by construction.  The
proposed belief must beat both it and a matched raw-history model.  A trivial
analytical patch oracle is an upper bound, not method evidence.  Failure here
halts R3: a longer horizon or larger residual network cannot recover physical
variables that the belief has discarded.

Do not proceed to a learned residual controller if the proposed belief is not
better calibrated or more decision-useful than the matched raw-history and
point-state baselines.

The estimator evidence contract is executable rather than rhetorical:

- `config/precision_estimator_observation_sequence.schema.json` contains only
  deployment-visible multi-view frames/pose hypotheses, nominal actions and
  proprioception; it cannot contain privileged margins, active flags or
  outcome labels;
- `config/precision_estimator_corpus_manifest.schema.json` keeps those
  observations physically separate from evaluation-only labels, and
  `scripts/precision_layer/audit_estimator_corpus.py` checks that separation;
- `config/active_constraint_belief_sample.schema.json` pairs each exported
  predicate belief with evaluation-only active, violation and normalized
  signed-margin labels;
- `precision_layer.belief_metrics` computes active/violation Brier and ECE,
  Gaussian margin NLL, 50/90/95% coverage, active-set recall, and contact
  identity top-1/NLL;
- `scripts/precision_layer/score_active_constraint_beliefs.py` scores JSONL
  exports without receiving a task or archetype label.

The schema is not model evidence by itself. A model only supports the belief
claim after these metrics are reported on held-out geometry, layout and graph
composition against the matched implicit and point-state baselines.

## 9. Required controller experiment

Use identical nominal trajectories, observations, action limits and time
budgets for:

1. base policy only;
2. visual point-pose servo;
3. point-state constrained MPC;
4. recurrent residual policy with matched capacity;
5. posterior-mean constrained MPC;
6. proposed posterior-aware constrained MPC;
7. task-specific residual adaptation as a non-zero-shot upper bound.

The headline result is a tolerance curve and violation magnitude, not success
at one threshold. Repeat it for seen and held-out policy classes.

## 10. Undergraduate-to-RSS data bridge

The cylinder study uses a fixed visual-to-contact handoff rather than this full
filter. Its synchronized records provide:

- real visual residual and tracker disagreement before contact;
- real joint/action histories around contact and jam;
- phase-resolved failure labels;
- latency and update-rate requirements;
- examples where visual and proprioceptive evidence disagree.

These records may validate observation corruption and select history length.
They may not enter RSS test-task training or substitute for held-out geometry
evidence.

## 11. Falsification boundaries

- If point-state MPC matches posterior-aware MPC, drop the belief-control claim.
- If raw history matches calibrated contact/margin inference, explicit belief
  has no demonstrated value.
- If a task identifier or task-specific estimator is required, drop the
  shared-representation claim.
- If the method needs real adaptation on every manifestation, drop zero-shot.
- If the VLA compiler is the only novel component, report semantic planning
  rather than precision execution.
- If CAD/program authoring dominates deployment, state the result as a
  known-geometry research system rather than open-world manipulation.

## 12. Implementation order

1. physics-backed generic constraint evaluator and trajectory generator;
2. sparse patch/topology state and privileged-physics oracle;
3. point-state, categorical, raw-history and dense-field upper-bound
   baselines;
4. visual/proprioceptive likelihood modules and calibrated world-belief
   export;
5. held-out estimator and mandatory action-aliasing evaluation;
6. analytical posterior-aware controller with action-conditioned transitions;
7. held-out base-policy adapter;
8. modular real benchmark;
9. VLA compiler and end-to-end semantic evaluation.

The current `precision_layer.evaluator` implements the backend-independent
signed-margin vocabulary. It consumes metric evidence supplied by a simulator,
CAD engine or real metrology backend; it is not itself a physics engine. This
keeps the predicate semantics frozen while the physics backend is replaced.

`precision_layer.mujoco_adapter` provides the first declarative backend: named
MuJoCo frames and geom pairs are mapped into the same relative-transform,
signed-separation, displacement and manifold-distance evidence without task
dispatch. The existing cylinder reproduction can therefore be used as a pilot
data source, while RSS geometry diversity still requires a final validated
procedural mesh-family generator.

`precision_layer.procedural_mujoco` is the R1-alpha world generator. It creates
development and disjoint held-out primitive geometry families, development and
held-out layout generators, corrupted nominal trajectories and privileged
margin traces for the same constraint vocabulary. The companion corpus writer
stores programs, scenes, MuJoCo worlds, trajectories and labels separately.
This establishes an executable supervision contract, not the final RSS data:
mesh-family diversity, realistic visual/proprioceptive observations and
multiple independently implemented base policies are still required.

`precision_layer.belief_baselines` supplies two estimator sanity checks over
that corpus. `primitive_prior` is fitted only on training-partition labels and
tests whether an estimator beats predicate/evaluator base rates without any
observations. `privileged_oracle` copies evaluation-only simulator state and
is explicitly an unattainable ceiling, not a deployable baseline. Both export
the same belief-sample schema and are scored by the common calibration tool.
The current procedural corpus does not yet include valid estimator observation
sequences and therefore cannot support an R2 model claim. Privileged MuJoCo
margins must not be reused as model inputs. The observation schema is designed
to accept both simulated streams and the real MV-GoTrack/Franka logger without
changing estimator semantics.

`precision_layer.observation_generator` provides a deliberately limited
R2-alpha smoke source. It perturbs simulator trajectory state into independent
multi-source 6D pose hypotheses and never opens the privileged label files.
Its manifest is permanently marked `passes_R2: false`: it has no rendered raw
images, robot dynamics, joint history or contact identity evidence. It is
useful for testing split-safe estimator plumbing, not for reporting a belief
or perception result.

`precision_layer.point_state_baseline` is the first deployable-side estimator
baseline. It fuses the current pose hypotheses to one point estimate, evaluates
the frozen predicates against known geometry and advances the declarative stage
graph without a task state machine. It has no learned history state. Its
translation-only R1-alpha implementation is a plumbing baseline; the final
comparison must consume full symmetry-aware SE(3) estimates and the same
observation histories as the proposed belief.

The same module also provides `pose_gaussian`, a classical diagonal Gaussian
state-space baseline. It propagates the payload point state with the nominal
action and performs a covariance-weighted update from current multi-view pose
hypotheses. This separates the value of ordinary temporal pose filtering from
the proposed variable-size belief over margins, activation and contact
identity. Process noise is frozen on development/validation data and cannot be
tuned on held-out test manifestations.

The `constraint_ensemble` baseline samples the complete current pose mixture,
propagates it through known geometry, and maintains an independent declarative
stage state for every particle. It is the minimum strong baseline for any
claim that a distribution over constraints is useful. Its R2-alpha smoke run
reduced false-safe errors slightly but was substantially overconfident and
worse than the Gaussian pose filter on Brier score and margin error. This
falsifies a weaker paper idea in which pose samples are simply relabelled as
an active-constraint belief. A defensible proposed method must model temporal,
contact, activation and model-form uncertainty that this ensemble omits.

`precision_layer.geometry_history_baseline` is the matched shared recurrent
baseline. A single GRU consumes analytical point-belief history plus available
action, vision and proprioception summaries; its output head is conditioned on
the frozen predicate vocabulary and never sees task, case, stage or predicate
identifiers. On the expanded R2-alpha split it trained successfully but did
not beat the classical Gaussian pose filter, especially on false-safe and
active-state calibration. This negative control rules out recurrence plus
semantic tokens as the contribution. The proposed estimator must explicitly
represent graph activation/contact hypotheses and learn from informative
contact-bearing histories.

`precision_layer.contact_observability` prevents the simulator from being
mistaken for such evidence. It audits native payload contacts and force
magnitudes without a pass threshold. The expanded alpha corpus contains no
payload contact in train or validation and only `movable_neighbour` contact in
four test cases. Consequently no contact-aware estimator result from this
corpus is admissible. The beta generator must deliberately cover multiple
contact counterpart roles in development while holding out geometry, layout
and graph composition—not contact itself—at test time.

R2-beta now implements that missing support condition. Its free-body payload
produces native `goal`, `boundary` and `movable_neighbour` contact in train,
validation and test, and its synthetic observation stream exposes a six-axis
payload wrench without revealing contact identity. This is still a primitive
simulator diagnostic, not R2 evidence. A matched shared GRU with wrench loses
to the Gaussian pose baseline, so naive multimodal concatenation is explicitly
ruled out as the method. The proposed estimator must perform geometry-
conditioned contact association and graph activation inference, with calibrated
uncertainty, to justify an active-constraint belief claim.

The first task-ID-free contact-association floor is also implemented. It maps
the Gaussian payload belief through exact candidate-geometry distances and
uses native wrench only as evidence of contact existence; native contact
identity remains evaluation-only. On beta validation/test it reaches 95.2%
contact-only top-1 accuracy but only 69.6% recall on movable-neighbour contact.
This is both a strong required baseline and a localized gap: the proposed
history model must distinguish movable and static counterparts from response
dynamics while improving calibrated likelihood, rather than merely detecting
nonzero force.

The matched geometry-conditioned contact-history GRU and wrench ablation are
now implemented as well. Across five seeds, wrench raises contact-only top-1
accuracy from 64.8% to 71.7%, but macro recall remains approximately 71.6% and
the result is seed-sensitive. Both variants are substantially below the
non-learned geometry association floor at 95.2% contact-only accuracy and
88.98% macro recall. This rules out generic sensor concatenation or recurrence
as the paper contribution. The proposed model must expose contact counterpart,
constraint activation and model-form uncertainty as structured latent
variables and improve likelihood/calibration on held-out compositions.

The first explicit diagnostic now implements those variables as a global
contact HMM plus a probabilistic predicate-activation DAG. On beta held-out
sequences it raises macro contact recall from 88.98% to 94.31%, movable-
neighbour recall from 69.57% to 95.65%, and reduces contact NLL from 0.1642 to
0.1583 relative to independent geometry emissions. Contact-only top-1 falls
from 95.15% to 93.83% and activation Brier slightly worsens, so this is not yet
the proposed method or R2 evidence. It establishes a useful structured floor:
the learned model must condition transitions and emissions on geometry,
motion and contact response while calibrating their joint uncertainty.

Two action-alias information contracts now prevent overclaiming this
structure.  The clean same-pose contact contract shows that categorical state
has a 25% deterministic action ceiling, but known geometry, instantaneous
privileged wrench and privileged patch each solve all four directions.  The
partial-observation contract then uses one shared cross probe and returns to
the same pose, zero wrench and no-contact state.  Current state and action
history remain at 25%, while wrench history and even binary contact-event
timing reach 100%.  Thus history is necessary in the second construction, but
a rich sparse belief is still not.  Both reports are explicitly marked
`not_R2`: the learned experiment must add noise, occlusion, multi-contact
ambiguity and held-out mechanism generators, then beat event/wrench-history
and matched recurrent baselines in decision regret or calibration.

A stricter test-only ablation ties the three contact-candidate transition rows
and still reaches 96.75% all-waypoint accuracy, 94.23% macro recall and 93.75%
movable-neighbour recall. Thus the gain is not due to memorizing role-specific
dwell statistics. A candidate-shared learned residual factor obtains better
NLL but only 85.80% macro recall and 88.61% contact-only accuracy over five
seeds. This is an explicit negative control: added capacity can calibrate the
dominant distribution while damaging precision decisions. The proposed model
must preserve the small Bayes filter's candidate equivariance and explicit
state semantics, and only learn geometry-conditioned likelihood terms that
survive held-out composition tests.

`precision_layer.physical_observation` is the real-data bridge. It converts a
native MV-GoTrack CAD-frame pose journal and, when available, measured Franka
controller traces into the same deployment-visible observation sequence. It
is intentionally independent of insertion, cylinders and named skills:

- an explicit constraint-program entity binds the tracked rigid body;
- every native-valid tracker packet contributes one SE(3) hypothesis with its
  camera/frame provenance;
- the main-PC `received_unix_ns` clock is paired by nearest receipt time with
  measured arm position, velocity and the recorded six-axis wrench, while the
  pairing skew is reported and never used as a hidden acceptance threshold;
- absent actions, proprioception, tracking error and pose covariance remain
  `null` rather than being fabricated;
- recorded `joint_delta` remains a seven-dimensional joint-space action.  It
  is never truncated to three values and relabelled as Cartesian payload
  translation.  Until FK or a Cartesian controller trace is available, a
  current tracker pose supports an explicit measurement-only state update;
  a timestep with neither Cartesian displacement nor a current visual pose is
  reported as unidentifiable;
- the native CAD-frame pose is preserved. Symmetry equivalence belongs to the
  known geometry/constraint evaluator, so the exporter does not create
  duplicate cylinder modes or erase orientation for non-symmetric objects.

The bridge manifest is an audit artifact, not evidence of tracking accuracy,
continuity or task success. A real R2 result additionally requires calibrated
pose uncertainty, synchronized observations, phase-complete controller state,
evaluation-only metrology labels and matched held-out manifestations.

`precision_layer.physical_admission` and
`scripts/precision_layer/audit_physical_observation.py` now report, without
adding a runtime gate, pose/covariance coverage, action semantics,
measurement-only updates, unidentifiable propagation intervals,
proprioception/wrench coverage and compatibility with the existing baselines.
This audit deliberately cannot turn a tracker point estimate into calibrated
uncertainty or physical ground truth.

The R3-beta and R3-gamma controller diagnostics now test whether the current
analytical pose belief has decision value. R3-beta fuses independent synthetic
views with the generator-consistent covariance and applies one-step chance
constraints. R3-gamma rolls the same first-step residual candidates through a
three-step MuJoCo branch that preserves movable-neighbour contact dynamics.
Both fail the joint-held-out strict-success criterion. The three-step
posterior branch improves terminal completion and final goal error relative
to its one-step ablation, but every held-out episode still contains a hard
failure and the point horizon has lower normalized violation magnitude. These
negative controls rule out pose particles plus a longer horizon as the method.
The proposed belief must jointly transition SE(3), contact identity,
constraint activation and model-form uncertainty before training a residual
policy.

The R2-gamma diagnostic adds the first explicit cross-factor transition rather
than concatenating independent states. A shared two-state disturbance model
uses posterior contact with the entity bound by a `disturbance_budget`
predicate to update persistent violation risk. Validation-only shared logit
calibration improves synthetic aggregate Brier, ECE and false-safe rate over
the independent baseline, but the remaining threshold recall trade-off and
binary state are insufficient for the proposed method. The required successor is a continuous
relative-SE(3) distribution for every affected entity, with contact identity
as one transition/likelihood factor and validation-only calibration. See
`R2_GAMMA_JOINT_BELIEF_DIAGNOSTIC_20261127.md`.

R2-delta then replaces the binary disturbance flag with a continuous 6D
relative entity belief and explicitly renders program-declared environment
entities as noisy, intermittently occluded multi-view pose hypotheses. This
improves synthetic constraint-margin and violation prediction, but matched
ablation shows the full model is effectively tied with vision-only and
contact-only is much worse. The gain is therefore a strong tracking baseline,
not evidence for contact adaptation. A publishable multimodal method must add
value specifically during occluded interaction intervals and must be verified
against evaluation-only real metrology. See
`R2_DELTA_CONTINUOUS_ENTITY_BELIEF_DIAGNOSTIC_20261127.md`.

R2-epsilon makes the missing interaction support explicit. Contiguous entity
blackouts are sampled independently of physical labels, while a progressive
contact profile excites repeated relative motion and a contact-normal
transition projects action into an instantaneous interaction frame. The raw
model recovers more occluded-contact violations than vision-only, but a shared
scalar validation calibrator suppresses the rare-context signal; after
calibration both models remain false-safe on every violating held-out
occluded-contact sample. This rejects both “more random dropout” and “one
global contact gain” as sufficient solutions. The next belief must condition
its uncertainty/calibration on observation availability and contact context,
without using task IDs, and beat a matched raw-history estimator. See
`R2_EPSILON_OCCLUDED_INTERACTION_DIAGNOSTIC_20261127.md`.

R2-zeta tests that prescription rather than assuming it. A validation-only
calibrator adds one bias gated by `(not visible) * P(bound contact)`, and the
shared predicate GRU receives the same constrained-entity displacement,
uncertainty and visibility stream as the explicit filter. The conditional
calibrator still misses 91.9% of rare occluded-contact violations. Across five
seeds, the raw-history GRU has much better rare-subset Brier and recall, though
it is seed-sensitive, poorly calibrated globally and raises 50.5% false
alarms. Thus neither post-hoc calibration nor the present explicit
factorization is the method. The next estimator must learn an
action-conditioned temporal likelihood while exporting explicit entity,
contact and margin posteriors, and it must beat this strengthened recurrent
baseline. See `R2_ZETA_OBSERVABILITY_RAW_HISTORY_DIAGNOSTIC_20261127.md`.

R2-eta/theta/iota test the first explicit action-conditioned replacements.
A shared learned factor uses analytical geometry-emission history, nominal
action and robot wrench to update contact identity; its posterior drives the
same continuous entity and margin state. Deterministic Gaussian radial
integration removes the previous conflation of covariance with physical
motion, but does not reduce the rare-state decision error. A shared linear
transition over action, tracking error and force transfers even worse from 74
visible contact-motion transitions. The strongest of these explicit variants
still has rare-subset Brier `0.2521 ± 0.0002` and `73.68%` false alarms, versus
`0.1752 ± 0.0324` and `50.53 ± 26.99%` for the causal raw-history GRU. The next
model must therefore maintain a distribution over geometry-conditioned
interaction modes—such as contact without transfer, sticking and sliding—and
learn the robot-response likelihood under each mode rather than regress one
global motion. See `R2_ETA_ACTION_RESPONSE_FACTOR_DIAGNOSTIC_20261127.md`.

R2-kappa tests that interaction-mode hypothesis directly.  Exact
train-trajectory positions supervise a two-component latent mixture, while
the deployment filter receives only local-frame action, tracking error, force,
contact probability and consecutive visible motion.  The fit discovers
distinct low- and high-transfer gains (`0.025` versus `0.777`), but mode
uncertainty does not improve the rare occluded-contact decision: five-seed
Brier is `0.2487 ± 0.0001` with `84.21%` false alarms, still substantially
worse than the raw-history GRU.  This rejects a separately fitted Gaussian
mode mixture as the missing ingredient.  The next explicit estimator must
learn its temporal geometry-conditioned mode posterior jointly from causal
history while exposing calibrated mode/entity/margin outputs.  See
`R2_KAPPA_INTERACTION_MODE_DIAGNOSTIC_20261127.md`.

R2-lambda then learns the causal temporal interaction-mode posterior while
retaining explicit mode/entity/margin outputs.  It improves kappa's margin
MAE and NLL but still loses to the raw-history GRU on rare violation Brier and
false alarms.  R2-nu tests a predicate-order-equivariant recurrent graph and a
proper joint belief `p(active, margin) = p(active) p(margin | active)`.  The
graph misses `93.51 ± 8.24%` of rare occluded-contact violations, and turning
off graph edges still misses `77.84 ± 22.32%`.  This rejects both temporal
distillation and graph structure as sufficient fixes on the current primitive
corpus.  The next step is an evidence upgrade—variable graph/entity/contact
mode diversity and real synchronized histories—not another architecture tuned
to this synthetic rollout.  See
`R2_LAMBDA_TEMPORAL_MODE_DIAGNOSTIC_20261127.md` and
`R2_NU_PREDICATE_GRAPH_DIAGNOSTIC_20261127.md`.

Structural-v3 implements the evidence upgrade at the program-contract level.
It varies the number of boundary and movable entities, composes all six frozen
predicate/evaluator primitives, declares a five-mode interaction hypothesis
space and holds out complete non-isomorphic stage/activation graphs.  The
default 48/12/24 split contains 28 train and 12 test graph-isomorphism classes
and passes the joint Z1--Z4 audit without emitting a task or archetype label.
This passes R0 only.  Because it contains neither meshes, physics,
deployment-visible histories nor privileged interaction labels, it cannot be
used to report a new estimator result.  The next justified implementation is
to bind this exact graph contract to a new physics/observation generator and
real synchronized sequences.  See
`R0_STRUCTURAL_V3_COMPOSITION_CORPUS_20261127.md`.

The corresponding MuJoCo compiler now instantiates every scoped entity rather
than mapping the graph back to one fixed boundary and one movable neighbour.
Across the default 84 worlds it evaluates all predicates over SE(3)
trajectories and records native contact with `goal`, `boundary_0..2` and
`movable_0..2`.  Every predicate type has both active satisfied and violated
samples in train, validation and test, and physical primitive kinds are
disjoint between development and test.  This resolves the variable-graph
physics-binding blocker but still does not pass R1: the worlds use diagnostic
primitives, trajectory-style policy labels and uncalibrated simulation, and
they do not yet supervise interaction modes.  See
`R1_VARIABLE_ENTITY_PHYSICS_BINDING_20261127.md`.

The matching observation bridge preserves the full non-identity payload
orientation and emits multi-view pose mixtures for every program entity,
six-dimensional nominal actions, generalized state/tracking error and native
wrench. Across 84 worlds it generates 5,124 samples and 121,631 view-level
hypotheses; observation/label separation passes the corpus audit, including a
test in which label contents are deliberately invalid. This is still an R2
interface diagnostic because poses are perturbed simulator state rather than
raw-image estimates and robot sensor/dynamics noise is uncalibrated. Contact
counterpart and interaction mode remain latent estimator targets, not sensor
inputs. See `R2_VARIABLE_ENTITY_SE3_OBSERVATION_CONTRACT_20261127.md`.
