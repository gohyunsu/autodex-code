# R2-beta contact-bearing belief diagnostic

Date: 2026-11-27  
Status: simulator diagnostic; not R2 evidence and not a paper result

## 1. Purpose

R2-alpha showed that a classical action-propagated Gaussian pose filter is a
stronger baseline than a current-pose point estimator, a pose-particle
constraint ensemble, and a shared history GRU. It also exposed a dataset
failure: train and validation contained no native payload contact. R2-beta
tests the next necessary condition, not a new manipulation task: can the same
task-ID-free constraint representation be exercised with observable goal,
boundary, and movable-neighbour contacts in every split?

These roles are geometric interaction motifs shared by insertion, extraction,
tight placement, clutter-preserving transport, surface following, and other
precision manipulation. They are not task names and are never estimator
features.

## 2. Generator change

`--contact-profile beta` preserves the existing held-out geometry families,
layout generators, graph compositions, and nominal-policy split, while
cycling one deliberately observable contact role per case:

- `goal`: terminal support contact;
- `boundary`: fixed forbidden-environment contact;
- `movable_neighbour`: contact capable of causing environmental disturbance.

The beta payload is a free MuJoCo body commanded at each trajectory waypoint.
This is necessary because a pure MuJoCo mocap body does not instantiate native
contacts against another static body, although its geometric distance remains
defined. Alpha remains unchanged. A 0.5 mm penetration is used only to create
an observable simulator interaction; it is not an execution gate or success
threshold.

The contact audit observes the commanded state and every physics substep. This
avoids falsely reporting a shallow contact as absent when elastic separation
occurs before the final substep. It reports all native forces without applying
an acceptance threshold.

## 3. Reproduction

```bash
python scripts/precision_layer/generate_physics_corpus.py \
  /tmp/precision_physics_beta \
  --seed 4 --train-count 30 --validation-count 10 --test-count 12 \
  --physics-steps-per-waypoint 5 --contact-profile beta

python scripts/precision_layer/audit_contact_observability.py \
  /tmp/precision_physics_beta \
  --physics-steps-per-waypoint 5 \
  --output /tmp/precision_physics_beta/contact_observability.json

python scripts/precision_layer/generate_observation_corpus.py \
  /tmp/precision_physics_beta /tmp/precision_observations_beta \
  --seed 4 --view-count 4

python scripts/precision_layer/export_pose_gaussian_beliefs.py \
  /tmp/precision_observations_beta /tmp/beta_gaussian.jsonl \
  --process-noise-mm 0.5

python scripts/precision_layer/score_active_constraint_beliefs.py \
  /tmp/beta_gaussian.jsonl --output /tmp/beta_gaussian_metrics.json

python scripts/precision_layer/train_geometry_history_baseline.py \
  /tmp/precision_observations_beta /tmp/beta_history \
  --seed 4 --epochs 120 --hidden-size 32

python scripts/precision_layer/export_geometry_contact_beliefs.py \
  /tmp/precision_observations_beta /tmp/beta_geometry_contact.jsonl \
  --process-noise-mm 0.5

python scripts/precision_layer/score_active_constraint_beliefs.py \
  /tmp/beta_geometry_contact.jsonl \
  --output /tmp/beta_geometry_contact_metrics.json

python scripts/precision_layer/train_geometry_contact_history_baseline.py \
  /tmp/precision_observations_beta /tmp/beta_contact_history_with_wrench \
  --seed 4 --epochs 120 --hidden-size 32

python scripts/precision_layer/train_geometry_contact_history_baseline.py \
  /tmp/precision_observations_beta /tmp/beta_contact_history_without_wrench \
  --exclude-wrench --seed 4 --epochs 120 --hidden-size 32

python scripts/precision_layer/export_structured_graph_beliefs.py \
  /tmp/precision_observations_beta /tmp/beta_structured_graph

python scripts/precision_layer/export_structured_graph_beliefs.py \
  /tmp/precision_observations_beta /tmp/beta_structured_graph_shared_test \
  --partition test --transition-tying shared_contact

python scripts/precision_layer/train_learned_contact_factor.py \
  /tmp/precision_observations_beta /tmp/beta_learned_factor_test \
  --partition test --class-weight-power 0.5 --seed 4
```

## 4. Contact support

| Split | Cases | Declared role observed | Positive-force cases | Positive-force waypoints / waypoints | Observed counterpart support |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 30 | 30 | 30 | 169 / 1,230 | goal, boundary, movable neighbour |
| Validation | 10 | 10 | 10 | 67 / 410 | goal, boundary, movable neighbour |
| Test | 12 | 12 | 12 | 148 / 492 | goal, boundary, movable neighbour |

The observation corpus contains 2,132 synchronized synthetic pose/wrench
waypoints. Exactly 384 have a nonzero native contact wrench. The wrench is a
six-axis world-frame force/torque on the payload; contact identity remains
hidden. This makes contact identity and active-constraint inference a genuine
estimation problem rather than a privileged input.

## 5. Diagnostic baselines

Validation and test contain 902 waypoints and 3,567 predicate predictions.

| Metric | Gaussian pose belief | Shared history GRU with wrench |
| --- | ---: | ---: |
| normalized-margin MAE | **1.0328** | 1.5675 |
| normalized-margin Gaussian NLL | **12.4181** | 1133.1783 |
| violation Brier | **0.0617** | 0.0999 |
| violation ECE | 0.0984 | **0.0850** |
| false-safe rate at 0.5 | **0.0555** | 0.3417 |
| false-alarm rate at 0.5 | 0.0339 | **0.0128** |
| 95% interval coverage | **0.9804** | 0.8851 |
| active-constraint Brier | **0.00196** | 0.02028 |

The beta and alpha trajectories differ, so their absolute metrics are not a
controlled ablation. Within beta, however, concatenating wrench history into a
shared recurrent encoder still does not beat the geometry-conditioned
Gaussian pose filter. Contact availability alone is therefore not the
contribution. The proposed method must explicitly infer which constraints are
active, associate contact evidence with candidate geometric counterparts, and
calibrate model-form uncertainty while retaining the analytical baseline's
metric accuracy.

### 5.1 Geometry-conditioned contact association floor

Native contact identity is stored only in privileged waypoint labels as
`none`, `goal`, `boundary`, or `movable_neighbour`. It never enters the
observation sequence. A non-learned baseline combines:

- the action-propagated Gaussian payload pose;
- exact known-geometry distance to each candidate counterpart;
- the measured six-axis wrench as evidence that contact exists.

When force is present, positive geometric separation in pose-standard-
deviation units defines a normalized contact likelihood. When force is absent,
the Gaussian probability of each surface still retains mass near contact, so
absence of wrench is not treated as proof of separation. No task ID or contact
label is used at prediction time.

| Contact metric | Result |
| --- | ---: |
| all-waypoint top-1 accuracy | 0.9246 |
| macro recall across four identities | 0.8898 |
| contact-only top-1 accuracy | 0.9515 |
| contact-only NLL | 0.2358 |
| goal recall | 0.9481 |
| boundary recall | 1.0000 |
| movable-neighbour recall | 0.6957 |
| no-contact recall | 0.9156 |

The overall accuracy is inflated by no-contact waypoints, so contact-only and
macro metrics are mandatory. The remaining errors concentrate on movable
neighbours versus static boundaries and on geometrically near but force-free
states. This defines the precise target for history-conditioned contact
dynamics and active-graph inference. A learned estimator that does not beat
this baseline cannot support the proposed belief claim.

### 5.2 Matched contact-history and wrench ablation

A second baseline uses the same Gaussian pose estimate, exact distances to
the three candidate counterpart geometries, action/proprioception history and
a shared GRU contact head. It receives no task, case, stage, predicate or
contact label at prediction time. The only difference in the ablation is that
the six wrench values, their norms and the wrench-present flag are zeroed.

The table reports mean and sample standard deviation over seeds 0--4. The
geometry-only association floor is deterministic and therefore has no
standard deviation.

| Contact metric | Geometry association floor | History GRU + wrench | History GRU - wrench |
| --- | ---: | ---: | ---: |
| all-waypoint top-1 | **0.9246** | 0.8765 +/- 0.0031 | 0.8570 +/- 0.0126 |
| macro recall | **0.8898** | 0.7192 +/- 0.0518 | 0.7159 +/- 0.0602 |
| all-waypoint NLL | **0.1642** | 0.3489 +/- 0.0264 | 0.3636 +/- 0.0238 |
| contact-only top-1 | **0.9515** | 0.7172 +/- 0.0278 | 0.6476 +/- 0.0525 |
| contact-only NLL | **0.2358** | 0.8411 +/- 0.1407 | 0.9029 +/- 0.1259 |

Wrench improves contact-only top-1 by 6.96 percentage points on average and
slightly improves likelihood, so physical response contains useful evidence.
It does not reliably solve counterpart association: macro recall changes by
only 0.33 percentage points, and movable-neighbour recall ranges from 0.261 to
0.696 with wrench across seeds. A generic recurrent fusion head is therefore
both weaker and less stable than explicit known-geometry association on this
diagnostic. This falsifies the simpler novelty claim that adding force history
to a shared sequence encoder is sufficient for transferable precision.

### 5.3 First structured contact and activation belief

A third diagnostic replaces unconstrained recurrent state with explicit latent
variables. Contact counterpart is a causal categorical Bayes filter over
`none`, `goal`, `boundary`, and `movable_neighbour`. One global transition
matrix is estimated from training sequences with Dirichlet smoothing. The
known-geometry emission power is selected from `{0.5, 1, 2, 4}` using only
training class-balanced NLL. Separately, a probabilistic forward pass over the
declared predicate/stage DAG exports activation probabilities without a named-
task phase machine. Task, case, stage and predicate IDs are not model features;
renaming stage and predicate IDs leaves the numerical belief unchanged.

| Contact metric | Independent geometry emission | Structured contact belief |
| --- | ---: | ---: |
| all-waypoint top-1 | 0.9246 | **0.9501** |
| macro recall | 0.8898 | **0.9431** |
| all-waypoint NLL | 0.1642 | **0.1583** |
| contact-only top-1 | **0.9515** | 0.9383 |
| contact-only NLL | 0.2358 | **0.1982** |
| movable-neighbour recall | 0.6957 | **0.9565** |

The result is informative rather than conclusive. Explicit temporal contact
state substantially improves minority-class association, macro recall and
likelihood, while losing 1.32 percentage points of contact-only top-1. The
probabilistic activation graph also slightly worsens active-state Brier from
0.00196 to 0.00269. It therefore demonstrates that the proposed representation
has useful structure, not that R2 has passed. The next model must learn
geometry-conditioned transition/observation uncertainty and calibrate the
joint margin/contact/activation posterior rather than using one global HMM.

### 5.4 Strict test-only tying and learned-factor diagnostic

The previous table combines validation and test. A stricter diagnostic uses
validation only to compare contact class-weight exponents and then reports the
held-out test composition once with exponent `0.5`, selected by validation
macro recall and overall NLL. The structured filter is also evaluated with all
three contact-role transition rows tied. Tying preserves only the physical
`none` versus `contact` distinction and prevents memorizing role-specific dwell
statistics.

| Test-only contact metric | Independent geometry | Identity-specific HMM | Shared-contact HMM | Learned shared factor, 5 seeds |
| --- | ---: | ---: | ---: | ---: |
| all-waypoint top-1 | 0.9472 | 0.9614 | **0.9675** | 0.9557 +/- 0.0009 |
| macro recall | 0.8670 | 0.9363 | **0.9423** | 0.8580 +/- 0.0003 |
| all-waypoint NLL | 0.1672 | 0.1035 | 0.1079 | **0.0954 +/- 0.0022** |
| contact-only top-1 | **0.9430** | 0.9241 | 0.9367 | 0.8861 +/- 0.0000 |
| contact-only NLL | 0.2561 | 0.2021 | 0.2141 | **0.1965 +/- 0.0065** |
| movable-neighbour recall | 0.5625 | **0.9375** | **0.9375** | 0.6250 +/- 0.0000 |

The candidate-shared HMM improves both all-waypoint and macro accuracy without
role-specific transition parameters, so the structured gain is not explained
by memorizing semantic contact roles. The learned shared residual factor is
well calibrated in NLL but sacrifices contact-only decisions and minority
recall. It is therefore a negative control, not the proposed method. These
results support explicit Bayesian state and parameter sharing, while showing
that a more expressive residual network does not automatically improve zero-
shot precision.

## 6. Evidence boundary and next experiment

R2-beta still does not pass R2:

- visual observations are synthetic pose perturbations, not rendered images
  or calibrated tracker posteriors;
- the wrench comes from primitive MuJoCo contacts, not a calibrated robot and
  wrist force/torque sensor;
- a first explicit graph/contact filter exists, but its global transition and
  analytic emission models are not the proposed learned, calibrated belief;
- a candidate-shared learned residual factor improves NLL but not held-out
  contact decisions, so it cannot support the proposed-method claim;
- nominal policies remain trajectory corruption classes rather than
  independently implemented upstream policies.

The next estimator experiment must compare, under the same beta histories:

1. Gaussian pose belief;
2. the completed geometry/history GRU with and without wrench;
3. geometry-conditioned contact association without learned history;
4. the first structured filter and the proposed learned graph belief;
5. privileged contact/state oracle.

Only if the proposed estimator reduces false-safe error and improves
calibration without the ensemble's false alarms should posterior-aware control
be implemented. This order keeps the RSS claim about transferable precision
state and decision value, rather than about one named task or a larger policy.
