# Mechanics-belief observability contract

Date: 2026-11-27
Status: interface contract only; no estimator result is claimed

## Purpose

The RSS method must not fill a large latent state with quantities that the
robot cannot observe. This contract separates four kinds of information:

1. **measured** — robot `q`, `dq`, command, torque/net wrench and camera frames;
2. **estimated from measurements** — multi-view pose hypotheses and filtered
   object twist;
3. **geometry-derived** — closest surface patches, normals and signed-gap
   distributions computed from pose hypotheses and known/reconstructed shape;
4. **inferred** — probabilities and wrench/motion moments of sparse interaction
   hypotheses after comparing commanded and observed response.

Exact simulator contact, exact point force and pointwise pressure are
evaluation-only. They cannot appear in a deployable belief artifact.

## Minimal flow

```text
camera frames -> entity pose hypotheses ----+
robot command/q/dq/wrench ------------------+--> temporal filter
known or reconstructed geometry ------------+       |
                                                     v
                                      proximity-induced patch candidates
                                                     |
                                                     v
                                      sparse interaction posterior
                                                     |
                                                     v
                                      task-constraint margin query
```

Object velocity is optional. Robot `dq` is measured directly; an object twist
is only exported when a finite-difference or temporal filter has sufficient
pose history. Missing twist, relative motion or reaction wrench is encoded as
`null`, not as a fabricated zero.

The action channel follows the same rule. Only a command explicitly recorded
by the controller is exported as `base_action`. A difference of measured
joint positions is robot response, not the causal command, and remains in the
proprioceptive history rather than being relabelled as an action.

## Contact semantics

Geometry creates only physically possible candidate patches. A candidate is
weighted by how well it explains the action-conditioned motion and net-wrench
history. The artifact stores a probability and patch moments; it does not
declare an exact contact point.

`sticking`, `sliding` and `jam` are downstream summaries. They are not fields
in this world-belief schema:

- stick/slide may be derived from relative tangential motion and friction
  uncertainty;
- transfer may be derived from the counterpart twist response; and
- jam requires a task-relative lack of progress and feasible correction, not
  merely nonzero force.

## Machine-readable contract

- schema:
  `config/precision_mechanics_world_belief.schema.json`
- semantic validator:
  `precision_layer.mechanics_belief.validate_mechanics_world_belief`

The validator requires deployment-visible provenance, normalized pose
mixtures and normals, finite uncertainty, known entity pairs and observable
integrated wrench semantics. It explicitly rejects `pointwise_pressure`,
`exact_contact_force`, `simulator_contact` and non-empty privileged provenance.

Passing this validator proves only that an estimator output is honestly
represented. It does not prove the output is accurate, calibrated or useful
for control. Those claims remain subject to R2 and R3.

## Minimal executable contact update

`precision_layer.interaction_posterior` makes the smallest non-heuristic
connection between continuous geometry and contact evidence executable.  For
one geometry-induced patch hypothesis, pose/shape uncertainty gives a signed
gap distribution

```text
g ~ Normal(mu_g, sigma_g^2)
P_geometry(contact) = P(g <= 0).
```

An independently calibrated observation model consumes the recorded command
and response history and returns one joint likelihood ratio

```text
ell = log p(response history | contact)
    - log p(response history | no contact).
```

The posterior is then the exact binary Bayes update

```text
logit P(contact | history) = logit P_geometry(contact) + ell.
```

No force, speed or gap cutoff is introduced by this update.  In particular,
the module does not claim that nonzero wrench means contact.  The response
model must learn or analytically specify how command, tracking error, object
motion, wrench and optional tactile history differ under the two hypotheses,
and its calibration is part of R2.  Different patch hypotheses are updated as
marginals rather than normalized against one another, so simultaneous contact
is not ruled out by construction.

This implementation is an inference primitive, not an R2 result.  R2 still
requires a learned or calibrated response likelihood, held-out geometry and
mechanism tests, comparison with matched raw-history baselines, and verified
real observations.

The geometry term is also executable without binding the method to one
simulator.  `precision_layer.geometry_patch_belief` accepts pose mixtures for
an entity pair and a backend closest-pair callback.  It propagates each local
SE(3) covariance through signed gap, the entity-local closest point and the
world normal by central linearization, then combines discrete pose hypotheses
with the law of total variance.  A CAD/SDF or collision engine can therefore
replace MuJoCo without changing the belief interface.  Opposing normal modes
are kept as separate hypotheses rather than averaged into a fake contact
normal.

This first-order propagation is a baseline, not an assumption that collision
geometry is globally smooth.  Near feature switches, highly curved surfaces
or large pose uncertainty, sigma-point, particle or sampled geometry queries
must be compared.  That comparison belongs to R2 calibration; the current
implementation makes the approximation explicit and testable.
