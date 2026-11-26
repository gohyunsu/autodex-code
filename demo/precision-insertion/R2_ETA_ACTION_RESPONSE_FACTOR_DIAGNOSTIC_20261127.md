# R2-eta/theta/iota: action-response factor diagnostic

Date: 2026-11-27
Status: negative diagnostic; R2 does not pass

## Question

R2-zeta showed that a causal raw-history GRU detects occluded contact-driven
environment motion better than the current explicit belief. This diagnostic
tests whether that gap can be closed while preserving interpretable contact,
entity-displacement, margin and violation posteriors.

Three changes are evaluated in order:

1. **eta:** replace the fixed contact HMM likelihood with a shared learned
   contact factor conditioned on geometry emission history, action and robot
   wrench;
2. **theta:** replace the radial-risk heuristic with deterministic integration
   of the actual diagonal-Gaussian event `P(||delta x|| > tolerance)`;
3. **iota:** replace the single contact/action gain with a shared linear
   transition conditioned on Cartesian action, tracking error and world-frame
   contact force.

Every learned parameter uses train only. The same frozen test split and the
same 56-sample `occluded_bound_contact` evaluation subset are used. Contact
candidates share one factor and have no candidate-specific head. No task,
case, program, stage, predicate or evaluation label is an input.

## Common explicit interface

The learned contact factor produces a categorical contact posterior. A common
composer then propagates the constrained-entity state and exports:

- contact counterpart probabilities;
- constrained-entity displacement mean and diagonal covariance;
- active-constraint margin mean and standard deviation;
- active and violation probabilities.

This keeps the downstream semantics identical between analytical and learned
contact likelihoods. It also prevents a learned history encoder from silently
becoming the claimed belief.

## Radial-risk correction

The previous approximation used `sqrt(E[||x||^2])` as if it were the physical
displacement. During occlusion, growing covariance therefore looked like
object motion. Theta instead computes radial moments with 3-D Gauss-Hermite
quadrature and computes the threshold probability by conditioning on two
coordinates and evaluating the remaining Gaussian tail analytically.

This is a mathematical correction, not an acceptance threshold. It improves
rare-subset normalized-margin MAE, but it does not fix the decision error.

## Results

Mean ± sample standard deviation across five deterministic contact-factor
seeds:

| Model | Brier | False-safe | False-alarm | Margin MAE | Margin NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| causal raw-history GRU | **0.1752 ± 0.0324** | 4.86 ± 9.44% | **50.53 ± 26.99%** | 2.226 ± 0.274 | 2.179 ± 0.319 |
| eta: learned contact + scalar motion, old radial heuristic | 0.2317 ± 0.0001 | **0.0%** | 73.68 ± 0.0% | 2.212 ± 0.016 | **2.047 ± 0.003** |
| theta: learned contact + scalar motion, exact radial probability | 0.2521 ± 0.0002 | **0.0%** | 73.68 ± 0.0% | **2.098 ± 0.019** | 2.308 ± 0.019 |
| iota: learned contact + response-linear motion | 0.2684 ± 0.0004 | **0.0%** | 84.21 ± 0.0% | 4.029 ± 0.814 | 2.897 ± 0.037 |

The learned factor obtains high aggregate contact classification, but the rare
disturbance decision remains worse than the raw-history GRU. Exact radial
integration shows that the false alarms are not merely a probability-formula
artifact. The response-linear transition overfits 74 visible contact-motion
transitions and transfers poorly to held-out geometry.

## Interpretation

The missing method is not a larger contact classifier and not a global linear
response regressor. A viable next estimator must represent a distribution over
interaction regimes in a local geometry-conditioned frame. In particular, it
must distinguish contact-without-transfer, sticking, sliding and environment
motion, then update those modes from action and robot response while retaining
the explicit entity and constraint posterior.

The next comparison must therefore use:

1. a geometry-conditioned mixture transition rather than one global gain;
2. a learned likelihood over tracking-error/wrench innovation under each
   interaction mode;
3. a differentiable or otherwise trainable Bayesian update whose exported
   state remains explicit;
4. the same five-seed raw-history GRU, eta/theta/iota variants and point-state
   controls;
5. held-out geometry and graph composition, followed by synchronized real
   observations before an RSS claim.

## Reproducibility

- corpus manifest:
  `f62cf78086aaf38bdd47f334eef5d877e9a99a60cb3eece8516ecced13b6b6b0`
- complete report hashes and numerical summaries:
  `research_results/r2_eta_action_response_factor_20261127/summary.json`
