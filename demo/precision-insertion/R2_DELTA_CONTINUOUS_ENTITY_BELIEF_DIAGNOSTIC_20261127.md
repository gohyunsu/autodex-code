# R2-delta: continuous entity-motion belief diagnostic

Date: 2026-11-27
Status: synthetic component ablation; **not an R2 pass**

## Question

Does a continuous relative entity-pose belief improve constraint inference, and
does contact-conditioned propagation provide value beyond direct multi-view
tracking?

The experiment uses the same task-name-free gamma physics corpus. Its delta
observation model additionally renders noisy multi-view pose hypotheses for
environment entities declared by each constraint program. The entity is fully
occluded at randomly selected samples; no privileged margin or contact label
is included in the observation.

Only program-declared entities are exposed. The first attempted corpus was
rejected by the existing audit because simulator-only neighbours absent from a
program leaked into the observation. The generator was corrected rather than
the audit being weakened.

## Observation support

The movable-neighbour visibility in programs that declare a disturbance
budget is:

| Split | Cases | Visible samples | Occluded samples | Occlusion rate |
| --- | ---: | ---: | ---: | ---: |
| train | 10 | 271 | 139 | 33.90% |
| validation | 3 | 83 | 40 | 32.52% |
| test | 12 | 345 | 147 | 29.88% |

Every visible entity pose is represented as a six-dimensional tangent-space
mean and diagonal covariance. The current simulator physically excites only
translation; rotation remains in the interface but is not identified evidence.

## Continuous filter

For every entity bound by a `disturbance_budget` predicate, the filter keeps

```text
b(delta_xi_entity) = N(mu_6D, Sigma_6D).
```

When visible, multi-view pose hypotheses perform a diagonal Kalman update.
When occluded, the state propagates with process uncertainty. The full model
also adds a shared contact-action translation factor weighted by posterior
contact with the bound entity. The factor is fit from train only and exposes
no task, case, stage or predicate ID.

The fitted factor is weak:

- contact-action translation gain: `0.00372`;
- visible contact transitions in train: `7`;
- free transitions in train: `152`.

This already suggests that the current procedural dynamics do not identify a
useful action-to-environment-motion model.

## Matched test comparison

All rows use the same delta observations, shared-contact HMM, validation-only
scalar calibration and test split.

| Method | Violation Brier ↓ | ECE ↓ | False safe ↓ | False alarm ↓ | Margin MAE ↓ | Margin NLL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| independent pose/contact | 0.09387 | 0.07572 | 17.08% | **3.66%** | 2.7469 | 39.942 |
| calibrated binary disturbance | 0.05312 | **0.04511** | 6.04% | 5.16% | 2.7469 | 39.942 |
| continuous, contact only | 0.07958 | 0.06436 | 11.76% | 8.49% | 3.1552 | 4.795 |
| continuous, vision only | 0.04589 | 0.05734 | **4.13%** | **3.66%** | **1.4473** | 3.447 |
| continuous, vision + contact | **0.04584** | 0.05725 | 4.21% | **3.66%** | 1.4477 | **3.396** |

## Falsification result

Continuous entity tracking is clearly useful: relative to the independent
baseline it approximately halves margin MAE and substantially reduces
violation Brier and false-safe decisions. It also dominates the binary model
on Brier, false safe, false alarm and continuous margin quality, though the
binary model has better aggregate ECE.

The current **contact transition is not established as useful**. Full and
vision-only results are effectively tied; vision-only is slightly better on
false safe and margin MAE, while full is slightly better on Brier/NLL. The
contact-only ablation is much worse. Therefore the current gain must be
attributed to direct environment tracking, not to multimodal contact
adaptation.

This is scientifically important for the RSS direction:

- direct tracking of every constraint-relevant entity is a required strong
  baseline, not the proposed multimodal contribution;
- a learned contact model must be evaluated specifically on occluded intervals
  where vision cannot directly observe entity motion;
- the procedural corpus needs richer, identifiable contact dynamics and more
  contact transitions before a contact-state model is trained;
- real Franka proprioception/wrench and evaluation-only environment metrology
  are still required.

## Claim boundary

This diagnostic does not prove raw-image tracking, rotational SE(3), real
contact inference, zero-shot graph transfer, controller decision value or
physical manipulation success. It only proves the implementation and exposes
which component produced the synthetic gain.

SHA-256 anchors:

- delta estimator manifest: `28cf9a7531d97c00d435cc6eda4ee8d2bbe572daeb42d7a14cc357effd15c617`
- independent report: `eed67a40576d69c164ffc032b0daabf4977551fb394eba924183dff28a05e78d`
- binary calibrated report: `db775ad61304b1d105682b21fd7024bdfd3ee3f762f1cb43a728991aa1b576a3`
- continuous full report: `74acabd7c5d5338823f7cbaebca19bb4bf11786db910cccfda96ea68bd3cb440`
- continuous vision-only report: `2c68a91ce80d1e0cb82055e07b88f60ffeda4ce8b066c3674eb0b72975dcd647`
- continuous contact-only report: `af7562276b2b45a4a082758a7dcafb062fd0a3b797ea205cce384aa5fe7735ca`
