# Variable-entity SE(3) observation contract

Date: 2026-11-27
Status: executable R2 data boundary; R2 not passed

## 1. Purpose

The variable-entity MuJoCo corpus previously stored only privileged margins
and contact labels. Feeding those values to an estimator would make active-
constraint inference circular. This observation bridge produces a physically
separate deployment-visible stream while never opening privileged label
contents.

The same schema is intended for both synthetic and real sources:

- per-entity multi-view SE(3) hypotheses with covariance and source IDs;
- the nominal six-dimensional Cartesian action increment;
- generalized pose/velocity and tracking error;
- a six-axis wrench without contact counterpart or interaction-mode identity;
- frame references when raw images are available.

## 2. Implemented synthetic bridge

For each compositional physics case, the bridge replays the saved world and
emits payload, goal, every static boundary and every movable entity. True
non-identity payload orientation is preserved before view noise is applied;
the earlier identity-centred quaternion approximation is no longer used for
this corpus.

The default diagnostic model uses four independent views, 1.5 mm translation
noise, 0.86 degree rotation noise and 10% per-view dropout. View dropout can
remove every hypothesis for an entity at a sample; proprioception remains
available and no artificial observation is inserted. Optional contiguous
entity blackout is sampled without consulting physical labels.

Synthetic generalized state is explicitly six-dimensional payload pose, not
Franka joint state. It tests estimator interfaces only and must not be
reported as a calibrated robot model.

## 3. Reproduction and audit

```bash
PYTHONPATH=. /home/hyunsu/miniconda3/envs/autodex_bodex/bin/python \
  scripts/precision_layer/generate_observation_corpus.py \
  /tmp/precision_compositional_physics_v1_20261127 \
  /tmp/precision_compositional_observations_v1_20261127 \
  --include-environment-entities
```

The generated corpus passed `precision_layer.estimator_corpus` with zero
errors. The audit verifies that observation and privileged label paths are
different and recursively rejects privileged margin, activation, satisfaction
and contact-identity keys from observations.

| Quantity | Result |
| --- | ---: |
| Cases | 84 |
| Observation samples | 5,124 |
| Entity pose groups | 33,182 |
| View-level pose hypotheses | 121,631 |
| Nonzero-wrench samples | 580 |
| Samples missing at least one entity after view dropout | 2 |
| Six-dimensional action samples | 5,124 |
| Sample period from physics manifest | 4 ms |

The label-separation test also replaces label contents with invalid text before
generation; observations still generate and audit successfully.

The physics manifest, not a CLI default, is authoritative for sample time. In
this run two 2 ms physics substeps produce one 4 ms observation sample. Base
actions declare `translation_m_rotation_vector_rad`; synthetic `q` declares
payload position plus rotation vector and is never presented as robot joints.

## 4. Scientific boundary

The manifest remains `passes_R2: false`. Pose hypotheses are generated from
simulator state rather than raw pixels, wrench/dynamics noise is not calibrated
to a robot, and interaction mode/contact counterpart exists only as a future
evaluation-only label. The next R2 evidence requires:

1. raw multi-view images processed by the same frozen tracking interface;
2. synchronized real robot action, state and wrist wrench;
3. evaluation-only metrology for constraint margins and contact/mode identity;
4. matched point-state, raw-history and explicit-belief estimators trained only
   on development partitions;
5. held-out physical geometry, layout, composition and upstream-policy tests.

This boundary permits multi-view tracking and proprioceptive/contact adaptation
to be compared without treating either sensor's output as ground truth.
