# Rigid Bread Holder Transfer Assets

This branch adds pipeline-compatible geometry, full-SE(3) multi-view
perception, fixed-grasp planning, and execution entry points for moving a rigid
bread model between two identical printed holders. It does not yet claim a
physically validated grasp or transfer trajectory.

## Geometry method

- Bread face outline: four calibrated Capture4 views, SAM masks, a jointly
  optimized ChArUco board pose, and metric board-plane silhouette intersection.
- Bread thickness: Capture4 Fast-FoundationStereo on the near-parallel front
  pair. The latest extrinsic requires the automatic order
  `25322642 -> 25305462`; the legacy order produces invalid disparity.
- Holder: the supplied metric STL, rebased to the center of its support
  footprint on the base plane, and preserved as exact concave static collision.
- Bread collision: a convex collision proxy of the reconstructed watertight
  prism.

Measured bread dimensions are approximately `104.93 x 20.94 x 130.31 mm`
(width x thickness x height). The holder slot is `24 mm`, leaving `3.06 mm`
total nominal clearance.

The tabletop policy contains exactly two approved stable placements: the
photographed front broad face down (`000`) and back broad face down (`001`).
Narrow-edge balancing poses are deliberately excluded.

Stereo validation used two independent flat captures. Their trimmed-mean
thicknesses are `20.941 mm` and `20.946 mm`; the surrounding table-plane
residual medians are `0.734 mm` and `0.741 mm`.

## Rebuild

```bash
cd /home/hyunsu/precision-moving-socket
PYTHONPATH=demo/bread-transfer:demo/precision-insertion \
  /home/hyunsu/.venvs/precision-foundpose/bin/python \
  demo/bread-transfer/build_assets.py \
  --evidence-root /home/hyunsu/precision_insertion_project/evidence \
  --calibration-dir /home/hyunsu/shared_data/handeye_calibration_jisoo/20261204_225313_franka/0/cam_param \
  --board-config demo/precision-insertion/config/zerodex_charuco_board11_50mm.json \
  --output-root /home/hyunsu/precision_insertion_project/assets/bread_transfer_20261217
```

Validate and render:

```bash
/home/hyunsu/.venvs/precision-foundpose/bin/python \
  demo/bread-transfer/validate_assets.py \
  /home/hyunsu/precision_insertion_project/assets/bread_transfer_20261217

/home/hyunsu/.venvs/precision-foundpose/bin/python \
  demo/bread-transfer/render_asset_preview.py \
  /home/hyunsu/precision_insertion_project/assets/bread_transfer_20261217 \
  /home/hyunsu/precision_insertion_project/assets/bread_transfer_20261217/bread_holder_preview_1920x1080.png

/home/hyunsu/.venvs/precision-vlm/bin/python \
  demo/bread-transfer/render_axis_conventions.py
```

The axis renderer uses the actual runtime meshes and produces a 1920x1080
comparison grid, one image per object, and a machine-readable convention
manifest under `axis_visualization/`.

`estimate_stereo_thickness.py` is intended to run in Capture4's existing
`object_6d` environment and reuses its Fast-FoundationStereo TensorRT engines.

### Capture4 FoundPose onboarding

Capture4's RTX 5060 Ti (compute capability 12.0) is newer than the installed
xFormers and Faiss GPU kernels. Use `XFORMERS_DISABLED=1` so DINOv2 uses native
PyTorch SDPA, and run `tools/run_onboard_cpu_faiss.py` in the existing
`gotrack_cu128` environment. The wrapper changes only the current Python
process: template rendering and DINO features remain on GPU, while the final
K-means runs with CPU Faiss. It does not modify the shared MV-GoTrack checkout.

The committed wrapper SHA256 is
`718376aeb5ce5c46ed277e3a1dd5496dd1c84be9a9a9886dd2fa6e5e2aa`.

## Runtime pipeline

The runtime path uses the existing ZeroDex FR3/Robotiq stack, but estimates
the bread, occupied source holder, and empty target holder independently as
unconstrained full SE(3) objects:

1. Role-specific SAM masks are acquired from all four calibrated Capture4
   views.
2. FoundPose proposes per-view CAD poses for the selected object identity.
3. Candidates are scored across all views and jointly silhouette-refined.
4. The fixed top grasp closes across bread thickness and approaches from the
   measured bread crown direction.
5. AutoDex collision/IK/approach checks preflight the grasp against both exact
   holder collision meshes.
6. The held bread is extracted along the measured source-holder outward axis.
7. Its target pose is composed in the independently measured target-holder
   frame. The hand moves to the closest CAD-clear preplacement pose, 30 mm
   from the seated pose for the current holder.
8. In online-correction mode, all four views remeasure the held bread there.
   The measured bread-to-hand relation maps the full target bread pose to a
   corrected hand pose, jointly correcting translation and orientation.
9. Placement is replanned from that corrected state, descends along the
   measured target-holder slot axis, releases, retreats on that axis, and
   returns to clear view.

No table normal, upright assumption, world-Z stroke, or support-plane pose
constraint is used in these calculations. The two holder instances share one
CAD/FoundPose representation but use distinct prompts and masks.

The fixed top grasp and every trajectory are preflighted before robot motion.
Plan-only is the default. Motion additionally requires
`--execute --motion-confirmation MOVE_BREAD`.

## Live commands

Use the current local-only ZeroDex launch, calibration, robot configuration,
meshes, and FoundPose representations:

```bash
cd /home/hyunsu/precision-moving-socket
source demo/precision-insertion/config/zerodex_capture4_franka_20261204.env.sh
source demo/precision-insertion/config/zerodex_capture4.env.sh
export PYTHONPATH="$PRECISION_EXTRA_PYTHONPATH:$PRECISION_CUROBO_PYTHONPATH:$PWD/demo/bread-transfer:$PWD/demo/precision-insertion:$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Install once. This workstation-owned process keeps Capture4 streaming;
# perception jobs attach without rearming or stopping the shared cameras.
install -Dm644 \
  demo/precision-insertion/config/precision-bread-camera-owner.service \
  "$HOME/.config/systemd/user/precision-bread-camera-owner.service"
systemctl --user daemon-reload
systemctl --user enable --now precision-bread-camera-owner.service
export PRECISION_ATTACH_CAMERAS=1

PY="$PRECISION_PLANNER_PY"
LAUNCH=/home/hyunsu/precision_insertion_project/runtime/active_shared_data/AutoDex/precision_insertion/zerodex_capture4/launch.json
ASSETS=/home/hyunsu/precision_insertion_project/assets/bread_transfer_20261217_final
STAMP=$(date +%Y%m%d_%H%M%S)
SCENE=/home/hyunsu/precision_insertion_project/runs/bread-transfer/scene_$STAMP

"$PY" demo/bread-transfer/capture_bread_scene.py \
  --launch-config "$LAUNCH" \
  --asset-root "$ASSETS" \
  --foundpose-root "$ASSETS/foundpose_assets" \
  --remote-runtime-root /home/capture4/hyunsu/bread_transfer_runtime_20261217 \
  --output-dir "$SCENE" \
  --init-ports 15106 15107 16993
```

Inspect the saved `bread/`, `source_holder/`, and `target_holder/`
source, mask, SAM-overlay, CAD-overlay images, and `scene_poses.json`. The
scene record also freezes SHA-256 hashes for intrinsics, camera extrinsics, and
Franka C2R. All three translations are initialized independently by robustly
triangulating their admitted mask-centroid rays while retaining FoundPose
rotation candidates; refinement remains a joint multi-view CAD silhouette fit.
The source-holder pose is never composed from the bread pose: their measured
relative transform is saved only as a lean/seating diagnostic. No table normal
or upright constraint is introduced. Only a scene with `planning_ready: true`
can enter preflight. Then preflight from the live robot state without motion:

```bash
PLAN=/home/hyunsu/precision_insertion_project/runs/bread-transfer/plan_$STAMP
demo/bread-transfer/run_local.sh   --scene-poses "$SCENE/scene_poses.json"   --asset-root "$ASSETS"   --output-dir "$PLAN"   --read-live-start   --robot-config "$PRECISION_ROBOT_CONFIG"
```

After reviewing the measured poses and complete plan, execute from a fresh
output directory:

```bash
EXEC=/home/hyunsu/precision_insertion_project/runs/bread-transfer/execute_$STAMP
demo/bread-transfer/run_local.sh   --scene-poses "$SCENE/scene_poses.json"   --asset-root "$ASSETS"   --output-dir "$EXEC"   --execute   --online-preplacement-correction   --motion-confirmation MOVE_BREAD   --robot-config "$PRECISION_ROBOT_CONFIG"
```

All runtime inputs and outputs above are local SSD paths. NAS publication is a
separate post-run operation.

After both FoundPose representations are present, finalize and hash the runtime
manifest:

```bash
"$PY" demo/bread-transfer/finalize_runtime_assets.py "$ASSETS" --write
```

`runtime_status.json` is authoritative for readiness. The initial PoC captures
all three full-SE(3) object poses immediately before planning; it does not yet
run online bread/holder tracking during robot motion. That extension is kept
separate so the first physical validation does not silently claim a tracking
capability that is not connected.

## Validation boundary

Geometry, full-SE(3) target construction, fixed-grasp planning, source/target
axis strokes, and runtime entry points are covered by tests. The seated
bread-to-holder transform is CAD-derived and must be confirmed from the first
live pose overlay and plan-only result before the first physical execution.
The online correction path is connected but is not claimed successful until
its held-bread observation, corrected motion, holder contact, grasp compliance,
and final physical placement are observed in a complete execution.
