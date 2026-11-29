# ZeroDex capture4 profile (kds-Z790)

## Current Robotiq runtime (2026-11-27)

The commissioned ZeroDex end effector is a **Robotiq 2F-85**, not the stock
Franka Hand. The current machine profile therefore defaults to
`PRECISION_END_EFFECTOR=robotiq_2f85`. The local real-time FCI daemon owns only
the FR3 arm; capture4 owns the Robotiq RS-485 adapter and exposes the isolated
command/state service at ports 5565/5566. Consequently, the daemon message
`Gripper not available` is expected and must not be interpreted as a missing
Robotiq.

The Robotiq mode has its own 8-DoF cuRobo/URDF contract (seven arm joints and
one independent 2F-85 mimic joint), straight-adapter transform, CAD-derived
collision spheres and candidate namespace. Its catalogue contains eight
upright radial approaches and two lying top-down wrist flips; all ten retain
the existing 20 mm insertion endpoint collision screen. The Inspire and stock
Franka Hand modes remain available and use different assets and candidates.

For a moved socket, acquire a clean socket-only session first. Do not move the
socket after this capture:

```bash
cd /tmp/precision-integrate
export PRECISION_EXPERIMENT_PROFILE=mvgotrack_axis_alignment_capture4.env.sh
SOCKET_RUN="$HOME/precision_insertion_project/sessions/socket_$(date +%Y%m%d_%H%M%S)"
bash demo/precision-insertion/run_zerodex_capture4.sh --camera-only \
  --socket-only --output-dir "$SOCKET_RUN"
```

After the command finishes, put the key on the same table. Start the local FR3
daemon in another terminal and leave it running:

```bash
cd /home/hyunsu/vive-teleop
sudo bash ./scripts/run_franka_daemon.sh
```

Then plan from the new key pose without executing pickup:

```bash
cd /tmp/precision-integrate
export PRECISION_EXPERIMENT_PROFILE=mvgotrack_axis_alignment_capture4.env.sh
export PRECISION_REUSE_SESSION_EVIDENCE="$SOCKET_RUN/socket_evidence"
export PRECISION_KEY_ALREADY_PLACED=1
bash demo/precision-insertion/run_zerodex_capture4.sh --plan-only
```

If planning returns a complete pickup/lift/transfer/20 mm insertion path, run
the same command with `--run`. The accepted same-session FoundPose pose starts
MV-GoTrack before planning; tracker initialization overlaps cuRobo, remains
continuous through pickup/lift/transfer, and is read again at the stopped
pre-insertion hold for symmetry-reduced XY and optional axis correction.

## Historical restart state (2026-11-02)

The robot and Inspire hand are currently off. The newest saved 5 mm socket
measurement used by the latest physical runs is
`/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/camera_only/20261102_171947_692640196_627800/socket_evidence`.
Its robot-frame socket translation is approximately
`(0.676919, 0.074908, 0.062940) m`. All four views produced a body mask;
the per-capture pose cluster retained cameras `25322639`, `25322642`, and
`26053248` and excluded `25305462` for that measurement only. This is not a
persistent camera blacklist.

Reuse this evidence only while the socket fixture and camera geometry have
physically remained fixed since that capture. If either moved, omit
`PRECISION_REUSE_SESSION_EVIDENCE`, measure the socket once with the key
absent, and use the newly created evidence for the session. The older
2026-10-30 `_03`/`_04` bundles describe earlier fixture locations and are not
current restart inputs.

Run outputs and active assets stay under the independent
`/mnt/paradex2/hyunsu/precision_insertion` project; the capture4 camera
installation remains the explicit external dependency.

If the socket fixture and camera geometry have not moved, start the robot,
selected end effector, FCI daemon, and namespaced capture4 services as
described below. With the key upright on the calibrated table surface, use:

```bash
cd /home/hyunsu/autodex-code
export PRECISION_GAP_MM=5
export PRECISION_REUSE_SESSION_EVIDENCE=/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/camera_only/20261102_171947_692640196_627800/socket_evidence
export PRECISION_KEY_ALREADY_PLACED=1
export PRECISION_LABEL_MODE=manual
export PRECISION_EXPERIMENT_PROFILE=fixed_grasp_endpoint_alignment_5mm.env.sh
bash demo/precision-insertion/run_zerodex_capture4.sh --check
# Run this only after Franka, the selected end effector, FCI and the daemon are ready:
bash demo/precision-insertion/run_zerodex_capture4.sh --run
```

The experiment profile is separate from the ZeroDex machine profile. The
endpoint baseline above selects gap `5`, candidate `table/0/20195`, the
fixed-candidate policy, and endpoint/temporal alignment. Its controlled A/B
counterpart is
`fixed_grasp_partial_shape_alignment_5mm.env.sh`; it changes only the
same-trial alignment source to `partial_shape`, which falls back to the
endpoint/temporal result when a multi-view shape fit is unavailable.
Every fresh key observation replans the same grasp; session attempt history
cannot silently switch to another grasp. If that grasp has no plan for the
current observation, the trial reports no plan instead of falling through.
Leave `PRECISION_EXPERIMENT_PROFILE` unset for ordinary adaptive candidate
selection. Direct CLI equivalent: `--initial-candidate table/0/20195
--fixed-candidate`.

The final command moves the robot. If the socket fixture moved, unset
`PRECISION_REUSE_SESSION_EVIDENCE`, remove the key for a new socket-only
measurement, and then place the key for the following trial. The detailed NAS
layout, recording upload command, and known limits are in
[ZERODEX_NAS_PROJECT.md](ZERODEX_NAS_PROJECT.md).

The current four-camera closed-loop route follows the measured cumulative
socket-frame XY motion when it frames the next Qwen key box or native-pixel
key-axis ROI. The original post-lift target alone is no longer reused after
each lateral move. In archived attempt `9542c1bd`, three executed shifts
totaled approximately (-8.4, +27.1) mm, while the old projected key-tip
pixel stayed identical in all four observations. The new per-observation
`nominal_key_xy_shift_socket_m` records the prediction used for the crop;
the detected image point and triangulated residual remain independent
measurements. This is a crop-location correction, not a claim that the key
stayed rigid in the hand or that the 20 mm stroke is collision-free.

To skip a grasp with an observed physical or measured-hand endpoint failure
in a new session, set `PRECISION_EXCLUDED_CANDIDATES=table/0/20096` (comma
separate multiple keys). The session records these exclusions separately from
grasps attempted in that session. The next eligible candidate still runs the
normal fresh-scene v8 pickup and insertion preflight. On 2026-10-29, the
measured 5 mm `table/0/20096` hand intersected the socket at the corrected
20 mm endpoint; with it excluded, `table/0/20195` passed nominal planning.

The stock pickup follower can finish with a small joint residual. After its
squeeze command completes, the pickup record now saves the arm residual as a
diagnostic and the lift planner starts from fresh measured arm and Inspire
joints. This removed a duplicate 0.02 rad arrival gate that stopped a held
`table/0/20195` pickup before lift on 2026-10-29 (measured joint-7 residual
0.0336 rad). A grasp-success label still requires the later lift image.

The latest source and saved-image audit is in
[VLM_LABEL_REVIEW_20261029.md](VLM_LABEL_REVIEW_20261029.md). The
[episode consistency review](EPISODE_CONSISTENCY_20261029.md) compares six
human-reviewed released-key trials and repeated XY feedback. Local Qwen
reproduced all six final visual labels in saved-image replay, but the
after-lift/preinsert coarse class has not demonstrated real transfer-slip
discrimination. The corrected 5 mm stroke for `table/0/20096` remains
unavailable because the measured hand intersects the socket at waypoint 9.
The ZeroDex 5 mm launcher now prefers the twice-inserted `table/0/20195`
and excludes `20096` by default. The former `208` preference has only
saved-scene planning evidence.

The ZeroDex profile defaults to `PRECISION_LABEL_MODE=manual` for the ongoing
human-reviewed episode collection. Every manual checkpoint also saves its
independent Qwen answer. Set `PRECISION_LABEL_MODE=vlm_only` explicitly to
test automatic labels; this changes the decision source, not image capture,
prompts, crops, or the geometric XY computation. The stock AutoDex launcher
retains its own default.

For the independent NAS project bundle and post-run recording upload, see
[ZERODEX_NAS_PROJECT.md](ZERODEX_NAS_PROJECT.md).

## Code layout and machine settings

### End-effector modes

The ZeroDex machine profile defaults to the Robotiq 2F-85; this does **not**
remove or replace the stock Franka Hand or Inspire implementation. The selected
end effector is an explicit runtime contract:

```bash
# ZeroDex default: 7 arm + 1 Robotiq mimic joint, analytic cylinder grasps.
PRECISION_END_EFFECTOR=robotiq_2f85 \
  bash demo/precision-insertion/run_zerodex_capture4.sh --check

# Preserved stock Franka Hand route: 7 arm + 2 finger joints.
PRECISION_END_EFFECTOR=franka_gripper \
  bash demo/precision-insertion/run_zerodex_capture4.sh --check

# Preserved AutoDex/Inspire route: 7 arm + 6 Inspire joints, BODex grasps.
PRECISION_END_EFFECTOR=inspire \
  bash demo/precision-insertion/run_zerodex_capture4.sh --check
```

Both modes use the same session, perception, lift, transfer, MV-GoTrack,
pre-insertion correction, insertion, release and final-label state machine.
They deliberately do not share grasp files or robot geometry. The default
mode selects `fr3_robotiq_2f85`, the eight-DoF URDF, analytic standing/lying
cylinder grasps and `AutoDex/candidates/robotiq_2f85`; the stock Hand mode
selects `fr3_gripper`; the Inspire mode selects `fr3_inspire` and the original
BODex candidates. Lift-image crops and reset/repose execution use
the measured joint-vector width to keep their FK and opening commands in the
same selected contract.  No conversion from an Inspire grasp to a gripper
grasp (or the reverse) is attempted.

### MV-GoTrack lifetime

In the tracker experiment profile, the accepted same-session SAM3+FoundPose
pose is the only absolute initializer. As soon as that pose and its
exposure-time robot state are admitted, the runtime copies the key pose and
mesh to the isolated capture4 tracker and starts or reinitializes it. This is
launched asynchronously so capture4 can produce its first tracked pose while
kds-Z790 performs cuRobo candidate preflight. The post-planning callback joins
that exact initializer before the action loop can expose pickup. Tracking then
continues without a restart through pickup, lift and transfer. At the stopped
pre-insertion hold, the consumer establishes a sequence barrier and uses the
first newer native-valid pose, so it cannot reuse an in-motion buffered frame.

The cylindrical `Dinf` contract discards axial yaw and resolves the equivalent
end exchange against the planned free insertion end. Only the resulting free
tip and unoriented axis enter socket-frame XY and optional tilt correction.
No tracker score, pose jump, workspace, age or task-success threshold is added
by this bridge.

`run_zerodex_capture4.sh` is the single entry point for `--check`,
`--camera-only`, `--plan-only`, and `--run`. It sources
[`config/zerodex_capture4.env.sh`](config/zerodex_capture4.env.sh), which
contains the kds-Z790/capture4 paths, addresses, camera IDs, straight-mount
URDF and CUDA header locations. To use another checkout or PC, export an
individual setting before launching, or set `PRECISION_SYSTEM_PROFILE` to a
separate shell profile that overrides only the changed settings. These
defaults do not change the AutoDex robot-PC
launcher or shared capture4 files.
`prepare_zerodex_capture4.py` also accepts the profile's capture IP and
four-camera/board-fit ID lists when rebuilding the local stage.

The machine profile also selects
[`config/zerodex_capture4_stage_policy.json`](config/zerodex_capture4_stage_policy.json)
through `PRECISION_STAGE_POLICY`. This versioned document contains the
current path-audit, motion-feedback, perception, landing and checkpoint
values formerly embedded in `robot_pc_stages.py`; the factory now only wires
those values into the existing stage implementations. Moving them did not
add a new physical admission gate: for example, hand clearance remains zero,
the board edge is not treated as the tabletop boundary, and cumulative XY
correction remains uncapped. A changed rig policy should be copied to a new
JSON file and selected in a system/experiment profile rather than patched
into action code. Runtime choices such as same-trial XY tolerance and maximum
correction step remain explicit launcher options because they define the
experiment rather than the FR3/camera installation.
The ZeroDex defaults for the 20-degree tabletop classifier, two-second
post-lift observation delay, and disabled pre-insertion audit rendering also
live in this document. Environment variables can still override them for a
named experiment, but the ordinary launcher no longer duplicates those
defaults.
`run_zerodex_capture4.sh --check` parses this same document without importing
hardware, records its SHA256 and reports the zero-clearance/uncapped-XY values
so a run cannot appear to use settings that differ from its static preflight.

### Optional capture4 Qwen placement

The default remains local Qwen on kds-Z790. The saved `table/0/20195` traces
attribute a median 3.36 s to all VLM inference in a run, so moving the model is
not assumed to improve end-to-end latency. There is now an optional capture4
configuration for an A/B timing experiment:

- all four camera IDs share one Qwen process and one loaded model on capture4;
- their requests are decoded in one GPU batch rather than loading four model
  copies or serializing four SSH processes;
- `capture4@147.46.219.136:77`, its Python, model, and worker paths live in the
  machine-specific
  [`zerodex_capture4_qwen_workers.json`](config/zerodex_capture4_qwen_workers.json);
- the worker reads submitted PNG bytes only. It does not open cameras, ParaDex,
  or the robot.

Prepare the project-owned worker package and an alternate runtime JSON without
changing the default:

```bash
cd /home/hyunsu/autodex-code
source demo/precision-insertion/config/zerodex_capture4.env.sh
/home/hyunsu/.venvs/precision-vlm/bin/python \
  demo/precision-insertion/setup_capture_qwen.py \
  --source-config "$PRECISION_STAGE_ROOT/franka_runtime.json" \
  --output-config "$PRECISION_STAGE_ROOT/franka_runtime_capture4_qwen.json" \
  --worker-root "$PRECISION_NAS_PROJECT_ROOT/runtime/qwen_worker" \
  --workers-json demo/precision-insertion/config/zerodex_capture4_qwen_workers.json
PRECISION_ROBOT_CONFIG="$PRECISION_STAGE_ROOT/franka_runtime_capture4_qwen.json" \
  bash demo/precision-insertion/run_zerodex_capture4.sh --check
```

The setup command also writes `runtime/qwen_worker/MANIFEST.json`. It lists the
three active worker source files, their byte counts and SHA256 hashes, the
source/output runtime configurations, and the exact camera-to-worker mapping.
Model weights remain in the separately managed project asset tree and are not
duplicated into the worker package.

Every independent per-camera batch is bound to its camera before dispatch.
The lift v5 two-view consensus and released-key socket
classification add a routing-only prompt envelope (`Camera <serial>.`) when
the backend is distributed; their classification questions are unchanged.
The pre-insertion closed-set and metric-grounding prompts already carry the
same camera identity. Reports retain the exact per-view prompt, and stages
whose local prompt has no camera token record `distributed_host_batch` so
their verifier accepts the envelope only for that execution mode. Historical
local reports continue to replay with their original unprefixed prompts.

Only an explicitly exported `PRECISION_ROBOT_CONFIG` selects this alternate
backend. Keep the local backend for physical runs until a saved-checkpoint A/B
test shows that model load plus PNG/SSH round trip is lower on the current
capture4 load. This is resource placement only; prompts, crops, view consensus,
labels, and motion decisions remain identical.

The profile also supplies the namespaced camera service manager's remote
asset root. For service commands in this checkout, load it in the calling
shell first:

The service manager copies the stock init daemon into its own capture4
namespace and applies `patches/capture4_init_hooks.patch` there. This keeps
SAM3 batching and frame provenance local to the precision insertion service;
the fork's stock AutoDex daemon remains unchanged.

```bash
cd /home/hyunsu/autodex-code
source demo/precision-insertion/config/zerodex_capture4.env.sh
python3 demo/precision-insertion/manage_zerodex_capture4_services.py check
```

Runtime responsibilities remain in the existing modules: `session_launch.py`
opens the calibrated camera session, `live_orchestration.py` sequences the
v8 trial, `franka_integration.py` assembles the stock FR3 planner and executor,
`zerodex_franka_integration.py` selects this rig's daemon and measured clear
view, and `live_task_handlers.py` runs held transfer, same-episode XY alignment,
insertion and final observation. `same_trial_xy.py` holds the XY measurement,
planned shift and corrected axial handoff. The many `probe_*.py` and
`render_*.py` files are offline diagnostics/presentation tools; they are not
imported into the live loop. Keep machine addresses and Python/asset locations
in the profile, task choices in launch/runtime JSON or explicit environment
options, and per-run evidence under `runs/`.

The capture4 profile sets `PRECISION_PREINSERT_AUDIT_OVERLAY=0`. The
after-lift/preinsert Qwen pair already uses raw camera pixels, so the live
checkpoint now records measured hand FK, the nominal held-key transform, the
frozen socket pose, and raw image hashes without loading visual meshes or
rendering a separate four-view 3D diagnostic. This removes a GPU render from
the local Qwen critical path; no VLM input, prompt, crop, or arrival label is
changed. Set `PRECISION_PREINSERT_AUDIT_OVERLAY=1` when an overlay is needed
for debugging. Existing reports with overlay PNGs remain verifiable. This
change has been checked with saved 5 mm cylinder frames; live latency has not
yet been measured after the change.

The capture4 launcher also sets `PRECISION_CHECKPOINT_RETAIN_ORIGINAL=0`.
Every checkpoint still stores and hashes all four undistorted full-resolution
images from which Qwen and the XY estimator select their views. It does not
additionally store
the four distorted source images, which are not model inputs. One saved 5 mm
pre-insertion checkpoint occupied about 37 MB when both copies were retained;
its four undistorted PNGs account for about 18 MB. Across the eight complete
fixed-`table/0/20195` timing traces, image persistence was a repeated cost.
In the latest complete trace, 16 PNG batches occupied 12.30 s in aggregate,
with a 0.375 s per-batch median; background writers left only 0.001 s total in
`evidence.pending_capture_write_wait`. The new setting therefore removes
duplicate bytes and shortens the synchronous initial/final checkpoint
writes, while the repeated closed-loop writes were already almost completely
overlapped with inference. Its physical-run latency has not yet been measured.
Set the value to `1` for a dedicated camera-undistortion derivation audit.
Frozen calibration, exposure/frame metadata, and the actual undistorted VLM
pixels remain in the ordinary run evidence.

The machine profile keeps all live launch controls, attempt evidence,
timing output and recording receipts on the workstation under
`$PRECISION_LOCAL_PROJECT_ROOT/runs/zerodex_capture4`. Static runtime inputs
also come only from local `active_shared_data`; there is no live NAS fallback.
The capture4 service receives a separate local
`$PRECISION_CAPTURE4_RUNTIME_ROOT` for any non-inline capture fallback, and
`PRECISION_LIVE_LOCAL_ONLY=1` suppresses the legacy tracker's automatic debug
crop upload. Neither path changes perception or motion decisions.
Run `materialize_zerodex_local_runtime.py` once before experiments to copy and
rebind launch, calibration, candidates, scenes, fixtures and object meshes.
SAM and Qwen use their local model caches. Capture4 keeps videos on its own SSD
until the explicit post-run collection step. The launcher rejects any live
input or mutable-output override that resolves below `/mnt/paradex2`.

After closed-loop alignment, the corrected axial handoff first screens and
plans the canonical 20 mm endpoint. If the hand/socket endpoint or sampled
held path cannot pass, the same measured hold is rebuilt for a 10 mm endpoint
and planned once. The fallback depth is an explicit experiment setting,
`PRECISION_SAME_TRIAL_AXIAL_FALLBACK_DEPTH_MM` (ZeroDex default `10`), and is
forwarded through the launcher and live runtime rather than embedded in the
planner function. The handoff records the requested and effective depths plus
both attempt reports, so release and outcome labelling use the path that was
actually executed. This is a pre-motion geometric/path fallback. A physical
force stop during an already executing stroke follows the explicit
`PRECISION_FORCE_LIMIT_ACTION`: verification uses `retreat`, while repeated
collection may use `release_and_continue` to record the crossing, open at the
stationary contact pose, and continue final clear-view outcome capture. It
never silently changes depth. Offline grasp admission still requires the
canonical 20 mm endpoint.

The live force stop is relative to the pre-insertion hold, not an absolute
wrist-Z reading. Let `f0` be the force already present at the hold, `f(t)` the
force from the existing FR3 state packet, and `a_s` the normalized measured
socket axis in the robot frame. Contact is reported when
`|(f(t)-f0)·a_s| > 12 N`. This avoids the 2026-11-02 false stop where the
stationary held setup already read approximately `+12.6 N` before descent.
It adds one three-vector subtraction and dot product per follower tick, with
no extra camera, planner, network, or robot-state query.

If neither corrected endpoint can be planned while the key remains held,
`corrected_hold_recovery.py` reads this attempt's executed XY, transfer and
lift archives, checks their reversed route with the existing planner, then
uses the same Franka follower to return and open the hand. A fresh clear-view
key capture and the existing reset/repose path restore the original tabletop
pose and location.

The vendored cuRobo `world_mesh.py` contains three unconditional tensor
debug prints. Tensor formatting aborts CUDA graph capture during planner
warmup. The ZeroDex integration shadows `print` only in that imported module
for its one-session process and restores it on close; the shared cuRobo source
remains unchanged. A 5 mm `--plan-only` run then reached
`sampled_planning_pass` with candidate `table/0/20096` on 2026-10-28.

The measured earlier 10 mm live run spent 26.58 s in first key
capture/refinement, 19.20 s in first planner-world setup (partly overlapped),
and 5.27 s loading Qwen. Persistent capture4 perception, local Qwen batching,
Qwen preload and fixed-world planner prewarm are already active. The four-view
socket mask diagnostic for the current 5 mm fixture is in
`runs/socket_probe_gap5_1793181018289/`; it is camera-only and does not certify
a robot path or final insertion. Use the per-step timing spans before changing
the model placement or camera count; the current socket-only scene cannot
measure key planning or same-episode motion latency.

A separate full FoundPose diagnostic is saved under
`runs/socket_foundpose_gap5_1793181018289/`. In that capture, three views
returned socket poses and the board-constrained fit had mean body IoU
0.956 and 1.35 mm maximum pairwise centre disagreement. Camera `25305462`
returned no mask in that one capture; the prior mask-only capture did contain
its socket mask. This is observation variability, not a new runtime rejection
rule. Neither diagnostic freezes a 5 mm robot-session socket calibration;
the live session must measure its own socket after the fixture change.

For the same-episode XY loop, a fresh preinsert capture is still written as
lossless evidence. The estimator now reads the already captured in-memory
pixels for that same request, avoiding a second PNG read/hash and repeated
undistortion of the original images on every held shift. Saved-scene replay
still verifies and reads the PNGs. Each observation records `frame_source`
so timings can distinguish the two paths.

## Same-episode XY alignment and the 5 mm socket

At the 2026-10-27 fixture change, the board held a **5 mm radial-gap cylinder
socket** without a key. The earlier 10 mm socket pose belonged to a different
fixture state, so that first 5 mm session required a fresh socket capture.
The 5 mm socket was measured again on 2026-10-30; follow the current restart
instructions at the top of this page to reuse that later evidence while the
fixture has not moved. The launcher defaults to `PRECISION_GAP_MM=5`; set the
gap explicitly when another socket replaces it. `--check` is file-only and
reports 114 eligible straight-mount candidates for this gap; it does not
confirm the physical socket pose.

The optional same-episode mode runs after the existing after-lift/preinsert
visual arrival check. It observes the saved, undistorted preinsert frames with
Qwen's native-pixel axis points or Qwen-box/SAM3 half-ellipse key-face points.
Calibrated views yield the key-face centre and an XY correction in the frozen
socket frame. A metric result from at least two cameras starts the held
correction. The controller follows a direct damped-Jacobian lateral
continuation of at most 10 mm between photographs, **without opening the
Inspire hand**, then captures new frames and repeats the same measurement.
The repeat has no default count cutoff.

For repeat photographs, the four in-memory undistorted frames enter the
Qwen/SAM3 estimator immediately while their four undistorted lossless PNGs
are persisted to the project NAS on one background capture-save worker.
The writer still performs the complete provenance/pixel check, and the loop
joins that exact write before accepting the observation or issuing the next
robot command. Every actual estimator input, hash and manifest is retained;
the distorted acquisition copy is disabled in the capture4 profile and can
be restored with `PRECISION_CHECKPOINT_RETAIN_ORIGINAL=1`. In the recorded
`20261030_185316_167127` run, 14 PNG batches took 11.27 s of wall time
(0.805 s/batch) while 11 same-trial estimator calls took 14.79 s
(1.345 s/call); the new ordering is intended to overlap these costs. The
actual saved-frame latency reduction must be measured on the next physical
episode. `evidence.pending_capture_write_wait` reports only the unhidden
writer tail.

When the measured lateral error is at or below the configured tolerance, the
runner rebuilds the held-key target using that visual XY residual and the
current measured Franka wrist. It plans a new Jacobian socket-axis stroke and
audits the sampled key/hand geometry before the existing 20 mm insertion,
release, clear-view snapshot, and VLM result. The visual XY measurement does
not independently determine key tilt or prove physical insertion depth.
If the first observation has no multiview metric estimate, the original
verified nominal path remains available. After any held shift, a new metric
estimate is preferred. If the new snapshot is inconclusive, the runner
propagates the last metric key-face position using the wrist displacement
reconstructed from post-motion Franka joint feedback. It records that the
residual is predicted, then continues the
same loop. It never treats a one-view planar estimate as a new measurement;
that route produced a false 35.7 mm correction in a physically inserted
10 mm episode.

The SAM half-ellipse path also records a symmetry-reduced partial-cylinder
fit beside the endpoint estimate. For every usable calibrated view it combines
the visible distal-face centre with the projected shaft direction and robustly
fits `(x, y, tilt_x, tilt_y)` in image space. Cylinder yaw is deliberately
absent because it is not observable and does not change insertion geometry.
The default live controller still keeps this diagnostic and follows the
endpoint/measurement-motion route above. An offline replay of 12 physical attempts
found a valid multi-view shape fit in six. The two human-labelled successes
ended with 1.32/5.87 mm XY norms and 0.73/3.27 degree tilts; the two labelled
failures with valid fits ended at 34.46/44.27 mm and 54.94/33.93 degrees. Two
unfinished attempts lay between them. This is promising but too small and too
partially observable to replace the controller. The immutable review is at
`/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/partial_shape_alignment_20261102/all_attempts.json`.
The appropriate next control experiment is a selectable shape-first estimator
that falls back to the existing endpoint/temporal path when fewer than two
views expose usable shaft geometry; lack of a shape fit must not become a new
task failure condition. That path is implemented as
`PRECISION_SAME_TRIAL_ALIGNMENT_SOURCE=partial_shape`; the commissioned
default remains `endpoint` until a controlled physical A/B run is recorded.
Every observation stores `alignment_selection`, including the preserved
endpoint result and whether the shape fit or fallback drove the motion. Live
promotion additionally requires a full-rank four-parameter image Jacobian and
uses the existing stage-policy `alignment_limits.max_axis_tilt_deg` as the
commissioned model range. A fit outside that range falls back rather than
stopping the trial; the original diagnostic fit remains saved for review.
View acquisition follows the requested estimator rather than one global
camera count. The endpoint controller stops SAM processing at the first
session-ranked two-view metric quorum. The explicit partial-shape profile
adds the next ranked socket-pose inlier until it obtains an observable
four-parameter shape fit or exhausts the available views; if that never
happens, the already computed endpoint/temporal result remains the controller
input. Qwen boxes for the available local views are still decoded in one GPU
batch, so adding a view costs another SAM ROI pass rather than another Qwen
model pass.
The 2026-11-02 replay selected partial shape for 14 of 57 observations,
reported unavailable geometry for 39, and kept four 33.9--55.3 degree
occlusion fits diagnostic-only. Its machine-readable report is
`/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/partial_shape_alignment_20261102/all_attempts_live_selection_v2.json`.

ZeroDex runs now enable the same-episode XY loop by default with a 2.5 mm
centering target. This is a pre-insertion correction target, not the final
insertion-success label. Set `PRECISION_SAME_TRIAL_XY_TOLERANCE_MM=''` to run
the earlier open-loop baseline, or set another value for a different target.
If the pre-insertion hold cannot yield a metric XY point from the available
session-ranked views, the ZeroDex
profile continues toward the existing nominal insertion target by default.
Set `PRECISION_SAME_TRIAL_OBSERVATION_RAISE_MM=40` to opt into a temporary
raise along the measured socket axis, recapture and another estimator call.
The key then returns to the original pre-insertion height before insertion
is replanned from the measured wrist state. The extra move is conditional on
the first photograph lacking a metric point. The commanded and measured axis
increments are recorded under `same_trial_xy/shifts/` and the observation
reports record their nominal raised height. The four archived 5 mm attempts
passed offline cuRobo rise-and-return planning and sampled held-key collision
checks at both 20 and 40 mm; no raised live photograph or physical correction
has yet validated improved key visibility. In the saved 5 and 10 mm poses, a
40 mm straight raise still leaves the downward-facing key end behind its
face plane in all four calibrated cameras. This is why the unvalidated extra
move is disabled in the default profile.
If a raised capture still cannot identify a metric key end, the optional
`PRECISION_SAME_TRIAL_OBSERVATION_LATERAL_MM=30` mode ranks eight temporary
socket-frame XY viewpoints by calibrated projected separation of the held
key tip from the socket rim and the camera pair's triangulation angle. It
tries planned directions in score order, captures the key away
from the white socket, returns by the **measured** lateral displacement, and
then continues the ordinary same-trial correction or nominal insertion. The
temporary viewpoint is not counted as an XY correction. It is disabled by
default because no real photograph at the offset viewpoint has been taken.
Five archived 5/10 mm held states passed 20 read-only raise/lateral/return/
20 mm insertion plans for four tested directions, but that does not prove
new key pixels will be identified. The test option adds two robot motions,
one capture and one Qwen/SAM pass only when both prior views lack a metric
point. The selected offset and measured return are stored under
`same_trial_xy/shifts/`; the ranked camera-pair scores are saved with the
raised-view observation. A metric result is propagated through the measured
return without an immediate redundant Qwen/SAM3 pass. See
`EPISODE_CONSISTENCY_20261029.md` for evidence.
If the first temporary view still has no metric key point, the loop returns
to the raised hold and tries the next ranked, planned view. It does not
repeat Qwen/SAM3 on the unchanged returned image. A successful metric view
stops this viewpoint search; if none of the available directions yields a
metric point, the existing nominal insertion route remains available. This
search runs only when the lateral observation option is explicitly enabled.
When a raised-view XY correction fits in one 10 mm step, the live loop plans
the XY correction and return to the original height in one held-key motion.
It uses the existing cuRobo and sampled collision audit; if that combined
plan is unavailable, it tries the former horizontal correction and later
height return. The correction still ends with a new four-view snapshot and
20 mm axial replan. Saved-state replay with synthetic ±8 mm errors passed
12/12 combined motion/axial planning cases across three 5/10 mm episodes;
this is not a physical correction result.
An optional cylinder observation rotation is available when the initial and
raised captures both lack a multiview key-end point. Set
`PRECISION_SAME_TRIAL_OBSERVATION_YAW_DEG=60` to try a 60° turn about the
nominal held-key axis, recapture, and then return to the pre-insertion height.
The default is `0` because no physical rotated-view image has yet shown that
this improves the key-end estimate. The turn uses the measured wrist state and
the current session socket axis; a planned trajectory is checked against the
frozen world before execution. A missing turn plan leaves the ordinary
pre-insertion route available. In two archived 5 mm `20195` states and one
10 mm `20267` state, the full 40 mm raise → 60° turn → return → 20 mm
descent planned and passed the sampled held-key/world check. The 10 mm
state could not plan 90° or 150° turns after the raise. Camera visibility
at 60° remains untested. These
are read-only replays, not physical outcomes; choose the observation action
from new image evidence instead of assuming one angle works for every grasp.
Start with the socket alone on the calibrated table surface; the launcher prompts for key
placement after socket measurement:

```bash
cd /home/hyunsu/autodex-code
export PRECISION_GAP_MM=5
export PRECISION_XY_ESTIMATOR=sam_half_ellipse
export PRECISION_SAME_TRIAL_OBSERVATION_RAISE_MM=40
unset PRECISION_REUSE_SESSION_EVIDENCE
bash demo/precision-insertion/run_zerodex_capture4.sh --check
# With capture4, Franka and the selected end effector ready, socket alone on the table:
bash demo/precision-insertion/run_zerodex_capture4.sh --run
```

`--run` moves the robot after session startup. The `--check` command is
read-only preparation. Same-episode records
are under each attempt's `same_trial_xy/observations` and
`same_trial_xy/shifts`; the final stroke is under
`guarded_axial_handoffs`. In the first two live 5 mm trials after enabling
this loop (`attempt_c6141471138e4e18843c41ed565f7615` with `vlm`, then
`attempt_dc5958a92bce4d709fb43eef1279adf9` with `sam_half_ellipse`),
the pre-insertion observation ran but no held XY shift executed. The first
trial had only one parsed point, visibly on the socket rim; the other two
VLM coordinates were outside their input crops. The second trial found
three mask-based image points, but they did not form a consistent multiview
tip. Both continued on the nominal insertion path. These trials verify the
measurement callback runs, not the held-shift motion or convergence. The
final clear-view photographs show the key outside the socket in both trials,
despite their `inside_socket` Qwen labels; treat those recorded labels as
false positives when analyzing this data.

The latest six-episode saved-frame result, including the v5 A/B final label
and the pre-insertion socket-versus-key box audit, is in
[SAVED_ZERODEX_VISION_REVIEW_20261029.md](SAVED_ZERODEX_VISION_REVIEW_20261029.md).
The earlier 2026-10-29 saved-frame review of four released-key episodes, the
session-dependent VLM crops, and the revised final-only socket classifier
are documented in [VLM_LABEL_REVIEW_20261029.md](VLM_LABEL_REVIEW_20261029.md).
The initial and final raw captures remain paired in the saved checkpoint;
only the final socket crop is sent to Qwen for this specific label.
The after-lift/preinsert coarse VLM pair now receives crops around the
measured fingertip region and the session-projected socket, with the exact
ROIs saved for replay. The full raw frames remain the evidence source. A
saved-frame negative diagnostic found that Qwen's coarse-pair prompt can
answer `coarse_match` even for an empty hand; use the stage as a coarse
observation and inspect per-camera responses when collecting transfer losses.

The current capture4 lift classifier uses the 650-pixel measured-hand crop,
the concise single-image question, and a two-camera consensus. Two or more
independent `YES` replies mean `held`; one means `unobservable`; none means
`miss`. It does not run the historical fingertip retry, whose small crop could
mistake an empty fingertip gap, checkerboard, or white robot shell for the key.
An exact production-path replay on the 15 saved human-labelled lift cases
found 12/13 held keys and produced no false `held` result on the two saved
misses. One true held case remained a visual miss. This is in-sample replay
evidence, not live accuracy or a new execution gate; manual mode continues to
store the VLM result while the human label controls execution. Full v3/v4/v5
results and frozen inputs are under
`/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/lift_v5_replay_20261102/`.
New evaluations should use the maintained
`demo/precision-insertion/replay_saved_lift_vlm.py`; its `--verify-only` mode
hash-verifies the complete saved dataset without loading a model, and its
ordinary mode replays the current runtime-configured local or distributed
backend without opening cameras or robot services.

The other checkpoint label evidence is smaller. The saved pre-insertion set
contains 12 human-positive transfers and the VLM marked all 12 positive, but
there is no saved human-negative transfer in that set, so it does not measure
failure discrimination. The current final socket-crop v5 classifier agrees
with all six saved human insertion labels (two positive and four negative).
These are small, in-sample audits. Manual mode therefore remains the data
collection default and stores the VLM result beside, rather than in place of,
the human label.

System-specific runtime defaults are in the ZeroDex machine profile and can be
overridden without editing the shared AutoDex executor:
`PRECISION_STAGE_ROOT`, `PRECISION_PLANNER_PY`, `PRECISION_SAM_PYTHON`,
`PRECISION_SAM_CHECKPOINT`, and `CUDA_HOME`. The namespaced capture4 manager
accepts `PRECISION_CAPTURE4_SSH_HOST`, `PRECISION_CAPTURE4_SSH_PORT`,
`PRECISION_CAPTURE4_HOME`, and `PRECISION_CAPTURE4_ADAPTER_DIR`. The ZeroDex
Franka integration accepts `PRECISION_ZERODEX_FR3_FCI_IP` and
`PRECISION_ZERODEX_DAEMON_HOST` while comparing against the measured
clear-view record. The current ZeroDex profile requires the verified local
SAM3 checkpoint and Qwen cache. Their persistent workers load each model once
per session, and model startup never reads NAS.

The same-trial loop records `trial.same_trial_xy_measure`, per-view
`vlm.infer`/`sam3.roi_infer`, `trial.same_trial_xy_motion`, the fresh
`trial.preinsert_capture`, and `trial.same_trial_axial_replan` in the existing
timing profile. The prior 10 mm live attempt spent 26.58 s capturing/refining
the initial key, 19.20 s warming the first planner world (partly overlapped),
and 5.27 s loading Qwen. These are the measured startup priorities. No
same-trial timing or 5 mm physical latency has been measured yet; use the
new per-step spans before moving SAM3 work to capture4 or changing the
three-view measurement policy.

In the latest two saved 5 mm inserted attempts, the final axial replan's
sampled geometry audit spent about 2.6–3.1 s computing exact mesh-pair
minimum distances that the corrected handoff does not consume. Its
collision-only form took about 0.18–0.19 s on the same archived paths and
returned the same clear result and modeled endpoint. The corrected handoff
now uses this form; nominal and post-lift audits keep exact distances. A
separate `label.manual_review_wait` timing span now accounts for time spent
waiting on the operator inside each label stage. The offline replay and its
limits are documented in `EPISODE_CONSISTENCY_20261029.md`; neither change
has yet been timed in a new physical episode.

This profile lives on branch `feat/zerodex-precision-insertion`. The stock
AutoDex entry points (`run_auto.py`, `run_pipeline.py`, and `scene_cfg.py`)
and camera/robot profile are not changed. The branch still has the four
explicit low-level adapter surfaces listed in [PLAN.md](PLAN.md): optional
socket mask-only initialization, an explicit planner URDF, board-9 tabletop
measurement, and the parameterized FR3 executor with its three small stream
helpers. All task policy and the ZeroDex state machine remain under this
demo. The local kds-Z790 PC runs session orchestration, Qwen VLM and planning.
Capture4 (`147.46.219.136`, SSH port `77`) provides four cameras and a
persistent SAM3/FoundPose process. Its existing ParaDex checkout, global
`system/current` configuration, calibration and Python environments are
**not edited**.
For the robot-free replay of previously lit four-camera socket/key photographs,
see [SAVED_CAPTURE4_SCENE_20261028.md](SAVED_CAPTURE4_SCENE_20261028.md).

The capture-side adapter is copied only to
`/home/capture4/precision_insertion_capture4_20261027`. It starts three
processes (camera, snapshot, precision perception) on the established ports.
`start` returns only after their eight required sockets are listening, so the
following capture command does not race the perception model's startup.
The namespaced precision process uses its existing cached SAM3 checkpoint
offline, avoiding Hugging Face HEAD requests on each cold start; a direct
offline model-load test passed on capture4. This does not change the shared
camera or snapshot processes.
Use `manage_zerodex_capture4_services.py stop` when a camera-only session
finishes; it checks its PID files before signaling those processes. Do not
start the adapter if another experiment owns the cameras.

## Local profile and assets

- Profile: `/mnt/paradex2/hyunsu/precision_insertion/runtime/active_shared_data/AutoDex/precision_insertion/zerodex_capture4`
- Launch: `launch.json` (current 5 mm socket, board 9, one fixed socket
  capture, four cameras). `launch_gap20_saved_replay.json` preserves the old
  20 mm scene for its recorded-image replay.
- Runtime: `franka_runtime.json` (local Qwen and planning)
- Measured ZeroDex clear view: `clear_view_arm_q.json` beside the runtime file;
  loaded only by the ZeroDex integration factory, never by stock AutoDex
- Straight-mount cylinder catalogs: `recipient_gap{1,3,5,10,15,20}_endpoint_catalog_straight.json`
  On 2026-11-02, hardware-free `--check` passed for all six gaps with 126
  catalogued candidates each; eligible counts were respectively
  `111, 111, 114, 114, 113, 111`, and both cylinder tabletop stems were
  represented. The generic all-mode asset auditor additionally asks for a
  FoundPose representation of every socket and reports that file absent for
  gaps 1, 3, 10, 15 and 20. This is not an active-route input:
  `board_constrained_body` measures the fixed socket from calibrated board
  geometry and its body/silhouette assets. A future switch to FoundPose-based
  socket localization would require those five representations; the current
  launcher does not silently claim that alternate mode is ready.
- Franka/Inspire mount: `autodex/planner/src/curobo/content/assets/robot/fr3_inspire_description/fr3_inspire.urdf`
- Qwen weights: the authoritative copy is
  `/mnt/paradex2/hyunsu/precision_insertion/runtime/active_shared_data/AutoDex/models/Qwen3-VL-2B-Instruct`.
  The ZeroDex profile prefers the byte-identical repeated-use cache at
  `~/precision_insertion_project/cache/models/Qwen3-VL-2B-Instruct` through
  `PRECISION_VLM_MODEL_ID`, avoiding a 4 GB NAS model read on each process
  start. `--check` reports the effective model directory but does not load it.
- SAM3 for main-PC XY masks: the machine profile resolves
  `PRECISION_SAM_CHECKPOINT` to the verified local cache
  `~/precision_insertion_project/cache/models/sam3.pt` when present, or to
  `/mnt/paradex2/hyunsu/precision_insertion/assets/shared_data/AutoDex/weights/sam3/sam3.pt`.
  Both copies are project-owned and have the same manifest SHA-256; the old
  shared NAS AutoDex tree is not used.
- Local silhouette renderer: `nvdiffrast v0.3.3` and FoundationPose imports
  in `/home/hyunsu/.venvs/precision-vlm`. The ZeroDex launcher exports the
  existing CUDA 12.1 toolkit and PyTorch-bundled header paths for first-use
  RTX 3090 JIT compilation. `--check` is file-only; the saved-view GPU replay
  below tests this renderer without a robot.
- Local Qwen batches the four selected classification-camera pairs on one
  GPU. Prompts, replies and votes remain per camera. Metric key-point
  grounding still uses its separate native-pixel path.
- The ZeroDex launcher sets `PRECISION_PRELOAD_VLM=1`: after the cuRobo
  planner core is constructed, local Qwen starts loading in a background
  thread while the arm moves to clear view and the fixed socket is captured.
  Handler assembly joins that one model-load future; it never loads a second
  copy. The already parsed launch supplies its camera image size, so this
  overlap does not re-read calibration or change the original pixel geometry.
  The AutoDex launcher has no preload default. Set
  `PRECISION_PRELOAD_VLM=0` to compare the original serial startup. The
  2026-10-22 AutoDex episode recorded 3.924 s for Qwen load and 5.687 s for
  clear-view motion; this is an overlap opportunity, **not** a measured
  ZeroDex live-session saving.
- For `sam_half_ellipse`, the main-PC SAM3 ROI worker now begins loading in
  the background while the camera session and key perception proceed. Its
  checkpoint and Python path are still checked before the FR3 core opens;
  candidate planning overlaps that load; pickup joins the worker before
  robot motion, only if it is still loading. This keeps a load error from
  appearing after the key has been grasped.
  `--plan-only`
  skips this worker because it never reaches pre-insertion XY. The saved
  `20261028_233043_399147` trace loaded SAM3 serially for 23.71 s before
  opening the FR3 core. Inspect `startup.sam3_roi_model_load_join` in the
  next live timing summary to measure the remaining critical-path wait.
  The current asynchronous worker was checked separately without hardware:
  thread submission returned in 0.003 s while SAM3 became ready in 8.76 s.
  Reproducer and result are together in
  `/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/probe_sam_submit_20261029.{py,json}`.
  An offline main-PC GPU load of SAM3 and Qwen in parallel took 9.38 s wall
  (9.38 s SAM3, 5.15 s Qwen; warm local/NAS caches); its record is
  `/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/sam_qwen_concurrent_load_20261029.json`.
  A separate offline stress test initialized SAM3, Qwen and the 5 mm cuRobo
  world concurrently. All three became resident without an out-of-memory
  error: 25.12 s wall, 14,441 MiB total GPU memory used at completion.
  Reproducer and result:
  `/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/probe_concurrent_models_20261029.{py,json}`.
  Startup overlap with the actual camera session has not yet been measured
  live.
- The capture4 profile uses
  `~/precision_insertion_project/cache/models/sam3.pt` when present and the
  canonical NAS project copy otherwise. On kds-Z790, the local 3.45 GB copy
  was made from
  `/mnt/paradex2/hyunsu/precision_insertion/assets/shared_data/AutoDex/weights/sam3/sam3.pt`;
  both SHA256 values were
  `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`.
  The runtime performs no extra full-file hash pass. The local copy avoids
  NAS reads at model startup; its actual effect on warm Qwen/SAM/cuRobo
  startup latency still needs a measured run.
- A prior 5 mm capture4 launcher preferred `table/0/208` on
  the first upright-key capture. In the saved `9542c1bd` scene this candidate
  passed the unchanged v8 pickup, held-path, socket-opening, and sampled
  20 mm insertion preflight. Its nominal hand/socket clearance is 20.9 mm,
  versus 8.0 mm for the previously preferred `table/0/20096`. Its archived
  MuJoCo end-gravity key-in-hand center displacement is 5.5 mm; no comparable
  achieved-pose diagnostic was supplied for `20096`. This is only a planning
  order hint, not a new candidate rejection or physical-success claim.
  Fresh-scene planning still checks the chosen candidate and falls through
  to the remaining eligible grasps if it fails. `208` has not been physically
  grasped in this rig. The saved-scene replay and its source script are in
  `/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/attempt_9542c1bd6c174baa9cc8a7f5b3a03211/preflight_candidate_208.json`.
  The matching `candidate_priority_review_20261029.json` lists the 108
  eligible upright candidates and distinguishes the 11 with archived
  post-squeeze fidelity measurements from those without one.
  Candidate preferences are no longer embedded in the launcher. Use an
  experiment profile or set `PRECISION_INITIAL_CANDIDATE=table/0/208` to
  reproduce the older planned priority. With no setting, catalog order is
  used.
  `PRECISION_EXCLUDED_CANDIDATES=` explicitly clears the default exclusion
  of `table/0/20096` for a controlled comparison.
- The ZeroDex launcher sets `PRECISION_PREWARM_FIXED_WORLD=1` for both newly
  placed and already placed keys. The planner initializes a **provisional**
  table/socket cuRobo world in a background thread. For the current
  `board_constrained_body` socket route, the one-time key-renderer allocation
  finishes first, then cuRobo graph capture overlaps capture4 stream startup,
  socket capture, and board/body fitting. This route does not invoke the local
  CUDA silhouette renderer while measuring the socket. Silhouette-based
  socket modes retain the earlier serialize-before-render ordering because
  they use that same CUDA context during measurement.
  The provisional world is used only to initialize cuRobo; it is never used
  for a motion plan. Startup joins it after the socket ledger opens and before
  local Qwen construction, avoiding simultaneous weight allocation during
  CUDA graph capture. Once the measured session world exists, the same worker
  replaces the provisional poses with the measured table/socket poses. Key
  capture overlaps that measured-world update; candidate planning joins it,
  and later trials reuse the planner.
  An offline GPU probe initialized the provisional world in 23.68 s and
  updated it to the saved measured world in 0.014 s. Its record is
  `/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/probe_early_curobo_warmup_20261029.json`.
  The 2026-10-28 live
  attempt spent 21.97 s in the first v8 pickup's cuRobo world setup while
  the camera request took 2.26 s. The net live saving still needs measurement
  because SAM3, Qwen and cuRobo share the main RTX 3090. Compare
  `startup.planner_provisional_world_warmup`,
  `startup.planner_fixed_world_warmup` and its `_wait` span in a later run. Set
  `PRECISION_PREWARM_FIXED_WORLD=0` for the former serial timing. No grasp,
  collision, or task-success criterion changes. `--check` and `--camera-only`
  do not perform this live planner warmup.
  When `--reuse-session` supplies an already measured socket world, the
  provisional world is now omitted altogether.  The measured-world warmup
  starts after handler construction and joins only at the existing fresh-key
  capture-to-planning boundary, so key perception can hide that one-time
  initialization.  A 2026-11-02 reused-session trace had paid a 13.26 s
  provisional-world wait before Qwen construction; this change removes the
  redundant work but still needs a fresh live timing measurement.
- In the two archived, human-confirmed 5 mm insertions, the provisional
  cuRobo warmup occupied pipeline seconds 6.93–32.79 and 3.12–32.63.
  The fixed-world wait occupied 11.90–32.80 and 11.60–32.64, respectively;
  the actual measured-world update was 0.014 s in each run. Therefore the
  ~21 s wait is the **remaining time of the first warmup overlapping key
  capture**, not a second ~21 s world initialization. The catalog selection
  span after this join was below the recorded millisecond resolution. The
  current live catalog path validates its session identity and hashes one
  small URDF at opening; it does not rescan all candidate files on each
  trial. These historical traces predate the current board/body scheduling
  above, so they cannot measure its net saving. Compare new live critical-path
  timestamps when the rig runs; the change adds no criterion or fallback.
- Two human-confirmed 5 mm insertions on 2026-10-29 showed initial clear-view
  durations of 4.49 s and 0.55 s. Their provisional cuRobo initialization
  took 25.86 s and 29.51 s and previously started only after clear-view.
  That earlier revision began the independent worker before the stock
  free-space `home(clear_view=True)` and could overlap at most those
  4.49 s/0.55 s portions. The current board/body route instead overlaps the
  worker with socket capture after renderer allocation; its actual end-to-end
  saving has not yet been measured on the robot. The initial home still
  finishes before any camera exposure. This is a startup scheduling change,
  with no new label, grasp, or collision criterion.
- A separate offline concurrent-load probe on this RTX 3090 initialized the
  exact 5 mm provisional table/socket world and local Qwen3-VL-2B in parallel:
  cuRobo took 24.72 s, Qwen took 4.73 s, combined wall time was 24.72 s, and
  PyTorch reserved 9.24 GiB after both were resident. It opened no robot or
  camera connection. This supports overlapping those two initializations on
  this PC; it does not include SAM3 or establish live end-to-end latency.
  Reproducer and JSON: `/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/probe_concurrent_qwen_curobo_20261029.{py,json}`.
- In the saved `20261028_233043_399147` live timing trace, the first
  `capture_fresh_key` action took 31.66 s. This included 2.57 s for camera/key
  capture, 11.31 s for candidate preflight, and a **17.62 s wait for the
  one-time fixed-world planner warmup**. The warmup itself ran from pipeline
  31.77 to 52.13 s while capture ran from 31.80 to 34.37 s. Thus the full
  31.66 s is not key-perception latency; repeat attempts in the same process
  should not pay that warmup wait. The trace also recorded 7.91 s cumulative
  across 22 VLM calls and 7.44 s cumulative across 44 PNG writes; cumulative
  parallel times are not additional wall-clock time. Use the saved timing
  summary before changing image or planning work that is already overlapped.
  The six `evidence.png_batch_write` spans occupied 1.20 s of wall time;
  their 44 worker durations summed to 7.44 s because the four-camera writes
  ran concurrently. On 12 saved 2048×1536 frames, four-worker lossless PNG
  level 0 took 0.20 s to write and occupied 113 MB, versus 0.40 s and 48 MB
  at the current level 1 (warm median, local temporary disk). The smaller
  encoding remains the default because level 0 adds about 2.36× storage for
  a small fraction of this recorded episode's total time.
- The same saved trace spent 1.82, 1.84 and 1.90 s on exact minimum-distance
  diagnostics after three held XY shifts. The shift path still gets the
  existing sampled key/hand/socket collision screen, but now skips the
  subsequent exact all-pair minimum-distance report. Its shift record uses
  `precision_insertion_same_trial_xy_shift_v2` and explicitly names the
  distances from the collision screen. Nominal grasp and full held-path
  preflights retain their exact minimum-distance reports. The 5.56 s sum is
  historical work removed from this route, not a measured live speedup.
- The ZeroDex launcher sets `PRECISION_VISIBLE_GRIP_CAMERA_IDS` to the same
  four selected views. Its lift checkpoint uses measured Franka/Inspire FK,
  the straight-mount URDF and calibrated projections to crop the hand in each
  raw after-lift frame; four single-image YES/NO prompts share one GPU batch.
  The original AutoDex fixed two-camera crop and its saved report schema are
  unchanged. Saved capture4 held-key and missed-grasp examples are reviewed in
  [VLM_LABEL_REVIEW_20261029.md](VLM_LABEL_REVIEW_20261029.md).
- The live preinsert checkpoint now builds its raw VLM/geometry input from the
  just-captured undistorted arrays after writing the unchanged PNG evidence.
  It checks the live pixel hashes against the saved capture manifest. Offline
  replay still reads the PNGs. Decoding four archived 2048×1536 preinsert
  PNGs took 0.23 s median in a seven-run local microbenchmark, versus 0.019 s
  median to hash the four decoded arrays over nine runs. Avoiding that
  duplicate decode is a plausible per-transfer latency saving, not yet a
  measured live end-to-end gain. A focused test confirms both routes submit
  identical VLM image bytes and reject a changed live pixel.
- Same-frame full-resolution capture exchange: the existing SAM mask PUB message
  now also carries one lossless PNG of its source frame. The main PC writes it
  under local `zerodex_capture4/<capture_id>_request_<id>/images/`.

Fixed-socket board/body localization now compares each admitted SAM mask with
the CAD wall, base flange, and whole-body silhouettes. It backprojects at
the selected region's height rather than assuming every mask depicts the
wall. Per-view region choice, IoUs and board-XY disagreement are saved as
diagnostics; no additional acceptance threshold was introduced. The
2026-10-30 socket-only capture is now the current saved baseline while
the board, fixture and camera geometry remain unchanged; see the restart
instructions above.

The launch uses all four serials `26053248`, `25322639`, `25305462`,
`25322642`. Socket-only centre residuals remain localization diagnostics but
never select later camera inputs. Same-trial endpoint estimation and the
released-key final label receive every available checkpoint view. Each view's
actual key/socket observation is recorded, and calibrated multi-view geometry
decides which detected measurements agree. All four raw frames remain stored.
The crop follows the measured socket position; no VLM pixel rectangle is fixed
across sessions. `PRECISION_FINAL_VLM_CAMERA_IDS` remains available only for a
controlled explicit-subset experiment. `run_zerodex_capture4.sh --check`
reports the all-available or explicit policy without opening a camera or
loading a model. See [VLM_LABEL_REVIEW_20261029.md](VLM_LABEL_REVIEW_20261029.md)
for the earlier view-selection study.
Socket/key SAM3 perception still uses the four available views. Board 9 is
registered from this profile inside
the local Python process, not in ParaDex's global configuration. Capture4's
older camera server requires `camera_acquisition_mode: stream` in the launch
profile; the AutoDex profile still defaults to `acquire`.
`init_frame_transport: inline_png` is specific to this ZeroDex launch. The
unchanged AutoDex profile still uses `shared_png`. No extra capture4 port or
stock daemon edit is required. The PNG shares the mask's request ID, serial,
sensor frame ID and decoded-pixel SHA256; the main PC compares that identity
with the FoundPose payload before using the image. Raw capture files are
written on this PC, not through NAS, so the old 20–40 s NAS wait is removed
from this camera path. Camera-only measurements must still establish the new
end-to-end latency.
Normal per-trial key planning already uses a pose-only FoundPose request and
an overlapping initial VLM snapshot; it did not wait for the NAS source PNG.
This change mainly helps the session's socket capture and full-image QA or
recovery requests. It is not a measured 20–40 s saving on every trial.

`requirements-local-vlm.txt` does not install the renderer. A restored
project exports `PRECISION_NVDIFFRAST_SOURCE` to its archived, project-owned
`nvdiffrast v0.3.3` checkout; install a temporary copy into `precision-vlm`
without editing that source. The same environment needs the FoundationPose
imports, including Open3D, ruamel.yaml, transformations and scikit-learn.
The ZeroDex launcher sets the existing local CUDA toolkit/header paths for
the renderer's first-use JIT. The saved-view replay in the review document
checks the full local refinement path without opening cameras or the robot.

```bash
renderer_build=$(mktemp -d /tmp/precision-nvdiffrast.XXXXXX)
cp -a "$PRECISION_NVDIFFRAST_SOURCE" "$renderer_build/source"
/home/hyunsu/.venvs/precision-vlm/bin/python -m pip install \
  --no-build-isolation --no-deps "$renderer_build/source"
```

The current local `precision-vlm` environment already has this renderer and
the required Python imports; these commands are for rebuilding it. The NAS
project builder archives this source beside the AutoDex fork and ParaDex, so a
restored project never needs to read the older NAS path outside
`/mnt/paradex2/hyunsu/precision_insertion`.

The profile can be rebuilt with `prepare_zerodex_capture4.py --source-stage
<commissioned-stage> --calibration-dir <capture4-calibration> --c2r-npy
<valid-C2R.npy>`. Its defaults now resolve through
`PRECISION_NAS_PROJECT_ROOT` and `PRECISION_LOCAL_PROJECT_ROOT`; it no longer
falls back to the old `~/shared_data/AutoDex` tree. The generated controller
identity points to the same stage-owned `robot_deps` binary used by
`run_zerodex_franka_daemon.sh`. This copies/rebinds camera/runtime assets, but
deliberately does not copy the AutoDex right-angle mount catalogs. Screen each
socket gap with the ZeroDex straight-mount URDF; for example:

```bash
cd /home/hyunsu/autodex-code
source demo/precision-insertion/config/zerodex_capture4.env.sh
export PRECISION_FR3_INSPIRE_URDF="$PWD/autodex/planner/src/curobo/content/assets/robot/fr3_inspire_description/fr3_inspire.urdf"
export PYTHONPATH="$PWD:$PWD/demo/precision-insertion:$PWD/src"
/home/hyunsu/.venvs/precision-vlm/bin/python demo/precision-insertion/run_pipeline.py screen-catalog \
  --shared-root "$PRECISION_SHARED_ROOT" --mode cylinder --gap-mm 20 \
  --min-hand-clearance-mm 0 \
  --output "$PRECISION_STAGE_ROOT/recipient_gap20_endpoint_catalog_straight.json"
```

As of 2026-10-28, all six default `_straight.json` catalogs have been
rescanned against the expanded 126-candidate v8 pool; the per-gap upright
and side-down counts are in `SIDE_DOWN_CYLINDER_20261028.md`. The ZeroDex
launcher selects `_straight.json` by default. Static preflight
compares its screened mount-URDF hash to the actual local URDF once; the old
right-angle catalog is rejected without scanning every candidate. The six
previously copied right-angle catalogs are retained, not deleted, under
`zerodex_capture4/archive/autodex_right_angle_catalogs_20261027/`.

## Franka/Inspire execution route

`run_zerodex_capture4.sh --run` and `--plan-only` now select
`precision_insertion.zerodex_franka_integration:factory`. This thin wrapper
uses the unchanged AutoDex planner, Franka executor, measured-state reader,
contact-insertion and trial stages. It first reads the local process table
and requires exactly one ParaDex `franka_daemon` whose command line targets
the ZeroDex FR3 FCI address `172.16.1.11` on command/state ports 5555/5556.
It also checks that the daemon binary named in `franka_runtime.json` exists.
Only then does it set the **current Python process's** ParaDex Franka client
address to `127.0.0.1`; the previous value is restored on shutdown or
startup failure. Shared ParaDex `network.json`, capture4 programs and the
AutoDex launcher defaults are unchanged. No daemon is started by this script.

The FR3 and Inspire hand were connected on 2026-10-28. The AutoDex-PC
`franka_daemon` binary was restored into the local `zerodex_capture4/robot_deps`
tree without editing the shared ParaDex checkout, and its matching libfranka
0.18 runtime dependencies resolve locally. The configured daemon path is in
`franka_runtime.json`. The command route still needs a running daemon with
exclusive FCI ownership before either live mode. A
`--plan-only` session **still moves** the arm to clear view and observes the
key before planning; it is not an offline test. `--check` and `--camera-only`
remain robot-free. This route check prevents an AutoDex-PC daemon targeting
another robot from receiving ZeroDex commands; it adds no new grasp, pose,
insertion or VLM success threshold.

The read-only FCI route is `172.16.1.11 dev enp4s0 src 172.16.1.10`.
Before the kernel change, starting the daemon as an ordinary user failed
with `unable to set realtime
scheduling`, and starting it with `sudo` failed with `Running kernel does not
have realtime capabilities`. The operator installed Ubuntu 22.04's
`6.8.1-1061-realtime` HWE kernel; `/sys/kernel/realtime` now reads `1`.
NVIDIA 535.309.01 was built for that kernel with DKMS, and the host's
RTX 3090 was verified with `nvidia-smi`. On 2026-11-02 the modules were still
loaded after a later reboot but `/dev/nvidia*` had not been recreated, so
`nvidia-smi` could not open the driver. In that specific state the operator
must run `sudo /usr/sbin/ub-device-create` and recheck `nvidia-smi` before a
CUDA run. Do not silently change the daemon to
libfranka's `RealtimeConfig::kIgnore`; the RT kernel is now available.
Franka's [FCI real-time kernel instructions](https://frankarobotics.github.io/docs/doc/libfranka/docs/real_time_kernel.html)
recommend Ubuntu Pro's real-time kernel for Ubuntu 22.04. Canonical's
[enablement guide](https://documentation.ubuntu.com/pro-client/en/latest/howtoguides/enable_realtime_kernel/)
documents the 22.04 HWE RT kernel. The required host kernel and GPU driver
are now present. A post-reboot read-only FCI state sample succeeded, with all
seven joints still within 0.00004 rad of the recorded clear-view target.
The unchanged daemon subsequently reached ready state with RT permission,
and the measured clear-view command completed as recorded below. NVIDIA
support on PREEMPT_RT is not officially guaranteed by Franka even though
this build loaded and reported the GPU.

Operator-side RT setup used on this Ubuntu 22.04 host (Ubuntu Pro subscription is
needed for the HWE package; attach interactively and do not put its token in
the repository):

```bash
sudo apt update
sudo apt install ubuntu-pro-client
sudo pro attach
sudo pro enable realtime-kernel --access-only
sudo apt install linux-realtime-hwe-22.04
# Reboot at an operator-selected time, then:
uname -a
cat /sys/kernel/realtime  # expected: 1
nvidia-smi
```

The unchanged daemon can then be started from a dedicated terminal; leave it
open until the pipeline session finishes. The launcher only resolves the
profile-local NAS paths and execs that daemon:

```bash
cd /home/hyunsu/autodex-code
sudo bash demo/precision-insertion/run_zerodex_franka_daemon.sh
```

`bash demo/precision-insertion/run_zerodex_franka_daemon.sh --print` shows the
resolved command without connecting to the robot.

Wait for `[READY] Daemon ready, waiting for commands...`. The socket session
already captured with camera-only mode must be recaptured if the fixture has
moved during the reboot. Without a key on the board, do not start a pick or
insertion trial; the first motion check is only clear-view with the measured
joint target.

The existing
ZeroDex `realtime_vlm/run/components/robot_exec.py` uses a ROS2
`FrankaController`/JTC plus Inspire commands; it is not a drop-in replacement
for this demo's stock 50 Hz ParaDex follower and measured wrench/hand trace.

## Camera-only checks (robot and hand may remain off)

```bash
cd /home/hyunsu/autodex-code
source demo/precision-insertion/config/zerodex_capture4.env.sh
python3 demo/precision-insertion/manage_zerodex_capture4_services.py start
bash demo/precision-insertion/run_zerodex_capture4.sh --check
PYTHONPATH="$PWD:$PWD/demo/precision-insertion:$PWD/src" \
/home/hyunsu/.venvs/precision-vlm/bin/python \
  demo/precision-insertion/probe_zerodex_socket.py \
  --launch-config "$PRECISION_STAGE_ROOT/launch.json" \
  --evidence-dir "$PRECISION_DEV_ROOT/camera_only/socket_probe_NEW"
python3 demo/precision-insertion/manage_zerodex_capture4_services.py stop
```

If the board is unlit, measure only the new transport without relaxing board
pose criteria:

```bash
cd /home/hyunsu/autodex-code
source demo/precision-insertion/config/zerodex_capture4.env.sh
PYTHONPATH="$PWD:$PWD/demo/precision-insertion:$PWD/src" \
/home/hyunsu/.venvs/precision-vlm/bin/python \
  demo/precision-insertion/probe_zerodex_inline_frames.py \
  --launch-config "$PRECISION_STAGE_ROOT/launch.json" \
  --evidence-dir "$PRECISION_DEV_ROOT/camera_only/inline_probe_NEW" \
  --target key
```

Start the isolated services first, and stop them after the probe. This captures
four raw source frames but does not measure a board/object pose or authorize
robot motion.

The capture4 precision daemon uses `PRECISION_SAM3_BATCH=auto` by default:
source-PNG requests stay serial because that path was faster end to end;
normal pose-only key requests use a four-view SAM3 batch. To time the latter,
repeat the inline-frame probe with `--pose-only` and a new evidence directory.
It records four mask/pose messages but intentionally saves no source PNGs or
brightness measurements. To force serial SAM3 for a comparison, stop our
namespaced services and restart them with
`PRECISION_SAM3_BATCH=0 python3 demo/precision-insertion/manage_zerodex_capture4_services.py start`.
The flag affects only this namespace and does not change AutoDex's stock
camera daemon. Measured A/B timings and limits are in
`ZERODEX_CAPTURE4_REVIEW_20261027.md`.

If the original raw frames are underexposed, the capture4-specific camera
server can use an **explicit, temporary** exposure override without editing
capture4's shared ParaDex source or `system/current/camera.json`. Run only
when the four cameras are free and the shared-rig operator agrees to the
temporary camera setting:

```bash
python3 demo/precision-insertion/manage_zerodex_capture4_services.py start --exposure-us 20000
# Run the inline-frame probe above with a new evidence directory.
python3 demo/precision-insertion/manage_zerodex_capture4_services.py stop
```

Without `--exposure-us`, each camera retains its configured baseline. The
override applies only in our namespaced daemon process; it does not relax a
SAM, FoundPose, board or planning threshold. A running service must be
stopped before selecting a different exposure. A 20 ms test of the current
scene brightened the images but still returned zero key masks; see the review
document before choosing a longer-exposure default.

A fresh default-exposure four-view request on 2026-10-28 again returned zero
key-mask pixels in every view; grayscale p99 was 6, 8, 9 and 19/255. Its
evidence is in `zerodex_capture4/runs/inline_key_20261028_current_pipeline_audit_1/`.
Capture4 services were stopped after this probe. This image-input issue must
be resolved before interpreting any live lying-key planning result.

The probe saves original-frame SAM mask overlays, a four-view grid and
`report.json`; it saves board JPEGs even if ChArUco detection fails. It never
connects to Franka or Inspire. Use a new evidence
directory for each run. `run_zerodex_capture4.sh --check` is a static asset
preflight, not a camera or robot acceptance test. Its
`candidates_by_tabletop_pose` counts distinguish the 106 eligible upright
`000` grasps from the five eligible lying `001` grasps in the current gap-20
catalog. These are endpoint-screen results, not executable arm plans. The
ZeroDex profile tries pose-matched grasps for both upright `000` and lying
`001` first. A lying key enters reorientation only when its direct
current-scene plans are exhausted. Do **not** use `--run` while
the robot/hand are off.
The ZeroDex launcher accepts `--run` and `--plan-only` through its separate
integration factory, but the factory refuses to construct an executor unless
exactly one local ParaDex daemon targets the ZeroDex FR3 on the expected
ports. This paragraph originally described the uncommissioned 2026-10-27
setup. The RT daemon route and FCI were subsequently commissioned, and the
2026-10-29 episodes below reached physical insertion. A new `--run` or
`--plan-only` session still needs a running `[READY]` daemon and active FCI;
`--plan-only` moves the arm to clear view. This is target-routing correctness,
not a new grasp, perception or insertion acceptance threshold. `--check` and
`--camera-only` remain robot-free. `PRECISION_XY_UPDATE_WEIGHT` can set the
next-trial residual gain (default `1.0`); the launcher forwards it to
`run_live.py` instead of fixing the value in its command line.

To test a complete camera-only fixed-socket session with a lit board and the
key absent, start the isolated services, then run:

```bash
cd /home/hyunsu/autodex-code
source demo/precision-insertion/config/zerodex_capture4.env.sh
PYTHONPATH="$PWD:$PWD/demo/precision-insertion:$PWD/src" \
/home/hyunsu/.venvs/precision-vlm/bin/python demo/precision-insertion/run_pipeline.py start-session \
  --config "$PRECISION_STAGE_ROOT/launch.json" \
  --capture --init-port-mask 15006 --init-port-pose 15007 --init-port-cmd 16893
```

This CLI now starts/stops the capture stream and connects to the isolated
perception ports. It never opens the robot. Give each capture a new
`evidence_dir` in the launch file.

To check the **connected camera-only pipeline** rather than just independent
socket/key masks, leave the fixed socket on the lit board with the key absent,
start the isolated capture4 services, and run:

```bash
cd /home/hyunsu/autodex-code
python3 demo/precision-insertion/manage_zerodex_capture4_services.py start
bash demo/precision-insertion/run_zerodex_capture4.sh --camera-only
python3 demo/precision-insertion/manage_zerodex_capture4_services.py stop
```

The command prompts once before socket measurement and once after it to place
the key. It reuses the live board/socket session, key SAM3/FoundPose admission,
tabletop classification and matching screened catalog, and writes a unique
`zerodex_capture4/runs/camera_only_*/report.json`, `socket_evidence/`,
`key_capture/`, `ledger/` and a sibling `.timing/` directory. This is the
current 20 mm launch/catalog profile. The report includes
`direct_candidate_preflight_available` and `live_pose_route`. A lying key
with matching endpoint-screened grasps now enters current-scene candidate
planning first; if those plans fail, the existing tabletop reorientation
route remains available. These fields do not claim a passing arm plan.
Key admission is pose-only, as in the
live planning path: it does not wait for a second set of same-request PNGs.
For an upright cylindrical key, key admission compares the stock FoundPose
initial mesh IoU with a board-normal CAD-body fit to the **same** admitted SAM
masks. The higher-IoU hypothesis supplies the tabletop pose; a lying key can
still use the stock FoundPose/silhouette route. This adds no absolute IoU
cutoff. On the live 10 mm socket scene on 2026-10-28, only cameras `25305462`
and `26053248` segmented the white key; the board fit obtained mean body IoU
0.810 and robot-frame origin approximately `(0.692, 0.026, 0.063) m`.
The other two camera masks were empty. The 10 mm `--plan-only` run selected
`table/0/20267` and ended `planning_ready`; this is not physical success.
The dedicated capture4 init adapter also replaces a same-object mask-only
placeholder before a subsequent full FoundPose request. Without that fix the
daemon silently returned no pose for every view.
Use `probe_zerodex_inline_frames.py` above if raw key frames and masks are
needed for visual QA; do not compare its PNG-inclusive duration to the
pose-only trial capture. The camera-only command does **not** create a Franka
executor, plan a trajectory, move the robot, or validate a physical grasp or
insertion. If camera images are still nearly black, restore illumination
before using this command; an empty SAM mask cannot establish a key pose.
For repeated key-pose checks with the *same unmoved socket*, pass
`--reuse-session-evidence /absolute/previous/socket_evidence` after
`--camera-only`. The camera-only path applies the same saved-image,
calibration and board checks as live reuse, then skips board/socket capture;
the key can already be on the board. The default remains a fresh socket
measurement. A new output directory is generated even when this option is
present.

```bash
bash demo/precision-insertion/run_zerodex_capture4.sh --camera-only \
  --reuse-session-evidence /absolute/previous/socket_evidence \
  --key-already-placed
```

`--key-already-placed` skips only the operator placement prompt. It requires
verified fixed-socket evidence and does not skip key capture, pose admission,
or any planning filter. Without it, the prompt remains available for a key
that will be placed after camera startup.

For a chosen output directory, pass `--output-dir /absolute/new/path` after
`--camera-only`. Keep the capture4 services isolated; this launcher does not
alter the shared capture4 checkout.
`PRECISION_GAP_MM` selects both the matching straight-mount endpoint catalog
and the per-run launch mode for `--camera-only`, just as it does for `--check`
and the live modes. The original stage `launch.json` remains unchanged; the
camera-only run saves the effective `launch.json` beside its report.
Calling the service manager's `start` again while all namespaced ports are
already ready now reuses the running services with one readiness probe,
without repeating deployment. This reduces warm-start SSH/rsync overhead;
the effect on a complete episode has not been measured.

## Earlier 10 mm board/socket capture and FR3 pose, 2026-10-28

The physical socket in this earlier live setup was the **10 mm radial-gap**
variant. That record used `PRECISION_GAP_MM=10`; this selects its own endpoint catalog and
socket mesh. The historical ZeroDex `launch.json` used
`board_fit_camera_ids = [26053248, 25322639, 25322642]`. All four capture4
images are still acquired and available for socket/key perception. The subset
applies only to ChArUco triangulation: on the current board, camera
`25305462` made corner 8 reprojection about 4.0 px, whereas the other three
cameras fitted 41 corners with median reprojection 0.275 px and board rigid-fit
RMS 0.675 mm. No reprojection threshold was changed. The diagnostic source
frames are under `/tmp/precision_gap10_board_diag_20261028/`.
The current profile no longer encodes this serial-specific exclusion. It
passes all four views to the existing per-corner reprojection refit, then lets
the socket-only fit select a fresh per-capture centre-inlier set as documented
in the 2026-10-31 section.

The first integrated 10 mm `--plan-only` session froze the socket in
`zerodex_capture4/runs/live_charuco_board_gap10/session_evidence_20261028_135908_048797173_21840/`.
After placing the upright key, four-view SAM3/FoundPose and local silhouette
refinement completed. Its current-scene preflight selected `table/0/20232`:
pickup approach, measured-start lift, transfer and a sampled 20 mm axial
path passed. The saved report and trajectories are under
`AutoDex/experiment/precision-insertion/inspire/precision_key_cylinder_r15_h80/_pipeline_runs/20261028_135909_098315/trial_preflights/0000/`.
The plan-only result is `planning_ready`, not a physical insertion result.

The first live `--run` reused that frozen socket. A stale FR3/Inspire pair
immediately after the blocking clear-view command stopped the first start;
the feedback reader now reacquires within its existing sample-age interval.
The next run executed approach, pregrasp, grasp, squeeze and part of lift.
Two empty Inspire Modbus replies during lift caused the measured-motion
adapter to abort at 156/221 references. The controller trace is at
`.../_pipeline_runs/20261028_140538_313569/controller_traces/lift_295a405722414788b63c991e3f033c6f/controller_trace.json`.
The key remained upright on the board in the post-abort four-camera snapshot
`/tmp/precision_gap10_after_lift_abort_20261028/`. No transfer, insertion,
VLM outcome or next-episode XY update occurred. The measured-motion adapter
now tolerates a missing Modbus reply within its existing 0.5 s state-gap
limit, while continuing to read FR3 state; this fix is not yet confirmed in a
subsequent physical trial.

With the socket on board 9, the camera-only `start-session --capture` path
completed without moving the FR3 or Inspire. Evidence is under
`/home/hyunsu/shared_data/AutoDex/precision_insertion/zerodex_capture4/runs/session_evidence/`.
The four cameras triangulated 41/54 board corners (plane RMS 0.288 mm,
median reprojection 0.926 px). Socket SAM3 masks were nonempty in
`26053248` and `25322639`; their board-constrained body fits had IoU
0.941 and 0.948. The other two camera masks were empty and did not
contribute to socket localization. The two fitted socket centers differed
by 4.73 mm. These are diagnostics from one capture, not a repeatability test
or independently verified socket-pose accuracy. This earlier camera-only
session used the default 20 mm asset and must not be reused for the current
10 mm socket.

The operator-designated FR3 pose was recorded after the operator added a
robot-source-only UDP rule on `enp4s0`. A read-only libfranka probe is in
`read_fr3_state_once.cpp`; its local built binary is at
`zerodex_capture4/robot_deps/read_fr3_state_once`. Before that rule, TCP to
`172.16.1.11:1337` worked but `readOnce()` timed out on UDP. Afterward two
stationary reads agreed to within 0.000007 rad. The second seven-joint sample
is saved at `zerodex_capture4/clear_view_arm_q.json`. The ZeroDex factory
loads it before constructing AutoDex's executor/planner, updates the shared
in-process ndarray referenced by the clear-view/release/recovery code, and
restores the stock value when the session closes. It does not edit the stock
AutoDex clear-view constant or ParaDex calibration on disk. A
read-only Modbus check of Inspire `angleAct` returned
`[800, 802, 800, 800, 1000, 787]` in controller order. The stock pipeline's
`INSPIRE_INIT` means all raw angles near 1000 (fully open); this first sample
predates the actual clear-view/open-hand command documented below.

`--run` and `--plan-only` need the local ParaDex daemon and an explicit
motion opt-in. The daemon reached ready state after the RT kernel boot.
Initial
`home(clear_view=True)` will open Inspire and command the *measured* FR3
target, even if the arm is already near it. This is a command-capable action,
not what the earlier read-only pose probe or socket capture did. Keep the
board/socket fixed if reusing this one-capture calibration.

## Observed fixed socket, 2026-10-27

The socket is visible in all four raw camera views. One camera-only probe
segmented its cylindrical wall in three views; `25322642` returned an empty
SAM mask. The fitted body IoUs for `26053248`, `25322639`, `25305462` were
0.642, 0.584, 0.627 (mean 0.618). The original 0.800 body-IoU veto blocked
the session even though the socket was visibly segmented in three views.
For this ZeroDex board-constrained profile only, `minimum_socket_refined_iou`
is now `0.0`: IoU is retained as a diagnostic but does not veto the estimated
pose. The AutoDex/FoundPose modes retain their original threshold semantics.
The overlays are at
`/home/hyunsu/shared_data/AutoDex/precision_insertion/zerodex_capture4/runs/socket_probe_20261027_1/overlays_4view.jpg`.
This is a segmentation/body-fit finding, not evidence that the socket is
absent. With a standing key present, the former short socket prompt selected
the key in all four views. The refined prompt, `large hollow white
cylindrical socket with a wide flat circular base`, segmented the socket in
3/4 standing-key and 2/4 lying-key views. Zero IoU veto is **not** an object
identity guarantee. The fixed session should measure the socket with the key
absent, then add the key. The production key prompt is now `white plastic
cylindrical key`; it segmented the lying key in 4/4 lit views, but this was
SAM only at the time of that probe. The later read-only replay did obtain
FoundPose candidates in 4/4 views and passed the current local AutoDex
IoU/silhouette refinement on those saved masks; see
`ZERODEX_CAPTURE4_REVIEW_20261027.md`. This does not establish metric pose
truth or live robot readiness.

In the latest retry, all four board frames arrived in 0.46 s but ChArUco
found 0/54 corners. The saved views were effectively unlit: their 99th
percentile pixel intensities were 6–19/255. Raw frames are under
`runs/lying_key_foundpose_20261027_5/*_board.jpg`. No current lying-key
FoundPose or physical path is claimed.

The four-camera JPEG snapshot returned in about 0.5–0.8 s; remote SAM masks
were published in about 1.3–1.6 s after the request. Waiting for four
full-resolution same-frame PNGs through NAS took substantially longer and is
the recorded camera-only latency bottleneck. A later dark-scene inline
transport probe delivered four same-frame key images and masks locally in
2.172 s. It measured transport, not a successful key pose or full episode.

## 2026-10-28 RT robot bring-up and clear-view socket probe

The local daemon reached `[READY]` on the RT kernel, targeting
`172.16.1.11` with ZMQ command/state ports 5555/5556. The missing Franka
gripper is expected: this rig uses Inspire on Modbus TCP, not the stock
Franka gripper. The first stock `FrankaExecutor` startup exposed a local
dependency mismatch: ParaDex imports `pymodbus.client.ModbusTcpClient` while
the installed 2.5.3 package exposes it from `pymodbus.client.sync`. The
ZeroDex integration now installs that class alias **in its own Python
process** before stock executor construction; neither shared ParaDex code
nor capture4 files were edited.

With the operator-designated arm target, the stock `home(clear_view=True)`
completed. The arm's measured final max joint error was 0.000785 rad and the
Inspire measured raw angles were `[1000, 998, 1000, 998, 1000, 988]` versus
all-1000 open command. The result record is in
`zerodex_capture4/runs/clear_view_probe_20261028.json`. This proves the
clear-view arm and open-hand command path, not pickup or insertion.

After clear view, a fresh four-view socket SAM3 probe saved
`zerodex_capture4/runs/socket_probe_20261028_rt_clear_view/overlays_4view.jpg`.
Masks were nonempty in two views (`26053248`, `25322639`) with body IoU
0.940 and 0.946; the other two returned empty masks. Mean IoU among the two
contributing views was 0.943. This is a camera-only mask/body-fit probe, not
a new frozen socket pose or key trial. The camera-only full session still
needs the physical key after its socket phase. No physical insertion or task
success is claimed here.

## 2026-10-28 live pickup attempt and current hardware finding

The 10 mm-gap socket and upright key were measured in a frozen capture4
session. A live selected v8 grasp (`table/0/20232`) reached squeeze and then
completed the planned 10 cm lift. The key remained on the board in the saved
after-lift views. An offline replay of three before/after camera pairs with
the configured Qwen3-VL-2B backend returned `miss` in all three views. The
feedback sampler exited after a transient missing Inspire Modbus reply, so
the live attempt stopped before its VLM checkpoint. No pre-insertion,
insertion, XY correction, or next-episode correction was executed. The stock
planned missed-grasp reset returned the arm to clear view.

The commanded raw Inspire angles after squeeze were
`[899, 267, 512, 604, 32, 0]`; measured thumb-bending channel 4 was about
`995` rather than its commanded `32`, while the other bending channels
tracked their commands. A separate, unloaded thumb-bend command of `600`
also left its measured angle at `1000`; the command was then restored to
`1000`. This localizes the observed nonresponse to the thumb-bend channel. The
available measurements do **not** distinguish its connector/wiring, motor,
or driver. The external Modbus link communicates with the other channels.

A later read-only register check decoded `ERROR` and `STATUS` as six packed
bytes from **three** Modbus registers each, matching ParaDex's Inspire
controller. At the restored all-open target, every error byte was `0` and
every status byte was `2` (target reached). The earlier raw `514` values
were packed status bytes and must not be interpreted as an error code.
All six `FORCE_SET` values were `400`; thumb-bending `FORCE_ACT` was about
`386`, close to that limit. In a separate unloaded `1000 -> 900` thumb-only
probe, `ANGLE_ACT(4)` briefly reached `988` and then returned to `1000`
while `ANGLE_SET(4)` remained `900`; its status was `1` (grasping), not `3`
(force-stop). The target was restored to `1000`. This shows a transient
response and leaves the cause unresolved: the force threshold is a plausible
factor, but the expected force-stop status was not observed. It does not
prove a disconnected cable or a failed actuator.

With only thumb `FORCE_SET(4)` temporarily raised to `600`, the small
unloaded `1000 -> 900` command reached `ANGLE_ACT(4)=900` and the actuator
position changed from `240` to `357`; this proves the thumb actuator can
move and the command reaches it. The actual grasp target `32` still did not
track: it briefly reached `843` before returning to about `956` while the
target remained `32`. The angle and force settings were restored to `1000`
and `400`. Thus the `400` force limit contributes to small-command failure,
but raising it to `600` did not restore the full grasp motion. The remaining
possibilities include channel wiring/contact, motor/driver, force sensing or
mechanical loading; cable replacement is a useful next comparison. No
robot motion or insertion was attempted during these unloaded hand probes.

The ZeroDex FR3 robot config accepts an optional six-value
`hand_force_set_raw` array in little/ring/middle/index/thumb-bend/thumb-rotate
order. When absent, the stock ParaDex `400` per channel remains unchanged.
When present, the demo applies the specified values after stock Inspire
construction and before the trial. For example,
`[400, 400, 400, 400, 600, 400]` reproduces the small-command diagnostic;
it is **not** validated for the full grasp target. The current local
`zerodex_capture4/franka_runtime.json` intentionally has no override until
the cable comparison and no-load full-range behavior are resolved.

The integration now tolerates a missing hand-feedback sample and exposes a
sampler failure if one occurs. It reuses the candidate's offline 20 mm
hand/socket endpoint screen after squeeze; measured finger joints are used
for the lift/transfer planner, not treated as a measured key-in-hand pose.
These code changes do not make the missed physical grasp a success.

## 2026-10-28 live latency baseline

The two failed physical attempts retained structured timing records under
`_pipeline_runs/20261028_141454_188235.timing` and
`_pipeline_runs/20261028_142201_394786.timing`. Their full session spans
were 52.59 s and 93.22 s, respectively; these end at different failure
points and are **not** complete-episode latency measurements. Fresh key
FoundPose requests were 2.19 s and 2.37 s. The first cuRobo pickup plan was
27.55 s and 26.08 s. In the second run, preferred candidate `table/0/20620`
did not pass the transfer preflight, so planning tried 14 pickup candidates:
33.38 s total for pickup planning and 8.37 s for eight nominal insertion
plans. The physical pickup/squeeze segment was 8.39 s and 8.30 s; only the
second run reached the 5.61 s lift motion. Local Qwen load was 5.71 s and
5.19 s, partially overlapped with other startup work. A one-time 25.4 s
unattributed integration import/setup interval appeared in the second run;
its first-run counterpart was only about 0.04 s. It should be profiled
separately before treating it as a stable bottleneck. The first pickup plan
and repeated candidate planning dominate the observed critical path; the
four-camera key request is not the main delay in these two traces.
An isolated, robot-free import of `franka_integration` subsequently took
1.33 s, so the 25.4 s live interval is not yet reproducible as module import
time. New timing spans split integration module import from construction in
future runs. The saved second-run pickup report attributes 22.80 s of its
26.08 s first candidate plan to initial cuRobo world setup.

The 2026-10-30 run `20261030_181133_506159` provides a later two-attempt
breakdown. Its 349.96 s session includes 186.93 s of explicit human label
waiting, so that number is not autonomous pipeline latency. The main
non-motion costs were 20.82 s provisional cuRobo warmup, 11.67 s for twelve
pickup plans, 7.47 s for three FoundPose requests, and 32.10 s cumulative
worker time for 24 PNG writes. The latter corresponded to roughly 7.4 s wall
time per parallel batch and 10.84 s across three key evidence saves. The
inline source frame, registered-ROI diagnostic, and key evidence contained
the same full-resolution pixels. The runtime now stores the source once and
hard-links it into the later evidence bundles on the same NAS filesystem;
registered masks are likewise reused. This optimization adds no rejection
threshold. Its live wall-time improvement must be measured in the next run;
unit tests establish pixel/hash identity and inode reuse, not NAS throughput.

## Hand state after reconnecting the same cable

After the operator disconnected and reconnected the same Inspire cable,
Modbus TCP still answered at `192.168.11.210:6000`, but the read-only state
changed across **all six** channels: `ANGLE_SET=[65535]*6`,
`FORCE_SET=[2000]*6`, `STATUS=[7]*6`, and the voltage register returned
`65535`. The six error bytes were zero. The [manufacturer's RH56 register
table](https://static.generation-robots.com/media/rh56-series-user-manual.pdf)
assigns status `7` to actuator fault; the angle/force values are
outside the documented command ranges. The hand's indicator light was on,
which does not by itself establish actuator power or normal operation.
This is a new whole-hand state following reconnection, distinct from the
earlier thumb-only nonresponse. Do not infer that the cable, actuators, or
software caused it without a normal power/connector comparison.

One manufacturer force-calibration request (`register 1009 = 1`) was sent
while the hand was clear of objects. The pre-request read already showed
the abnormal all-channel state; the diagnostic script failed to check that
state before writing. No finger motion was observed during the following
ten seconds, and repeat read-only checks still showed the same abnormal
values. No further hand/arm motion commands were sent. This calibration
attempt must **not** be treated as completed or as evidence that the
original thumb-force offset was corrected.

The operator then verified the hand indicator was lit, checked the connector,
and performed a full hand power restart. A fresh **read-only** Modbus check
still returned `VLTAGE=65535`, `ANGLE_SET=[65535]*6`,
`FORCE_SET=[2000]*6`, and `STATUS=[7]*6`. The controller ID remained `1`
and TCP connected. This makes a transient restart state less likely, but
does not identify whether the connector, cable, supply or hand internals
are responsible. The demo must not resume finger calibration or pickup from
this current all-channel state.

## 2026-10-28 post-lift capture timing

The ZeroDex launcher waits 2.0 seconds after the measured lift completes
before requesting the `after_lift` camera snapshot. Set
`PRECISION_POST_LIFT_SETTLE_S` to change this interval; the AutoDex launcher
keeps its existing zero-delay behavior. The timing profile records the wait as
`trial.post_lift_settle` and the subsequent camera request as
`trial.after_lift_capture`. This observes whether the key remains held after
a short pause; it does not establish that the grasp will remain stable during
the later transfer or a blocking manual review.

## 2026-10-28 follow-up: hand restored, held transfer, release collision

The preceding all-channel reading was taken before a valid post-restart angle
command. Sending the ordinary all-open `ANGLE_SET=[1000]*6` changed all six
status bytes from `7` to `2`. The unloaded thumb-bend channel moved from
raw 1000 to 900 and back, then through 1000 to about 29 and back. This
establishes actuator response after reconnecting and restarting the same
hand; it does not isolate which connection caused the earlier fault.

The ZeroDex profile now uses `PRECISION_TABLETOP_POSE_ERROR_DEG=20` for
tabletop classification. This affects the ZeroDex launcher only; AutoDex
retains 10 degrees. The fresh upright-key observation had a raw axis error
of 10.84 degrees and was admitted as tabletop pose `000`. Its camera-only
record is `zerodex_capture4/runs/camera_only_20261028_150428_504892744_53121`.

With the fixed 10 mm radial-gap socket and candidate `table/0/20232`, live
attempt `attempt_7ea3e85e9a734c88b18065b34eca713d` completed pickup,
grasp, lift, and transfer to the pre-insertion hold. Qwen labeled grasp and
pre-insertion arrival positive. No guarded insertion command was sent.
`StockSocketRelease.prepare()` found that the opening fingers intersected
the fixed socket world at the nominal 20 mm endpoint. An independent
triangle-mesh sweep found the index-finger link intersects the rim for
approximately 10–30% of the opening motion, although the held and fully
open endpoints are each clear. The offline catalog checks the held endpoint
only, so it had correctly admitted this candidate under its stated scope.

The hand was opened at the pre-insertion hold, where the opening path was
clear. The key fell into the socket; its insertion depth was not measured
and this is not a successful controlled insertion. The arm was returned to
the saved clear-view joints along a 108-sample cuRobo checked path. A
subsequent read-only arm check found maximum joint error 0.0098 rad.
The one-shot tool `recover_released_preinsert.py` reproduces that planned
clear-view recovery when supplied the attempt, frozen calibration, trial
scene, and ZeroDex robot config. Its first post-motion hand read timed out,
but a separate read-only Modbus check subsequently found all six angle
targets at 1000, actual angles near 1000, status 2, and error 0. The tool
now retries that observed transient hand read before reporting completion.

Candidates `table/0/741`, `350`, `216`, `208`, `184`, `20268`, and `20313`
passed a nominal 20 mm opening sweep at sampled fractions 0, 0.1, 0.2,
0.3, 0.5, and 1.0. These are offline release-geometry checks, not full
Franka paths or physical successes. The next live trial should plan a
candidate with an opening path before moving the held key to the socket.

## 2026-10-28 saved-scene alternative after the release collision

`screen_release_opening_candidates.py` samples the *nominal* Inspire hand
opening at the centered 20 mm key pose using the straight ZeroDex mount URDF,
the exact socket mesh, and the same v8 candidate transform used at runtime.
It reports candidate order only; it does not add an acceptance threshold or
replace the live cuRobo release plan. Example:

```bash
PYTHONPATH="$PWD/demo/precision-insertion:$PWD" \
PRECISION_FR3_INSPIRE_URDF="$PWD/autodex/planner/src/curobo/content/assets/robot/fr3_inspire_description/fr3_inspire.urdf" \
/home/hyunsu/.venvs/precision-vlm/bin/python \
  demo/precision-insertion/screen_release_opening_candidates.py \
  --shared-root /home/hyunsu/shared_data \
  --catalog /home/hyunsu/shared_data/AutoDex/precision_insertion/zerodex_capture4/recipient_gap10_endpoint_catalog_straight.json \
  --gap-mm 10 --pose-stem 000 --candidate-id table/0/20267 \
  --output /home/hyunsu/shared_data/AutoDex/precision_insertion/zerodex_capture4/release_opening_candidate_20267_20261028.json
```

For the **saved** actual upright-key observation from the prior attempt,
`table/0/20267` passed the v8 pickup, transfer, and sampled 20 mm insertion
plan. Its 21-sampled hand-opening mesh sweep found no socket collision and
a nominal minimum mesh distance of 2.72 mm. The opening passed the stock
cuRobo rollout (11 samples). The reversed axial exit with an inserted-key
hypothesis also passed, as did a 119-sample cuRobo retract to this ZeroDex
rig's *measured* clear-view joints. These are offline plan checks; the key's
pose and the robot's start state must be measured again for a new trial.
Use `--initial-candidate table/0/20267` to request it first in the live
launcher; normal candidate planning still checks the fresh observation.
The launcher does not hard-code a gap-specific grasp: an experiment profile
or explicit `PRECISION_INITIAL_CANDIDATE` supplies it. This changes only
planning order unless `--fixed-candidate` is also selected.

The fresh-key trial planner now also checks the existing socket release
opening ramp at each cylinder candidate's nominal 20 mm endpoint. If that
cuRobo check finds a collision, it records `socket_opening_collision` for the
candidate and tries the next eligible grasp in the same planning call. This
would reject `table/0/20232` before pickup in this fixture. It uses the same
opening trajectory and fixed socket world as the later live release plan;
the check is still a nominal preflight, not a physical release result.

The prior all-channel hand `65535` reading disappeared after the hand cable
reconnection, power cycle, and ordinary open command. A later read-only
Modbus check found measured raw angles `[998, 999, 1000, 998, 998, 987]`
against commanded `[1000]*6`. This confirms current unloaded actuator
response; it does not determine which connection caused the earlier state.

The later capture4 read used the existing camera/SAM service without a robot
command. It returned all four lit 2048×1536 source frames in 1.953 s, saved
under `zerodex_capture4/inline_probe_25062427d2f3_request_1941213717/`.
The key was visibly still inside the socket in those frames; no separate
tabletop key was available for another pickup. This was a mask-only transport
probe, so its `pose_ok: false` fields do not evaluate FoundPose accuracy.

## 2026-10-28 four-view same-trial XY execution

The ZeroDex launcher captures all four capture4 cameras and defaults to the
Qwen-box + SAM3 half-ellipse key-face estimator for XY. This historical run
computed the tip from `25305462`, `25322639`, and `25322642` first. Only when
those views did not yield a consistent three-view metric point did it run
Qwen/SAM3 on `26053248`. Camera acquisition and raw evidence remained
four-view.
The recorded 5 mm-gap attempt `attempt_9542c1bd6c174baa9cc8a7f5b3a03211`
picked, lifted, transferred, and executed three held-key XY shifts. The four
camera observations are under `same_trial_xy/observations/000.json` through
`003.json`; the three measured motion reports are under `same_trial_xy/shifts/`.
The estimated XY correction decreased from 32.0 mm to 1.27 mm. Camera
`26053248` was captured and assessed, but its detected point stayed on the
socket while the key moved and was excluded as a 123 px reprojection outlier.
The other three views contributed to the 3D fit. All four images with the
last detected point and nominal projection are in the development review at
`/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/attempt_9542c1bd6c174baa9cc8a7f5b3a03211/preinsert_after_three_shifts_four_view_grid.png`.
Recomputing those four saved observations from the three inlier cameras
yielded metric XY in all four; compared with the archived four-view robust
fit, the XY coordinate difference was below 0.7 mm per axis. These four
images are one held-grasp trajectory, so this supports the camera priority
for the current fixture but does not establish general 3-view accuracy.
The current launcher no longer fixes that three-view priority and does not use
socket-only centre residuals to select endpoint views. It batches Qwen boxes
for every available checkpoint camera, runs SAM on every returned key ROI,
and gives all valid per-view measurements to the calibrated robust fit. No
camera serial is permanently excluded, and all four captured frames and
per-view rejection reasons remain saved.

No insertion command was sent. Offline replay from the saved final joint
state and frozen collision world reproduced `axial_waypoint_unreachable`:
eight 5 mm socket-axis waypoints passed, then the 45 mm progress waypoint
(15 mm past the socket entry) returned
`MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION`. The robot stopped with
the key still held above the socket. The replay record and sources are in the
same development review folder. This is a corrected held-pose planning
failure, not evidence that the key reached 20 mm or that a physical collision
occurred. Future failures at this handoff save `plan_failure.json` with the
measured start, corrected targets, and underlying cuRobo failure detail, then
record `preinsert_path_unavailable` without claiming insertion. The session
policy routes to `recover_corrected_hold_then_reobserve`: the current handler
joins measured joints to this attempt's executed XY, transfer and lift paths
in reverse, audits the held key, executes that return, opens the hand at the
planned release pose, moves to clear view, and reobserves/restores the key.
The next fresh-key preflight excludes the failed physical grasp candidate.
This route differs from the older offline `replay_corrected_return.json` probe,
whose new Cartesian return target had no IK solution. The live reverse-route
planner passed a saved-scene offline audit for this attempt (513 held-path
samples and 103 open-hand clear-view samples); the robot has not executed this
recovery route. No collision check was disabled or relaxed.
An offline obstacle-attribution and exact-hand-mesh replay is saved under
`/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/attempt_9542c1bd6c174baa9cc8a7f5b3a03211/collision_attribution_20261029.json`.
The corrected key still fits the 5 mm socket, but the measured thumb tip
intersects the socket at the intended 20 mm endpoint. The same-trial handoff
now reuses the project's exact endpoint screen on the corrected held relation
and measured finger joints before asking cuRobo for the axial path. This
reports the incompatible grasp sooner and avoids a wasted axial plan.

The separate post-run uploader saved the 26053248 recording to
`/mnt/paradex2/hyunsu/precision_insertion/runs/zerodex_capture4/2026/10/28/20261028_233041_868585_236445/video/26053248.avi`.

The complete `demo/precision-insertion/tests` suite was rerun on this branch
on 2026-10-29: 1,387 passed and five skipped (four retired-path tests and
one CUDA-only import test in this sandbox). This checks the software
boundaries, including corrected-hold return dispatch, but does not
replace live capture4, Inspire, or Franka execution evidence.

## 2026-10-29 saved four-view Qwen batch comparison

The saved `20261028_233043_399147` trace spends about 2.35–2.69 s per
same-trial four-view XY measurement. Its Qwen key-box calls were sequential.
The local Qwen backend now batches the four independent native-pixel key-box
questions in one GPU decode, then uses each answer with the unchanged SAM3
ROI and multiview triangulation. Other VLM stages and remote backends keep
their existing execution route. A batch GPU error falls back to per-camera
inference.

On the four saved preinsert snapshots from attempt `9542c1bd`, the same local
RTX 3090 took 1.36–1.37 s for steady sequential Qwen box calls versus
0.56–0.57 s for a four-view batch. The 16 predicted boxes were identical
except three boundaries that differed by 1–4 crop pixels. A full Qwen+SAM3
replay of the first snapshot gave the same three triangulation inlier views;
the resulting XY correction differed by 0.0043 mm. These are offline timing
and one-snapshot geometric comparisons, not a new measured live-loop latency
or general VLM accuracy result. Source records are under
`/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/reviews/` as
`bench_saved_qwen_box_batch_20261029.json` and
`replay_saved_xy_batch_20261029.json`.

## 2026-10-30 transfer tail and interrupted-trial recovery

The 5 mm trial `20261030_181133_506159` reached the last of 187 transfer
references with a measured 0.069 rad joint L2 residual. The stock follower
stopped its stream and reported a final-reference stall before the preinsert
camera checkpoint. The operator observed the key still held above the socket.
The precision wrapper now treats **only** a stopped, error-free transfer at
its final reference as arrival at the visual checkpoint. It records the
residual and `terminal_goal_reached=false` in the measured controller trace;
the following camera and manual/VLM transfer label still decides whether the
key is over the socket. A stall at an earlier reference remains an execution
failure. This is not evidence of exact endpoint arrival or insertion.

If an interrupted transfer leaves the key state unknown, the action loop now
asks the operator to remove the key from the hand or socket and place it
upright on the board. After an explicit `yes`, the normal empty-hand
clear-view motion and fresh key perception resume the session. The operator
return is logged as `supervised_manual_return`; no held-key pose is inferred
from the aborted path. In silhouette-based socket modes the fresh-socket
startup waits for provisional cuRobo CUDA graph capture before creating the
silhouette renderer. The current ZeroDex board/body mode instead warms the key
renderer first and overlaps cuRobo initialization with remote socket capture,
as described above.

## 2026-10-30 same-trial XY approach and motion feedback

The 5 mm session `20261030_185316_167127`, attempt
`e25a811732ae42a2acaada6452586549`, was manually labelled as a successful
lift and transfer. It did **not** reach insertion. The prior controller made
ten held-key XY moves, each up to 10 mm, because each SAM face-centre snapshot was
treated as a fresh independent face-centre estimate. The saved observations
changed selected camera and XY direction repeatedly. From observation 003
to 004, the two available face centres moved 35 and 67 original pixels away
from the locations predicted by the measured FR3 movement. The operator
reported that the key was on the board when the run was stopped. The saved
images alone do not establish the exact instant at which it left the hand.

The ZeroDex live profile now requests at most **10 mm between photographs**
(`PRECISION_SAME_TRIAL_MAX_STEP_MM`, default 10). Each requested XY displacement
is represented by collinear Cartesian waypoints spaced no more than **1 mm**
apart. A damped numerical-Jacobian continuation solves every waypoint from
the preceding accepted FR3 joint state; it does not invoke MotionGen or reset
the IK seed between waypoints. The resulting joint path is retimed once and
checked as one path, then goes through the existing held-key/hand collision
audit before Franka execution. Thus a visual correction moves directly toward
the requested XY target instead of accepting a long endpoint-planner detour.
`same_trial_xy/shifts/*/report.json` records
`planning_backend=damped_jacobian_linear`, the number of Cartesian waypoints,
and `linear_plan_timing` for direct comparison with the former cuRobo endpoint
route. This local continuation is used only for pure XY correction; larger
observation-pose changes and yaw changes retain the existing endpoint planner.

After each move, the measured FR3 socket-frame displacement predicts where
the same key-face centre should appear in each calibrated view. The next
Qwen/SAM ellipse is associated with the previous face only if its image
movement is consistent with that prediction. A coherent observation updates
the predicted XY position; a camera switch additionally requires agreement
with the previous 3D estimate. The first snapshot is retained as a motion
anchor so a static socket rim cannot be tracked through many individually
small moves. If the new photograph cannot associate the same face, it is not
accepted as another image measurement. The loop instead propagates the last
metric residual through the completed, measured FR3 displacement and finishes
the already-grounded correction before replanning insertion. Thus a missing
follow-up association neither invents a visual point nor adds a
perception-only stop condition. If the first photograph has no metric result,
the unchanged nominal insertion route remains available.

Offline replay of this attempt's saved images and measured moves tracked
camera `25322642` through observations 000→001, 001→002, and 002→003, then
identified 003→004 as a lost key-face track. The lost observation is now
retained as diagnostic evidence while the last valid metric residual is
propagated through measured wrist motion. The new 3 mm/Jacobian-continuation
execution route has not yet been physically tested. A single-view planar
estimate still assumes the key tip remains at its planned height; this
assumption cannot correct unknown key-in-hand tilt or slip by itself.

### Fixed-grasp key-axis alignment

The same-trial loop now treats the cylindrical key as a symmetry-reduced
4-DoF insertion state: lower-face centre `x/y` plus two shaft-tilt components.
The Inspire command is unchanged throughout correction; axial cylinder yaw is
not controlled because it does not change the insertion geometry.

The default SAM3 half-ellipse estimator already fits the observed cylinder
long direction in each admitted view. The fit now retains that image line.
Two calibrated lines determine a 3D shaft mathematically; automatic correction
waits for three parallel view results so one imperfect silhouette does not
decide the wrist tilt. Their interpretation planes determine the shaft, while
the apparent face centres independently triangulate the key tip. This
separation matters because a partly occluded ellipse centre is not an exact
copy of one 3D surface point in every view. No additional VLM request is
introduced. When the shaft is outside the configured convergence target, the
controller:

1. computes the minimum socket-frame rotation from the observed shaft to the
   measured socket `-Z` insertion direction;
2. caps only that single motion step, not the episode or insertion decision;
3. rotates the Franka wrist about the observed key tip using 1-degree local
   Jacobian waypoints, with the Inspire joints fixed;
4. captures a new pre-insertion image set and repeats; and
5. performs the existing direct XY correction only after the axis step, then
   replans the normal socket-axis insertion from the measured corrected state.

`PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG` (ZeroDex default 2) is a
reobservation/convergence target, not a new grasp or insertion rejection
criterion. `PRECISION_SAME_TRIAL_MAX_TILT_STEP_DEG` (default 3) controls the
motion between photographs. Emptying the tolerance variable disables tilt
alignment and leaves the prior XY route unchanged. Shift reports identify the
new backend as `damped_jacobian_tip_axis` and save requested/measured
socket-frame rotation vectors. This route has software tests but still needs a
new physical ZeroDex episode before its experimental performance is claimed.

## 2026-10-30 recording scope and lost-observation continuation

`run_zerodex_recorded.py` no longer records the complete perception, grasp,
lift, and transfer sequence. The normal pipeline starts first. After the
operator or VLM accepts the transfer checkpoint, `preinsert_reached=true` is
persisted and a small local marker is emitted. Only then does the wrapper
start camera `26053248` on capture4. The marker contains the attempt and
candidate IDs, and the recording receipt stores both the marker and the
recording start time. The marker is local to the kds-Z790 PC: SSH startup,
capture4 disk I/O, and later NAS upload remain outside the robot action
thread. A run that never reaches an accepted pre-insertion hold therefore
creates no episode video. NAS upload remains an explicit post-run command.

As of 2026-10-31, the matching stop event is the completion of
`release_and_clear`: the hand has opened and the arm/hand clear-view recovery
has reached its recorded endpoint. The robot thread writes only a second
local marker. The wrapper stops capture4 asynchronously at that marker, while
the final clear-view snapshot and manual/VLM result processing continue
without waiting for recorder shutdown. If a run exits before that event, the
wrapper stops the active recorder during process cleanup. The receipt records
both event payloads, exact start/stop timestamps, and whether stop was caused
by `release_and_clear_completed` or pipeline exit. Each run can start the
recorder at most once.

At the user's request, 47 timestamp-named full-run recording directories
created by this precision-insertion pipeline were removed from capture4
(21,198,813,619 bytes). The verified successful fixed-grasp recording was
retained at:

```text
/home/capture4/precision_insertion_capture4_20261027/recordings/20261030/
  20261030_222800_220645_219060
```

That run used `table/0/20195` and its structured result records
`insertion_success=true`. Named recorder smoke and diagnostic directories
were retained because they are not full episode recordings. No unrelated
capture4 files were changed.

Live attempt `20261030_234038_050666_244163` confirmed grasp and transfer with
`table/0/20195`. Its first pre-insertion image produced a single-view planar
correction. After two direct 3 mm wrist continuations the image association
was lost. The former code correctly propagated the last residual once, but
then replaced its temporal reference with the unobserved frame and attempted
to iterate `xy_correction_socket_m=None`; the run stopped before insertion.
The intermediate implementation kept the last image reference and accumulated
completed wrist displacement. The 2026-10-31 review below supersedes that
policy for an unverified *single-view* planar seed. Missing observations are
still never converted to zero-valued tip measurements.

When the first pre-insertion image has no measurable key end, the report uses
`alignment_status=unobserved_default_nominal`. The correction and residual
fields remain `null`; the unchanged nominal offset is recorded separately.
If enabled by the ZeroDex profile, one calibrated camera-ranked lateral
observation action can be attempted before choosing that nominal route. It is
an observation motion, not an insertion search or an added acceptance gate.

## 2026-10-31 socket-view consistency and single-view probe semantics

Physical attempt `attempt_c88fb57b9e0e4a38bdccad579d8a7106` grasped and
transferred `table/0/20195`, but insertion failed. The first direct hold image
had no consistent key tip. A lateral observation then produced one planar
tip hypothesis from camera `26053248` with a reported 44.27 mm XY residual.
Every following snapshot rejected the temporal association, yet the previous
implementation propagated measured wrist motion until its internal residual
reached 0.97 mm. It therefore displayed convergence without repeated visual
confirmation. The measured net XY motion was approximately
`(-20.24, -31.08) mm`; this was dead reckoning from a single-view seed, not
closed-loop image convergence.

The archived session socket evidence showed different per-view centre
estimates. That diagnostic previously drove a median/MAD camera selection.
The current socket-only implementation no longer compares centre residuals or
selects an inlier camera subset. It records each view's board-plane XY
estimate and computes `T_robot_socket` as one median over every available
socket mask. The same-trial endpoint estimator likewise receives every
checkpoint camera; its calibrated key observations determine geometric
agreement independently of the socket-only capture.

A single-view nominal-tip-height-plane estimate is now treated as a probe
hypothesis. It may command one bounded step. Tracking the same image feature
after that move is useful association evidence, but it does not prove that the
feature is the key tip rather than a repeatedly selected rim or silhouette
edge. The next snapshot must therefore provide a genuine multi-view 3D tip
before another correction is applied. Otherwise the full probe displacement
is returned and the ordinary nominal insertion continues.
This is not a perception failure gate: it prevents an unverified image point
from driving a long open-loop correction while preserving the requested
default completion path. A metrically grounded multi-view residual retains
the existing measured-motion continuation behavior.

Replaying the saved socket centres through the new inlier median excludes
`25305462` and changes the old four-view median socket centre by approximately
0.47 mm in the board plane. Thus the camera inconsistency mattered, but it
does not explain the failed run's 30 mm-scale correction by itself. The
single-view continuation was the dominant control-policy defect addressed by
this revision. The precision-insertion test suite passes with 1454 tests and
5 environment-dependent skips; a new physical socket-only measurement is
required before claiming live validation of the revised pose.

### 2026-11-02 single-view temporal-tracking counterexample

Attempt `attempt_3a18d70727a14fe1a7be58cf8ce8e8a5` provides the concrete
counterexample that motivated the stricter probe rule. Its first image used
only `26053248` and estimated an 83.94 mm planar residual. The controller then
executed three approximately 10 mm steps. Observations 001 and 002 reported
`temporal_motion_fused_planar_xy`, but their camera hypotheses disagreed:
`26053248` remained roughly 64--73 mm on one side of the socket while
`25322642` placed the detected face roughly 21--26 mm on the other side. No
multi-view tip was triangulated. Observation 003 finally lost the track, but
the code version used for that physical run returned only its last 10 mm step,
leaving about 20 mm of unverified displacement before insertion. The operator
labelled grasp and transfer successful, final insertion failed, and the new
smooth tip-entry label was false.

Commit `3c87fd9` was made after that run. The current loop stores the complete
pre-probe XY and axial hold, permits one bounded observation move, and either
promotes a newly triangulated multi-view tip or returns to that exact hold.
Temporal association alone can no longer accumulate further single-view
steps. Missing endpoint evidence is still not written as a zero measurement
and still does not terminate the episode; it selects the unchanged nominal
insertion route requested for this experiment. This correction has unit and
full-suite coverage but still requires the next live episode for physical
validation.

## 2026-11-27 board-free fixed-socket estimator

The default ZeroDex launch no longer runs socket FoundPose. It loads the
commissioned four-camera extrinsics and the saved support plane, segments the
fixed cylindrical socket in every view with the existing SAM service, and
fits the known socket body jointly in that plane. Per-view centroid/ray
intersections are only initialization seeds. The estimator then optimizes one
shared support-plane XY pose against all admitted masks by maximizing the mean
best-visible-region silhouette IoU. It does not independently estimate and
average one socket centre per camera. The fitted transform uses
the measured plane normal as the socket axis; axial yaw is intentionally
unobservable and irrelevant for the cylindrical fixture. This is the
board-free counterpart of the older board-constrained body fit, not a new
acceptance layer. The existing per-view body IoUs are retained as diagnostics
and the ZeroDex profile keeps its zero IoU veto.

The socket asset declares `Cinf`: rotation about local Z is quotiented, but
the open rim and closed base forbid end-for-end exchange. Consequently the
joint state contains observable support X/Y only; support height and the
directed normal come from the commissioned plane. A normal live-session start
captures and fits the socket once, freezes that pose in the collision world,
and reuses it for every trial in that session. Only the explicit
`--reuse-session-evidence` option skips the fresh session-start measurement.

The fresh 5 mm-gap diagnostic produced robot-frame origin
`[0.559026, 0.105217, 0.063251] m`, socket axis
`[-0.011407, -0.001576, 0.999934]`, and mean four-view body IoU `0.9273`.
The frozen calibration records
`socket_pose_source=per_capture_table_constrained_body` and reloads without
socket FoundPose assets. The key happened to be visible in this diagnostic;
normal operation still captures the socket once with the key absent and then
starts per-trial key perception and tracking.
