"""Franka FR3 + inspire grasp executor — a faithful port of the proven xarm
``autodex/executor/real.py`` (RealExecutor), with ONLY the arm-driver bits
swapped for the FR3:

  * 7-DOF arm, homed via FR3_INIT; clear-view uses the configured FR3_CLEAR_VIEW
    joint target so the arm is out of the cameras' view during perception.
  * Trajectory following: the FR3 daemon's ``move()`` BLOCKS (no continuous
    position servo like the xarm), so a dense cuRobo trajectory is followed by
    STREAMING joint velocities (``set_joint_velocity``) — the arm stays ON the
    collision-free path and moves continuously (a downsampled point-to-point
    would swing off-path and ram). Free-space single-config moves (home /
    clear-view) use a plain blocking ``move()`` (safe, no obstacles).
  * Pure vertical lift/descent = planner-owned 5 mm damped-Jacobian
    continuation, converted to a dense C2 joint trajectory and streamed in
    joint space (FR3 Cartesian servo is not used).
  * Reset = ``planner.plan_js_to_init`` retract to clear-view, avoiding the
    placed object (mirrors real.py ``reset``).
  * Place = planned joint-space transfer and vertical descent with a direct
    ``wrench`` contact stop (FR3 has link-side torque sensors).
  * Errors: ``error_recovery`` / ``is_error`` replace xarm ``clear_error`` /
    ``get_err_warn_code``.

Execution sequence (identical to real.py):
    execute:  init(FR3_INIT) -> approach -> pregrasp -> grasp -> squeeze -> lift
    release:  open hand -> (reset retracts to clear-view)
"""
from __future__ import annotations

import datetime
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional, TYPE_CHECKING

import numpy as np

from autodex.executor.lift_policy import LiftExecutionError, check_lift_start
from autodex.executor.timing import (
    finish_pickup_timing, finish_place_timing, new_pickup_timing,
    new_place_timing,
)
from autodex.utils.robot_config import (
    FR3_INIT, FR3_CLEAR_VIEW, INSPIRE_INIT, FR3_INSPIRE_LINK_TO_WRIST,
    FR3_GRIPPER_LINK_TO_WRIST, FR3_ROBOTIQ_2F85_LINK_TO_WRIST,
)
from autodex.utils.conversion import cart2se3, se32cart
from autodex.executor.real import _convert_inspire   # rad -> 0-1000 controller units
from .follow_progress import advance_reference_index, measured_path_index
from .reset_scene import scene_for_reset, vertical_clearance_poses
from .stream_timing import stream_command_validity_ms, velocity_retention

if TYPE_CHECKING:
    from autodex.planner import PlanResult

# The final part of every free-hand move is deliberately slowed.  The metric is
# the closest distance from the object *mesh surface* to one of the hand-link
# reference points, all in the robot base frame.  Do not use a wrist or object
# centroid proxy here: it is visibly wrong for elongated objects and for an
# open hand whose fingertips lead the wrist.
APPROACH_SLOWDOWN_FAR_M = 0.3
APPROACH_SLOWDOWN_NEAR_M = 0.15
# One object-safety speed applies to both cases that need it: a free hand
# close to an object, and every motion while an object is held.  Keeping two
# equal constants made it possible for recovery and normal execution to drift.
OBJECT_SAFETY_SPEED_SCALE = 0.4
# ParaDex exposes libfranka O_T_EE. Saved FR3 state agrees with the URDF's
# fr3_link8, 107 mm beyond fr3_link7. The stock constant maps link7 to hand;
# remove that fixed segment before applying it to measured O_T_EE. Precision
# runs pass their selected URDF's link8-to-hand transform explicitly.
_FR3_DEFAULT_EE_TO_WRIST = FR3_INSPIRE_LINK_TO_WRIST.copy()
_FR3_LINK7_TO_EE_Z_M = 0.107
_FR3_DEFAULT_EE_TO_WRIST[2, 3] -= _FR3_LINK7_TO_EE_Z_M
# A placement always passes through a point exactly 10 cm above its release
# pose: approach that point first, descend vertically 10 cm, release, then
# lift vertically 10 cm before any lateral retreat.  These are planned joint
# trajectories, never blind Cartesian commands.
PLACE_VERTICAL_TRAVEL_M = 0.10
POST_RELEASE_LIFT_HEIGHT_M = PLACE_VERTICAL_TRAVEL_M
# A reposition trajectory may already have delivered the held object to the
# exact 10 cm pre-place pose.  Permit its descent plan to be reused only when
# the live wrist is within this same tolerance; otherwise we retain the normal
# collision-checked pre-place correction.
PREPLACE_REUSE_POS_TOL_M = 0.005
PREPLACE_REUSE_ROT_TOL_RAD = np.deg2rad(3.0)
VERTICAL_STROKE_Z_TOL_M = 0.005


class ContactAbort(RuntimeError):
    """Raised when the FR3 collision reflex trips mid-approach so the caller can
    abort the trial instead of continuing into grasp at the wrong pose."""


class FrankaExecutor:
    # Preserve the historical Inspire contract for lightweight test doubles
    # and old subclasses that allocate with object.__new__.  Normal live
    # construction always overwrites these fields in __init__.
    hand_name = "inspire"
    _is_stock_gripper = False
    _is_robotiq = False
    _is_parallel_gripper = False

    def __init__(self, hand_name: str = "inspire", dt: float = 0.01,
                 squeeze_level: int = 2, arm_speed_scale: float = 1,
                 ctrl_dt: float = 0.02, joint_vmax: float = 1.2,
                 pos_kp: float = 4.0, follow_tol: float = 0.04,
                 vel_smooth: float = 0.6, traj_dt: float = 0.01,
                 traj_speed: float = 1, max_lead: float = 0.12,
                 land_tol: float = 0.02, follow_timeout_s: float = 90.0,
                 follow_log_every_s: float = 2.0, accel_max: float = 4.0,
                 ee_to_hand: Optional[np.ndarray] = None,
                 object_safety_speed_scale: float = OBJECT_SAFETY_SPEED_SCALE,
                 gripper_force_n: float = 60.0,
                 gripper_speed_m_s: float = 0.05):
        aliases = {"gripper": "franka_gripper",
                   "stock_gripper": "franka_gripper",
                   "robotiq": "robotiq_2f85",
                   "robotiq_85": "robotiq_2f85",
                   "2f85": "robotiq_2f85"}
        hand_name = aliases.get(hand_name, hand_name)
        assert hand_name in (
            "inspire", "inspire_left", "franka_gripper", "robotiq_2f85"), \
            f"unsupported Franka end effector: {hand_name}"
        self.dt = dt
        self.hand_name = hand_name
        self._is_stock_gripper = hand_name == "franka_gripper"
        self._is_robotiq = hand_name == "robotiq_2f85"
        self._is_parallel_gripper = self._is_stock_gripper or self._is_robotiq
        if (not np.isfinite(gripper_force_n) or gripper_force_n <= 0 or
                not np.isfinite(gripper_speed_m_s) or gripper_speed_m_s <= 0):
            raise ValueError("Franka gripper force and speed must be positive")
        self.gripper_force_n = float(gripper_force_n)
        self.gripper_speed_m_s = float(gripper_speed_m_s)
        self.squeeze_level = squeeze_level
        self.arm_speed_scale = arm_speed_scale   # free-space blocking-move speed (home)
        # AutoDex keeps its historical blocking home by default. A machine
        # integration whose daemon cannot start that position generator
        # continuously may opt into the same velocity-stream follower used by
        # planned trajectories. ZeroDex enables this process-locally.
        self.streaming_clear_view_home = False
        self.clear_view_stream_speed = 0.2
        self.ctrl_dt = ctrl_dt                   # velocity-stream command period (s)
        self.joint_vmax = joint_vmax             # per-joint velocity clip (rad/s)
        self.pos_kp = pos_kp                     # velocity gain toward the target (1/s)
        self.follow_tol = follow_tol             # advance target once arm within this (rad)
        self.vel_smooth = vel_smooth             # EMA on the commanded velocity (0 = off)
        self.traj_dt = traj_dt                   # cuRobo interpolation_dt of the planned traj
        self.traj_speed = traj_speed             # playback scale of the planned traj timing
        self.max_lead = max_lead                 # reference may not run this far ahead (rad)
        self.land_tol = land_tol                 # skip the final blocking move within this (rad)
        self.follow_timeout_s = follow_timeout_s # hard wall-clock cap on one _follow
        self.follow_log_every_s = follow_log_every_s   # progress print period
        self.accel_max = accel_max               # slew limit on the command (rad/s^2)
        if not np.isfinite(object_safety_speed_scale) or not 0 < object_safety_speed_scale <= 1:
            raise ValueError("object safety speed scale must be in (0, 1]")
        self.object_safety_speed_scale = float(object_safety_speed_scale)
        # Absolute cap for every arm motion from squeeze through release.  It
        # is deliberately enforced in _follow rather than relying on each
        # caller to remember a speed keyword.
        self._holding_object = False
        # Bound by the runners once their shared GraspPlanner is available.
        # It supplies endpoint FK for generic joint trajectories (reset,
        # clear-view, recovery), which otherwise have no wrist target.
        self._speed_profile_planner = None
        # Captured at release in the same FK frame as planner targets. It is
        # the closest reliable proxy for the placed object while the hand
        # begins its retreat, and remains active until clear-view is reached.
        # It is now an activation/fallback reference only: when the scene mesh
        # is available, the speed profile uses hand-link-to-mesh distance.
        self._last_release_wrist_reference = None
        # Populated by ``set_speed_profile_object`` from the live scene.  Keep
        # the transformed mesh and its proximity query cached: loading or
        # transforming an OBJ in the 50 Hz streaming loop would stall the arm.
        self._speed_profile_object_mesh = None
        self._speed_profile_object_query = None
        self._speed_profile_object_signature = None
        self._speed_profile_hand_link_indices = None
        self._speed_profile_hand_link_names = None
        # Exact trimesh nearest-triangle queries on a several-thousand-face
        # object can take longer than one 50 Hz control tick.  One worker keeps
        # that CPU work out of the velocity-stream loop; the latest completed
        # hand-link distance is used until the next result is ready.
        self._speed_profile_mesh_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="franka-mesh-proximity")
        self._speed_profile_mesh_future = None
        self._speed_profile_mesh_distance = None
        # Created only after a complete placement preflight succeeds. It holds
        # the already-validated post-release retract following the immediate
        # 10cm vertical exit, so reset() never needs to invent a lateral move
        # beside a newly placed object.
        self._pending_post_release_retract = None
        self._arm_init = np.asarray(FR3_INIT, dtype=np.float64)          # 7-DOF home
        self._clear_view = np.asarray(FR3_CLEAR_VIEW, dtype=np.float64).copy()
        # When true, the post-release return keeps the wrist attitude while it
        # travels back over the setup and only reorients once it is above the
        # home position.  The plain joint-space retract is collision-free but
        # unconstrained in attitude, so it can roll the wrist through a
        # palm-down swing halfway home.  Off by default: existing demos keep
        # the motion they were tuned with.
        self.retract_hold_orientation = False
        # Where every retract/reset parks the arm.  It is the clear-view pose by
        # default so perception is never occluded; a caller whose cameras see
        # the object anyway can park at FR3_INIT instead and save the J0 swing
        # that ``execute`` would otherwise undo at the next approach.
        self.retract_goal = self._clear_view
        self._hand_init = np.asarray(
            ([0.04, 0.04] if self._is_stock_gripper else
             [0.0] if self._is_robotiq else INSPIRE_INIT), dtype=np.float64)
        # Finger config (planner order, radians) the hand was last commanded to.
        # reset() plans its retract from this, so it must track reality.
        self._last_hand_qpos = self._hand_init.copy()
        # Populated by `_close_parallel_gripper`.  It is evidence only; stock
        # pickup behavior is unchanged.  Post-success extraction uses the
        # Robotiq terminal state to avoid withdrawing with empty jaws.
        self._last_parallel_grasp_state = None
        # Last command actually sent to the hand (controller units) — the start
        # point for _ramp_hand, so a ramp never jumps from a stale value.
        self._last_hand_action = (
            self._hand_init.copy() if self._is_parallel_gripper
            else _convert_inspire(self._hand_init))
        # Historical private name used by other AutoDex helpers. For FR3 this
        # maps the measured O_T_EE frame (URDF fr3_link8) to Inspire base_link.
        selected_ee_to_hand = (
            FR3_GRIPPER_LINK_TO_WRIST.copy() if self._is_stock_gripper else
            FR3_ROBOTIQ_2F85_LINK_TO_WRIST.copy() if self._is_robotiq else
            _FR3_DEFAULT_EE_TO_WRIST)
        self._link6_to_wrist = np.asarray(
            (selected_ee_to_hand
             if ee_to_hand is None else ee_to_hand),
            dtype=np.float64).copy()
        if self._link6_to_wrist.shape != (4, 4):
            raise ValueError("FR3 EE-to-hand transform must be 4x4")
        self._convert = (lambda value: (
            np.asarray(value, dtype=np.float64).copy()
            if self._is_parallel_gripper else _convert_inspire(value)))
        self.state_timestamps = []
        # Per-call breakdowns remain runtime diagnostics. Persisted durations
        # come from the shared pipeline event spans.
        self.last_execute_timing = {}
        self.last_place_timing = {}
        self._timing_recorder: Optional[Any] = None
        # run_auto drives both arms through the same trial code; it reads this
        # to slice arm vs hand columns instead of hard-coding the xarm's 6.
        self.arm_dof = 7
        # set by _follow when a descent stopped on the wrench threshold — place()
        # reports it in place_info (run_auto's early-contact check reads it).
        self._last_stop_on_contact = False

        from paradex.io.robot_controller import get_arm, get_hand
        self.arm = get_arm("franka")
        if self._is_stock_gripper:
            self.hand = self.arm
        elif self._is_robotiq:
            from precision_insertion.robotiq_remote import RobotiqRemote
            self.hand = RobotiqRemote()
            self.hand.ping()
            robotiq_state = self.hand.read_state()
            if not bool(robotiq_state.get("activated", False)):
                raise RuntimeError(
                    "Capture4 Robotiq is not activated; activate it explicitly "
                    "before constructing the executor")
        else:
            self.hand = get_hand(hand_name)

        # A previous run killed mid-motion (watchdog SIGKILL) leaves the daemon's
        # velocity stream ACTIVE, and that stream holds g_robot_mutex — every
        # command below (set_collision_behavior in particular) would then block
        # until the ZMQ timeout. Close it first.
        try:
            self.arm.stop_streaming()
        except Exception as e:
            print(f"[franka] initial stop_streaming failed: {e!r}")

        # Clear any leftover error/reflex from a previous run (a hard reflex can
        # leave the FR3 in "Other" mode where commands are rejected + the daemon
        # is sluggish, so set_collision_behavior below can ZMQ-timeout).
        for _ in range(3):
            try:
                if self.arm.is_error():
                    self.arm.error_recovery()
            except Exception:
                pass
            time.sleep(0.3)
        # FR3 detects contact from its LINK-SIDE TORQUE SENSORS. Loosen thresholds
        # so free-space inertia doesn't reflex-stop; real hard contact still trips.
        # Retry — the first call after an error can time out before the daemon
        # settles.
        for attempt in range(3):
            try:
                self.arm.set_collision_behavior(
                    [30.0] * 7, [60.0] * 7, [30.0] * 6, [60.0] * 6)
                break
            except Exception as e:
                print(f"[franka] set_collision_behavior attempt {attempt+1} failed: {e!r}")
                time.sleep(0.5)
        else:
            # Continuing without the configured collision thresholds is unsafe,
            # and a failed call is commonly the first symptom of a lost
            # libfranka TCP session.  Fail here instead of turning a missing
            # state sample into an unrelated TypeError in home().
            raise RuntimeError(
                "FR3 is not accepting commands: set_collision_behavior failed "
                "three times. Check the franka daemon, robot network/FCI state, "
                "then clear any Desk fault before retrying.")

    # ── low-level ────────────────────────────────────────────────────────────

    def set_timing_recorder(self, recorder: Optional[Any]) -> None:
        """Attach the current pipeline event trace."""
        self._timing_recorder = recorder

    def _log(self, state: str):
        item = {"state": state, "time": datetime.datetime.now().isoformat()}
        if self._timing_recorder is not None and hasattr(
                self._timing_recorder, "event"):
            event = self._timing_recorder.event(
                "robot.state", phase="execution", kind="state",
                state=state, arm="franka", hand=self.hand_name)
            item.update({
                "pipeline_event_seq": event["seq"],
                "pipeline_time_s": event["pipeline_time_s"],
                "monotonic_ns": event["monotonic_ns"],
                "utc_ns": event["utc_ns"],
            })
        self.state_timestamps.append(item)
        # printed too: without it a stage that blocks (a planner call, a blocking
        # move) is indistinguishable from a hang
        print(f"[franka] >>> {state}", flush=True)

    def _clip_hand(self, action: np.ndarray) -> np.ndarray:
        """Clamp an inspire command to the controller's 0-1000 range.

        The squeeze / reverse-squeeze ramps EXTRAPOLATE past grasp
        (``g*(1+i/5) - pg*(i/5)``), which is fine for allegro (``_convert``
        returns radians) but overshoots the range for inspire, whose
        ``_convert`` returns controller units. A negative command is not
        rejected downstream: ``data2bytes`` sends ``v & 0xff`` / ``(v>>8) & 0xff``
        (only ``-1`` is special-cased), so e.g. -25 reaches the hand as 65511
        and the finger jumps to a garbage angle — which then gets HELD for the
        whole lift via the ``hold`` array."""
        upper = (0.04 if self._is_stock_gripper else
                 0.8 if self._is_robotiq else 1000.0)
        return np.clip(np.asarray(action, dtype=np.float64), 0.0, upper)

    def _move_hand(self, action: np.ndarray):
        action = self._clip_hand(action)
        if self._is_stock_gripper:
            response = self.arm.open_gripper(
                width=float(np.sum(action)), speed=self.gripper_speed_m_s)
            if isinstance(response, dict) and response.get("type") == "error":
                raise RuntimeError(response.get("message", "gripper open failed"))
            self._last_hand_qpos = action.copy()
        elif self._is_robotiq:
            self.hand.move(action)
            self._last_hand_qpos = action.copy()
        else:
            self.hand.move(action)
        self._last_hand_action = action
        time.sleep(self.dt)

    def _close_parallel_gripper(self) -> np.ndarray:
        """Close once and return the measured planner-space joint state."""
        if self._is_robotiq:
            q = self.hand.close_until_contact()
            self._last_parallel_grasp_state = dict(
                getattr(self.hand, "last_close_state", None) or {})
        else:
            response = self.arm.grasp(
                force=self.gripper_force_n, speed=self.gripper_speed_m_s,
                eps_inner=0.005, eps_outer=0.005)
            if isinstance(response, dict) and response.get("type") == "error":
                raise RuntimeError(response.get(
                    "message", "gripper grasp failed"))
            state = self.arm.get_data() or {}
            width = float(state.get("gripper_width", np.nan))
            if not np.isfinite(width):
                width = (float(response.get("final_width", 0.03))
                         if isinstance(response, dict) else 0.03)
            q = np.asarray([np.clip(width * 0.5, 0.0, 0.04)] * 2,
                           dtype=np.float64)
            self._last_parallel_grasp_state = {
                "gripper_grasping": bool(state.get("gripper_grasping", False)),
                "gripper_width": width,
            }
        self._last_hand_qpos = q.copy()
        self._last_hand_action = q.copy()
        return q

    def _require_parallel_grasp_contact(self) -> None:
        """Refuse a lift when the measured close did not stop on an object."""
        state = dict(self._last_parallel_grasp_state or {})
        if self._is_robotiq:
            if int(state.get("object_state", -1)) != 2:
                raise RuntimeError(
                    "Robotiq close did not stop on an object "
                    f"(position={state.get('position')}, "
                    f"requested_position={state.get('requested_position')}, "
                    f"object_state={state.get('object_state')})")
        elif self._is_stock_gripper and state.get("gripper_grasping") is not True:
            raise RuntimeError("Franka gripper close did not report an object grasp")

    def set_speed_profile_planner(self, planner) -> None:
        """Bind the live planner used to FK generic trajectory endpoints.

        The same model provides the live hand-link FK used by the mesh-distance
        speed profile.  Retaining it avoids rebuilding a second kinematics
        model or GPU context for reset/clear-view joint trajectories.
        """
        self._speed_profile_planner = planner

    def set_speed_profile_object(self, scene_cfg: Optional[dict]) -> None:
        """Cache the current target mesh for hand-link proximity speed control.

        ``scene_cfg`` is already in the planner / robot-base frame.  We load
        its *planning* mesh (the same asset that collision planning used),
        transform it by the current target pose once, and later query exact
        nearest mesh-surface distances from the live hand-link origins.  A
        cache key includes both path and pose, so the object is refreshed after
        an in-process rotate/reorient placement but not reloaded per control
        tick.

        This profile is advisory speed control, never a reason to reject an
        otherwise valid robot motion.  If a mesh cannot be loaded, ``_follow``
        retains the existing wrist-reference fallback.
        """
        target = (scene_cfg or {}).get("mesh", {}).get("target")
        if not isinstance(target, dict):
            self._speed_profile_object_mesh = None
            self._speed_profile_object_query = None
            self._speed_profile_object_signature = None
            self._speed_profile_mesh_future = None
            self._speed_profile_mesh_distance = None
            return
        mesh_path = target.get("file_path")
        pose = target.get("pose")
        try:
            pose_arr = np.asarray(pose, dtype=np.float64).reshape(-1)
            if (not mesh_path or pose_arr.shape != (7,)
                    or not np.isfinite(pose_arr).all()):
                raise ValueError("target requires a finite pose[7] and file_path")
            # Avoid equality on floats from dicts while still differentiating
            # a new object pose at sub-millimetre precision.
            signature = (str(mesh_path), pose_arr.tobytes())
            if signature == self._speed_profile_object_signature:
                return

            import trimesh

            mesh = trimesh.load(str(mesh_path), process=False)
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
                raise ValueError("target mesh has no triangle surface")
            mesh = mesh.copy()
            mesh.apply_transform(cart2se3(pose_arr))
            self._speed_profile_object_mesh = mesh
            self._speed_profile_object_query = trimesh.proximity.ProximityQuery(mesh)
            self._speed_profile_object_signature = signature
            self._speed_profile_mesh_future = None
            self._speed_profile_mesh_distance = None
            print(f"[franka] speed proximity: {len(mesh.faces)} target triangles; "
                  "hand-link origins → mesh surface (async exact query)", flush=True)
        except Exception as exc:
            self._speed_profile_object_mesh = None
            self._speed_profile_object_query = None
            self._speed_profile_object_signature = None
            self._speed_profile_mesh_future = None
            self._speed_profile_mesh_distance = None
            print(f"[franka] object-mesh speed proximity unavailable; "
                  f"using wrist fallback: {exc!r}", flush=True)

    def _speed_profile_hand_links(self, kinematics) -> tuple[list[int], list[str]]:
        """Return cuRobo link indices for the mounted hand and its fingers.

        The FR3 arm links intentionally do not participate: the requested
        metric is object-to-*hand* clearance.  ``base_link`` is the mounted
        hand/palm in the fr3_inspire URDF; the right/left prefixes cover the
        palm's individual finger links without hard-coding their count.
        """
        names = [str(name) for name in getattr(kinematics, "link_names", [])]
        cached_names = self._speed_profile_hand_link_names
        if cached_names == names and self._speed_profile_hand_link_indices is not None:
            indices = self._speed_profile_hand_link_indices
            return indices, [names[i] for i in indices]
        indices = [
            i for i, name in enumerate(names)
            if (name == "base_link" or name.startswith(("right_", "left_")) or
                name in {"fr3_hand", "fr3_leftfinger", "fr3_rightfinger"})
        ]
        if not indices:
            raise RuntimeError("planner exposes no hand/palm link positions")
        selected_names = [names[i] for i in indices]
        self._speed_profile_hand_link_indices = indices
        self._speed_profile_hand_link_names = names
        return indices, selected_names

    @staticmethod
    def _query_hand_mesh_distance(query, points: np.ndarray,
                                  link_names: tuple[str, ...], signature):
        """Exact CPU nearest-triangle query, intentionally run off-control-loop."""
        _, distances, _ = query.on_surface(points)
        distances = np.asarray(distances, dtype=np.float64).reshape(-1)
        if distances.shape != (len(link_names),) or not np.isfinite(distances).all():
            raise RuntimeError("mesh proximity returned invalid link distances")
        nearest = int(np.argmin(distances))
        return signature, float(distances[nearest]), link_names[nearest]

    def _hand_mesh_distance(
            self, arm_qpos: np.ndarray,
            hand_qpos: Optional[np.ndarray] = None) -> Optional[tuple[float, str]]:
        """Return the newest min(object surface → hand-link origin) in metres.

        Arm joint positions always come from the current physical FR3 state.
        The Inspire controller does not expose synchronous joint feedback on
        this path, so caller-provided planned hand qpos is used when available;
        otherwise the last commanded planner-space hand qpos is the best
        deterministic representation.  Exact mesh queries run in one worker,
        so this 50 Hz method returns the most recent completed result while
        scheduling the next FK sample.
        """
        query = self._speed_profile_object_query
        planner = self._speed_profile_planner
        motion_gen = getattr(planner, "_motion_gen", None)
        signature = self._speed_profile_object_signature
        if query is None or planner is None or motion_gen is None or signature is None:
            return None
        try:
            future = self._speed_profile_mesh_future
            if future is not None and future.done():
                self._speed_profile_mesh_future = None
                result_signature, distance, link_name = future.result()
                if result_signature == self._speed_profile_object_signature:
                    self._speed_profile_mesh_distance = (distance, link_name)
            if self._speed_profile_mesh_future is not None:
                return self._speed_profile_mesh_distance

            n_arm = int(getattr(planner, "_n_arm", self.arm_dof))
            init_state = np.asarray(planner._init_state, dtype=np.float32).copy()
            arm = np.asarray(arm_qpos, dtype=np.float32).reshape(-1)
            if (init_state.ndim != 1 or len(init_state) < n_arm
                    or len(arm) < n_arm):
                return self._speed_profile_mesh_distance
            init_state[:n_arm] = arm[:n_arm]
            # Use a known planner-space hand configuration.  Do not feed raw
            # 0--1000 Inspire controller commands into cuRobo FK.
            hand = (self._last_hand_qpos if hand_qpos is None
                    else np.asarray(hand_qpos, dtype=np.float64).reshape(-1))
            hand = np.asarray(hand, dtype=np.float32).reshape(-1)
            n_hand = min(len(hand), len(init_state) - n_arm)
            if n_hand > 0 and np.isfinite(hand[:n_hand]).all():
                init_state[n_arm:n_arm + n_hand] = hand[:n_hand]

            import torch

            kin_model = motion_gen.kinematics
            state = kin_model.get_state(torch.tensor(
                init_state, dtype=torch.float32,
                device=planner._tensor_args.device).unsqueeze(0))
            indices, names = self._speed_profile_hand_links(kin_model)
            points = np.asarray(
                state.links_position[0, indices, :].detach().cpu().numpy(),
                dtype=np.float64)
            if points.shape != (len(indices), 3) or not np.isfinite(points).all():
                return self._speed_profile_mesh_distance
            self._speed_profile_mesh_future = self._speed_profile_mesh_executor.submit(
                self._query_hand_mesh_distance, query, points.copy(), tuple(names), signature)
            return self._speed_profile_mesh_distance
        except Exception as exc:
            # A worker/query failure must not disrupt arm control. Disable the
            # mesh path once and retain the wrist-reference fallback instead.
            self._speed_profile_object_query = None
            self._speed_profile_mesh_future = None
            print(f"[franka] object-mesh speed query failed; using wrist fallback: "
                  f"{exc!r}", flush=True)
            return None

    def _trajectory_wrist_target(self, arm_qpos: np.ndarray,
                                 warn: bool = True) -> Optional[np.ndarray]:
        """Return the bound planner's end-effector position for ``arm_qpos``.

        The cuRobo ee link is the planner wrist convention used by all pose
        plans.  Finger joints do not affect that fixed link, so the planner's
        init hand state is sufficient for FK of a generic 7-DoF arm endpoint.
        Returning ``None`` preserves the original motion behaviour if a caller
        intentionally uses this executor without a planner.
        """
        planner = self._speed_profile_planner
        motion_gen = getattr(planner, "_motion_gen", None)
        if planner is None or motion_gen is None:
            return None
        try:
            n_arm = int(getattr(planner, "_n_arm", self.arm_dof))
            init_state = np.asarray(planner._init_state, dtype=np.float32).copy()
            arm = np.asarray(arm_qpos, dtype=np.float32).reshape(-1)
            if init_state.ndim != 1 or len(init_state) < n_arm or len(arm) < n_arm:
                return None
            init_state[:n_arm] = arm[:n_arm]
            import torch
            kin = motion_gen.kinematics.get_state(
                torch.tensor(init_state, dtype=torch.float32,
                             device=planner._tensor_args.device).unsqueeze(0))
            xyz = np.asarray(kin.ee_position[0].detach().cpu().numpy(),
                             dtype=np.float64)
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                return None
            target = np.eye(4, dtype=np.float64)
            target[:3, 3] = xyz
            return target
        except Exception as exc:
            # A speed profile must never turn a valid recovery trajectory into
            # a failed motion merely because optional endpoint FK is absent.
            if warn:
                print(f"[franka] endpoint FK unavailable; using base speed: {exc!r}")
            return None

    def _live_wrist_pose(self) -> Optional[np.ndarray]:
        """Read the current physical wrist pose in the planner's frame."""
        try:
            ee_pose = np.asarray(self.arm.get_data()["position"], dtype=np.float64)
            if ee_pose.shape != (4, 4) or not np.isfinite(ee_pose).all():
                return None
            wrist = ee_pose @ self._link6_to_wrist
            return wrist if np.isfinite(wrist).all() else None
        except Exception as exc:
            print(f"[franka] live wrist pose unavailable: {exc!r}")
            return None

    def get_arm_qpos(self) -> np.ndarray:
        """Read the physical arm configuration in planner joint order."""
        return np.asarray(self.arm.get_data()["qpos"][:self.arm_dof],
                          dtype=np.float64)

    def get_hand_qpos(self) -> tuple[np.ndarray, str]:
        """Return planner-space hand state with truthful measurement provenance."""
        if self._is_stock_gripper:
            width = float(self.arm.get_data()["gripper_width"])
            q = np.asarray([np.clip(width * 0.5, 0.0, 0.04)] * 2,
                           dtype=np.float64)
            self._last_hand_qpos = q.copy()
            return q, "measured_franka_gripper_width"
        if self._is_robotiq:
            q = np.asarray(self.hand.get_data()["qpos"], dtype=np.float64)
            self._last_hand_qpos = q.copy()
            return q, "measured_robotiq_rpr"
        return (np.asarray(self._last_hand_qpos, dtype=np.float64).copy(),
                "commanded_nominal")

    def get_wrist_pose(self) -> np.ndarray:
        """Read the physical wrist pose in the planner frame."""
        wrist = self._live_wrist_pose()
        if wrist is None:
            raise RuntimeError("FR3 returned an invalid wrist pose")
        return wrist

    def follow_joint_trajectory(self, traj: np.ndarray,
                                hand_traj: Optional[np.ndarray] = None) -> None:
        """Execute an already planned full-DOF path through this arm adapter."""
        q = np.asarray(traj, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] < self.arm_dof:
            raise ValueError("joint trajectory has incompatible FR3 shape")
        self._follow(q[:, :self.arm_dof], hand_traj)

    @staticmethod
    def _pose_error(actual: np.ndarray, target: np.ndarray) -> tuple[float, float]:
        """Return translational metres and rotational radians between poses."""
        actual = np.asarray(actual, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if actual.shape != (4, 4) or target.shape != (4, 4):
            return float("inf"), float("inf")
        pos = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
        r_delta = actual[:3, :3].T @ target[:3, :3]
        cos_theta = np.clip((np.trace(r_delta) - 1.0) * 0.5, -1.0, 1.0)
        return pos, float(np.arccos(cos_theta))

    def _plan_vertical_stroke(
            self, planner, start_full: np.ndarray,
            wrist_start: np.ndarray, wrist_end: np.ndarray,
            scene_cfg: dict, include_obj_obstacle: bool, label: str,
            debug_dump_dir: Optional[str] = None,
            timing_parent_id: Optional[str] = None,
            attached_object_pose_at_start: Optional[np.ndarray] = None) -> np.ndarray:
        """Plan one Jacobian-continuation 10cm world-Z placement stroke.

        The planner owns the arm-neutral continuation and validation policy.
        This executor only supplies Franka's 10cm policy constants and, while
        carrying, the rigid payload pose at the beginning of the stroke.
        """
        traj = planner.plan_vertical_stroke(
            np.asarray(start_full, dtype=np.float32), wrist_start, wrist_end,
            expected_travel_m=PLACE_VERTICAL_TRAVEL_M,
            travel_tolerance_m=VERTICAL_STROKE_Z_TOL_M,
            scene_cfg=scene_cfg, include_obj_obstacle=include_obj_obstacle,
            label=label, debug_dump_dir=debug_dump_dir,
            timing_parent_id=timing_parent_id, timing_phase="execution",
            attached_object_pose_at_start=attached_object_pose_at_start)
        if traj is None:
            raise RuntimeError(f"{label}: 10cm vertical-stroke preflight failed")
        return np.asarray(traj)

    def _record_release_wrist_reference(self) -> None:
        """Remember the wrist location beside the object just released.

        A reset starts at this point and initially moves *away* from the
        object, so endpoint-only slowdown would otherwise start at 1.0x. The
        cached reference keeps the same distance profile active while exiting
        the object-clearance zone.
        """
        try:
            state = self.arm.get_data()
            qpos = None if state is None else state.get("qpos")
            ref = (None if qpos is None else
                   self._trajectory_wrist_target(qpos, warn=False))
            if ref is None and state is not None:
                ee_pose = np.asarray(state.get("position"), dtype=np.float64)
                if ee_pose.shape == (4, 4) and np.isfinite(ee_pose).all():
                    ref = ee_pose @ self._link6_to_wrist
            if ref is not None:
                self._last_release_wrist_reference = np.asarray(
                    ref, dtype=np.float64).copy()
        except Exception as exc:
            print(f"[franka] release proximity reference unavailable: {exc!r}")

    def _ramp_hand(self, target: np.ndarray, steps: int = 25, step_dt: float = 0.01):
        """Move the hand to ``target`` as a ramp from where it was last
        commanded. A single command is a max-speed slam on the inspire
        controller (``setspeed`` 1000), which is what makes the fingers snap
        open — the target itself is fine, the step is not."""
        target = self._clip_hand(target)
        if self._is_parallel_gripper:
            self._move_hand(target)
            return
        start = self._clip_hand(self._last_hand_action)
        if np.max(np.abs(target - start)) < 1.0:      # already there
            self._move_hand(target)
            return
        for i in range(1, steps + 1):
            t = i / steps
            self._move_hand(start * (1.0 - t) + target * t)
            time.sleep(step_dt)

    def _move_to(self, target_qpos: np.ndarray, speed_scale: Optional[float] = None,
                 threshold: float = 0.1, what: str = "move",
                 slowdown_wrist_target: Optional[np.ndarray] = None):
        """Move safely to a free-space joint target and verify arrival.

        The distance profile is object-proximity based, never destination based.
        We therefore stream a dense path only while a release/object reference
        is active (or an explicit object reference is supplied); a normal
        clear-view destination by itself does not trigger a slowdown.
        """
        ss = self.arm_speed_scale if speed_scale is None else speed_scale
        target = np.asarray(target_qpos, dtype=np.float64)[:7]
        try:
            object_refs = ([] if self._last_release_wrist_reference is None
                           else [self._last_release_wrist_reference])
            if slowdown_wrist_target is not None:
                object_refs.append(slowdown_wrist_target)
            if not object_refs:
                response = self.arm.move(target, is_servo=False, speed_scale=ss)
                if isinstance(response, dict) and response.get("type") == "error":
                    raise RuntimeError(response.get("message", "FR3 command failed"))
            else:
                state = self.arm.get_data()
                current = None if state is None else state.get("qpos")
                if current is None:
                    raise RuntimeError("FR3 state is unavailable before move")
                current = np.asarray(current, dtype=np.float64)[:7]
                # This is the same free-space joint interpolation as the
                # blocking daemon command, but made dense for live profiling.
                # Keep the nominal finite-difference velocity below joint_vmax.
                delta = float(np.max(np.abs(target - current)))
                step = max(self.joint_vmax * self.traj_dt * 0.75, 1e-4)
                n_waypoints = max(2, int(np.ceil(delta / step)) + 1)
                self._follow(
                    np.linspace(current, target, n_waypoints), speed=ss,
                    slowdown_wrist_references=object_refs)
        except Exception as e:
            raise RuntimeError(f"{what}: FR3 move command failed ({e})") from e
        if self.arm.is_error():
            self.arm.error_recovery()
        # The FR3 state PUB lags the blocking move() return by a moment, so a qpos
        # read RIGHT after move() can be stale (pre-move) → false "not at target".
        # Poll until the state settles within threshold (or time out).
        err = None
        for _ in range(30):
            time.sleep(0.05)
            data = self.arm.get_data()
            qpos = None if data is None else data.get("qpos")
            if qpos is None:
                raise RuntimeError(
                    f"{what}: FR3 state is unavailable after move. The daemon is "
                    "not receiving robot state (check its libfranka connection).")
            err = float(np.linalg.norm(np.asarray(qpos, dtype=np.float64) - target))
            if err < threshold:
                return
        raise RuntimeError(
            f"{what}: arm not at target (err={err:.3f}); "
            f"qpos={self.arm.get_data()['qpos'].round(3)}")

    def _approach_speed_scale(self, hand_mesh_distance_m: float) -> float:
        """Return the free-hand scale from nearest hand-link/mesh distance.

        The profile is 1.0 at/above 30 cm, decreases linearly to the configured
        object speed over 15--30 cm, then holds that speed inside 15 cm.
        It scales trajectory time
        playback and feedforward velocity together; joint and acceleration
        caps still apply afterwards.
        """
        distance = float(hand_mesh_distance_m)
        if not np.isfinite(distance) or distance >= APPROACH_SLOWDOWN_FAR_M:
            return 1.0
        if distance <= APPROACH_SLOWDOWN_NEAR_M:
            return self.object_safety_speed_scale
        progress = ((distance - APPROACH_SLOWDOWN_NEAR_M)
                    / (APPROACH_SLOWDOWN_FAR_M - APPROACH_SLOWDOWN_NEAR_M))
        return (self.object_safety_speed_scale
                + (1.0 - self.object_safety_speed_scale) * progress)

    def _follow(self, arm_traj: np.ndarray, hand_traj: Optional[np.ndarray] = None,
                speed: Optional[float] = None, abort_on_contact: bool = False,
                stop_wrench_z: Optional[float] = None,
                stop_wrench_delta_axis_n: Optional[float] = None,
                stop_wrench_reference_force: Optional[np.ndarray] = None,
                stop_wrench_axis: Optional[np.ndarray] = None,
                slowdown_wrist_target: Optional[np.ndarray] = None,
                slowdown_wrist_references=None,
                proximity_hand_traj: Optional[np.ndarray] = None):
        """Follow a DENSE joint trajectory SMOOTHLY (no per-waypoint stop) by
        STREAMING joint velocities — continuous motion along the cuRobo path.

        Per control tick we command the finite-difference velocity to the next
        chunk of the trajectory; because commands are sent back-to-back the arm
        never decelerates to zero between waypoints (unlike blocking ``move()``).
        ``traj_speed`` compresses the trajectory's own timing to move faster.
        ``slowdown_wrist_target`` and optional ``slowdown_wrist_references``
        activate object-proximity profiling and remain a robust fallback when
        a mesh query is unavailable.  Normally, every control tick computes
        the minimum distance from the transformed target mesh to the palm and
        every configured finger-link origin using live arm FK.  The profile is
        1.0x at 30 cm, the configured object speed at 15 cm, and linear
        between them. This covers
        grasp approach and retreat from the object just released.  While an
        object is held, the independent held-object safety cap takes
        precedence: no arm motion may exceed the configured object-safety cap.

        Reference tracking, NOT waypoint chasing. The old loop gated the target
        on arrival (advance only once the arm is within ``follow_tol``), which
        makes the arm pull its own reference: it decelerates as it closes on
        traj[k], the target then jumps ahead, it accelerates again. That
        stop-go crawl — at a fraction of the planned speed, regardless of
        ``joint_vmax`` — is the chatter. Instead:
          * the reference advances with TIME along the planned traj
            (``traj_dt`` per waypoint, scaled by ``traj_speed``), interpolated
            between waypoints, so it is continuous;
          * it is CLAMPED: if the reference would sit more than ``max_lead``
            ahead of the measured qpos it stops advancing until the arm catches
            up. This keeps the old guarantee (never drive at a far waypoint,
            never cut a corner off the collision-free path) without gating the
            velocity;
          * command = the trajectory's own velocity (feedforward) + ``pos_kp`` *
            tracking error, so steady-state motion is set by the plan, not by
            the error;
          * EMA low-pass (``vel_smooth``), and ``ctrl_dt`` (50 Hz by default)
            feeding the daemon's 1 kHz stream (10 rad/s² rate limit).

        Safety: velocities clipped to ``joint_vmax``; on a reflex (is_error) we
        zero-velocity + recover (+ abort if requested); a target that stops
        advancing for ``STALL_TICKS`` ends the stream as incomplete. The
        daemon's stream watchdog expires each setpoint after ``duration_ms``
        (up to its configured maximum) and ramps velocity to zero if no new
        command arrives. At the end we decelerate to zero; only a normally
        completed path may land on the final config with a blocking ``move()``
        when the residual exceeds ``land_tol`` (skipping it avoids a
        stream→position mode switch, which makes the clunk between segments)."""
        traj = np.atleast_2d(np.asarray(arm_traj, dtype=np.float64))[:, :7]
        self._last_stop_on_contact = False
        relative_wrench_stop = (stop_wrench_delta_axis_n is not None or
                                stop_wrench_reference_force is not None or
                                stop_wrench_axis is not None)
        if relative_wrench_stop:
            if (stop_wrench_delta_axis_n is None or
                    stop_wrench_reference_force is None or
                    stop_wrench_axis is None):
                raise ValueError(
                    "relative wrench stop needs threshold, reference and axis")
            if (not np.isfinite(stop_wrench_delta_axis_n) or
                    stop_wrench_delta_axis_n <= 0):
                raise ValueError("relative wrench stop threshold must be positive")
            wrench_reference = np.asarray(
                stop_wrench_reference_force, dtype=np.float64)
            wrench_axis = np.asarray(stop_wrench_axis, dtype=np.float64)
            axis_norm = float(np.linalg.norm(wrench_axis))
            if (wrench_reference.shape != (3,) or wrench_axis.shape != (3,) or
                    not np.all(np.isfinite(wrench_reference)) or
                    not np.all(np.isfinite(wrench_axis)) or axis_norm <= 0):
                raise ValueError(
                    "relative wrench stop needs finite 3D reference and axis")
            wrench_axis = wrench_axis / axis_norm
        else:
            wrench_reference = None
            wrench_axis = None
        n = len(traj)
        if n == 0:
            return
        speed = self.traj_speed if speed is None else float(speed)
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("trajectory speed must be a positive finite value")
        slow_targets = []
        if slowdown_wrist_target is not None:
            target = np.asarray(slowdown_wrist_target, dtype=np.float64)
            if target.shape != (4, 4) or not np.isfinite(target).all():
                raise ValueError("slowdown_wrist_target must be a finite 4x4 pose")
            slow_targets.append(("object_0", target))
        if slowdown_wrist_references is not None:
            for i, reference in enumerate(slowdown_wrist_references):
                ref = np.asarray(reference, dtype=np.float64)
                if ref.shape != (4, 4) or not np.isfinite(ref).all():
                    raise ValueError(
                        "slowdown_wrist_references must contain finite 4x4 poses")
                slow_targets.append((f"release_{i}", ref))
        proximity_hands = None
        if proximity_hand_traj is not None:
            proximity_hands = np.atleast_2d(
                np.asarray(proximity_hand_traj, dtype=np.float64))
            if (proximity_hands.ndim != 2 or len(proximity_hands) == 0
                    or not np.isfinite(proximity_hands).all()):
                raise ValueError(
                    "proximity_hand_traj must be a non-empty finite 2D array")
        idx = 0.0                                       # float reference index into traj
        k_arm = 0                                       # index the ARM has actually reached
        # A held-object motion is capped independently of endpoint distance.
        held_cap = self.object_safety_speed_scale if self._holding_object else None
        # The hard wall-clock bound and the independent no-progress detector
        # are the two meaningful termination conditions.  A third limit based
        # on interpolated waypoint count used to reject valid, slowly tracked
        # return paths even while their reference was still advancing.  That
        # happened after release when a 116-point clear-view path progressed
        # continuously at 1--2 points/s but hit the synthetic tick budget at
        # waypoint 65.  Let the measured progress run until completion or the
        # existing wall-clock/stall bound instead.
        t_start = time.time()
        deadline = t_start + self.follow_timeout_s
        t_last_print = t_start
        idx_at_print, t_prev_print, ticks_at_print = 0.0, t_start, 0
        ticks = 0
        dq_prev = np.zeros(7)                           # EMA state (starts from rest)
        last_idx, last_prog_tick = 0.0, 0
        STALL_TICKS = int(2.5 / self.ctrl_dt)
        wrist_distance_m = None
        wrist_distance_frame = None
        wrist_distance_reference = None
        profile_scale = 1.0
        effective_speed = speed
        incomplete_reason = None
        stream_stop_error = None
        if held_cap is not None:
            print(f"[franka] held-object speed cap: {held_cap:.2f}x", flush=True)
        try:
            last_tick_started = None
            while True:
                ticks += 1
                tick_started = time.monotonic()
                tick_dt = (self.ctrl_dt if last_tick_started is None else
                           min(max(tick_started - last_tick_started,
                                   self.ctrl_dt), 2.0 * self.ctrl_dt))
                last_tick_started = tick_started
                now = time.time()
                if now > deadline:
                    print(f"[franka] follow TIMEOUT after {self.follow_timeout_s:.0f}s "
                          f"at waypoint {int(idx)}/{n} — stopping")
                    incomplete_reason = "timeout"
                    break
                arm_state = self.arm.get_data()
                cur = np.asarray(arm_state["qpos"][:7], dtype=np.float64)
                profile_scale = 1.0
                wrist_distance_m = None
                wrist_distance_frame = None
                wrist_distance_reference = None
                if slow_targets and held_cap is None:
                    hand_qpos = (
                        None if proximity_hands is None else
                        proximity_hands[min(k_arm, len(proximity_hands) - 1)])
                    mesh_distance = self._hand_mesh_distance(cur, hand_qpos)
                    if mesh_distance is not None:
                        wrist_distance_m, nearest_link = mesh_distance
                        wrist_distance_frame = "planner_fk_mesh"
                        wrist_distance_reference = f"hand:{nearest_link}"
                    else:
                        # Mesh proximity is the normal path.  Preserve the old
                        # wrist-to-reference metric only as a fail-operational
                        # fallback when a planning mesh/FK query is unavailable.
                        wrist_now = self._trajectory_wrist_target(cur, warn=False)
                        if wrist_now is not None:
                            wrist_distance_frame = "planner_fk_wrist_fallback"
                        else:
                            ee_pose = np.asarray(arm_state.get("position"),
                                                 dtype=np.float64)
                            if (ee_pose.shape == (4, 4)
                                    and np.isfinite(ee_pose).all()):
                                wrist_now = ee_pose @ self._link6_to_wrist
                                wrist_distance_frame = "physical_wrist_fallback"
                        if wrist_now is not None:
                            wrist_distance_reference, wrist_distance_m = min(
                                ((label, float(np.linalg.norm(
                                    wrist_now[:3, 3] - ref[:3, 3])))
                                 for label, ref in slow_targets),
                                key=lambda item: item[1])
                    if wrist_distance_m is not None:
                        profile_scale = self._approach_speed_scale(wrist_distance_m)
                # The object-held policy is an absolute cap, not a second
                # multiplier.  Thus every carry/lift/reorient/descent is at
                # most the shared object-safety scale, while the distance rule controls every free-hand
                # approach/retract/clear-view move exactly as specified.
                effective_speed = (min(speed, held_cap)
                                   if held_cap is not None
                                   else speed * profile_scale)
                d_idx = effective_speed * tick_dt / self.traj_dt
                if now - t_last_print >= self.follow_log_every_s:
                    t_last_print = now
                    # ref_rate vs the nominal d_idx/ctrl_dt tells you whether the
                    # max_lead clamp is throttling (ref_rate well below nominal =
                    # the arm cannot keep up = stop-go). Tune traj_speed to match.
                    slowdown_text = ("" if wrist_distance_m is None else
                                     f" proximity={wrist_distance_m * 100:.1f}cm "
                                     f"profile={profile_scale:.2f} "
                                     f"frame={wrist_distance_frame} "
                                     f"ref={wrist_distance_reference}")
                    held_text = ("" if held_cap is None else
                                 f" held_cap={held_cap:.2f}")
                    print(f"  [follow] {now - t_start:5.1f}s  ref {int(idx)}/{n}  "
                          f"hand_idx {k_arm}/{n}  "
                          f"ref_err={np.linalg.norm(traj[int(idx)] - cur):.3f}  "
                          f"ctrl={(ticks - ticks_at_print) / (now - t_prev_print):.0f}Hz "
                          f"ref_rate={(idx - idx_at_print) / (now - t_prev_print):.0f}/s "
                          f"(nominal {effective_speed / self.traj_dt:.0f}/s){slowdown_text}"
                          f"{held_text}",
                          flush=True)
                    idx_at_print, t_prev_print, ticks_at_print = idx, now, ticks
                # Advance the reference in time if the next point is near the
                # arm. If the arm is already near a later point, catch up at
                # the normal rate. An off-path arm still holds the reference.
                previous_idx = idx
                idx = advance_reference_index(
                    traj, cur, idx, d_idx, self.max_lead)
                k = int(idx)
                frac = idx - k
                # Keep the hand on the measured arm's closest path point.  A
                # sequential tolerance check can become stranded behind the
                # moving arm and then jump the fingers at the path endpoint.
                k_arm = measured_path_index(traj, cur, k_arm, idx)
                ref = (traj[k] if k >= n - 1
                       else traj[k] * (1.0 - frac) + traj[k + 1] * frac)
                err = ref - cur
                if idx >= n - 1 and np.linalg.norm(traj[-1] - cur) < self.follow_tol:
                    break                               # reached final waypoint
                # STALL: the reference hasn't advanced in a while -> the arm is
                # stuck (reflex, unreachable target). Stop instead of spinning.
                if idx > last_idx + 1e-9:
                    last_idx, last_prog_tick = idx, ticks
                elif ticks - last_prog_tick > STALL_TICKS:
                    print(f"[franka] follow stalled at waypoint {k}/{n} "
                          f"(err={np.linalg.norm(err):.3f}) — stopping")
                    incomplete_reason = "stalled reference"
                    break
                # Feedforward = the planned trajectory's own joint velocity at
                # the reference; P term only corrects the tracking error.
                # Once the reference is clamped, feedforward must stop too.
                # Otherwise it drives past the frozen reference until the
                # position term cancels it, as in the 2026-10-20 transfer.
                v_ff = ((traj[k + 1] - traj[k]) *
                        ((idx - previous_idx) / tick_dt)
                        if k < n - 1 and idx > previous_idx else np.zeros(7))
                dq = v_ff + self.pos_kp * err
                m = float(np.max(np.abs(dq)))
                if m > self.joint_vmax:
                    dq = dq * (self.joint_vmax / m)     # proportional cap (keep direction)
                # EMA low-pass — the cap is applied first so the blend of two
                # capped commands stays within the cap.
                retention = velocity_retention(self.vel_smooth, tick_dt)
                dq = retention * dq_prev + (1.0 - retention) * dq
                # HARD acceleration limit. The EMA only softens a step, it does
                # not bound it, and the daemon's own limiter is 10 rad/s^2 — so
                # any jump in the command reaches the joints as a jolt. Bound the
                # per-tick change instead.
                d_max = self.accel_max * tick_dt
                dq = dq_prev + np.clip(dq - dq_prev, -d_max, d_max)
                dq_prev = dq
                self.arm.set_joint_velocity(
                    dq, duration_ms=stream_command_validity_ms(self.ctrl_dt))
                if hand_traj is not None and not self._is_parallel_gripper:
                    hand_cmd = self._clip_hand(
                        hand_traj[min(k_arm, len(hand_traj) - 1)])
                    self.hand.move(hand_cmd)
                    self._last_hand_action = hand_cmd
                if stop_wrench_z is not None or relative_wrench_stop:
                    force = np.asarray(arm_state["wrench"][:3], dtype=np.float64)
                    wrench_value = (
                        float(np.dot(force - wrench_reference, wrench_axis))
                        if relative_wrench_stop else float(force[2]))
                    wrench_threshold = (stop_wrench_delta_axis_n
                                        if relative_wrench_stop
                                        else stop_wrench_z)
                    if abs(wrench_value) > wrench_threshold:
                        label = ("delta_force_axis" if relative_wrench_stop
                                 else "wrench_z")
                        print(f"[franka] contact {label}={wrench_value:.1f}N "
                              "— stop descent")
                        self._last_stop_on_contact = True
                        return                          # stop here (no final land)
                if self.arm.is_error():
                    self.arm.set_joint_velocity(np.zeros(7), duration_ms=50)
                    self.arm.error_recovery()
                    if abort_on_contact:
                        raise ContactAbort(
                            f"collision reflex during motion near waypoint {k}/{n}")
                    print("[franka] arm reflex during motion — recovered")
                # Keep command starts at the requested control period.  A full
                # ctrl_dt sleep adds state/FK/ZMQ work to every tick and
                # silently slows both near-object and held-object motion.
                time.sleep(max(0.0, self.ctrl_dt -
                               (time.monotonic() - tick_started)))
        finally:
            print(f"  [follow] loop exit at ref {int(idx)}/{n} "
                  f"({time.time() - t_start:.1f}s) — decelerating", flush=True)
            self.arm.set_joint_velocity(np.zeros(7), duration_ms=100)   # decelerate
            time.sleep(0.08)
            # END THE STREAM. The daemon's velocity stream holds g_robot_mutex
            # for the whole robot_.control() call, and commands that do NOT stop
            # the stream first (set_collision_behavior, set_load, set_ee) then
            # block on that mutex until the ZMQ timeout. Zero velocity is not
            # enough — streaming_active_ stays true.
            try:
                print("  [follow] stop_streaming ...", flush=True)
                response = self.arm.stop_streaming()
                if not isinstance(response, dict) or response.get("type") != "success":
                    stream_stop_error = f"daemon response: {response!r}"
                    print(f"[franka] stop_streaming failed: {stream_stop_error}",
                          flush=True)
                else:
                    print("  [follow] stop_streaming done", flush=True)
            except Exception as e:
                stream_stop_error = repr(e)
                print(f"[franka] stop_streaming failed: {e!r}", flush=True)
            # A deliberate wrench stop returns from inside the try block;
            # reject a failed daemon stop here before its caller can ascend.
            if stream_stop_error is not None and self._last_stop_on_contact:
                raise RuntimeError(f"FR3 stream stop failed: {stream_stop_error}")
        if stream_stop_error is not None:
            raise RuntimeError(f"FR3 stream stop failed: {stream_stop_error}")
        # A timeout or stalled reference did not traverse the planned path.
        # The old fall-through ramped the hand and made a direct blocking move
        # to the final joint target, potentially cutting across that path.
        if incomplete_reason is not None:
            raise RuntimeError(
                f"FR3 stream incomplete ({incomplete_reason}) at "
                f"waypoint {int(idx)}/{n}")
        # Finish the hand on the trajectory's LAST config. The loop exits on the
        # reference index but the hand follows the arm's measured index, so a
        # normal exit can leave k_arm short of the end — without this the fingers
        # stop at a mid-trajectory shape. Deliberately placed after the try
        # block: a ContactAbort must NOT drive the fingers any further.
        if hand_traj is not None and not self._is_parallel_gripper:
            self._ramp_hand(hand_traj[-1])
        # Land on the final config only if the stream left a real residual —
        # a blocking move() tears down the velocity stream and starts a position
        # generator, and that mode switch is the jolt at each segment boundary.
        resid = float(np.linalg.norm(
            np.asarray(self.arm.get_data()["qpos"][:7], dtype=np.float64) - traj[-1]))
        if resid > self.land_tol:
            # BLOCKING: the daemon's servo_joint_position runs up to 25s (Python
            # waits up to 30s), and it prints nothing — so bracket it.
            print(f"  [follow] landing blocking move (resid={resid:.3f}) ...",
                  flush=True)
            t_land = time.time()
            # Apply the current endpoint profile / held-object cap to the
            # occasional final blocking correction too.  Without this, a
            # correctly slowed move could finish its last residual at base
            # speed.
            landing_speed = min(
                self.arm_speed_scale,
                max(float(effective_speed), 1e-3),
            )
            self.arm.move(traj[-1], is_servo=False, speed_scale=landing_speed)
            print(f"  [follow] landed ({time.time() - t_land:.1f}s)", flush=True)
        else:
            print(f"  [follow] done (resid={resid:.3f}, no landing move)", flush=True)

    # ── public API ─────────────────────────────────────────────────────────

    def start_recording(self, save_dir: str):
        import os
        os.makedirs(save_dir, exist_ok=True)
        if not self._is_parallel_gripper or self._is_robotiq:
            self.hand.start(os.path.join(save_dir, "hand"))
        self.arm.start(os.path.join(save_dir, "arm"))

    def stop_recording(self):
        controllers = ((self.arm,) if self._is_stock_gripper
                       else (self.arm, self.hand))
        for ctrl in controllers:
            if (getattr(ctrl, "save_path", None) is not None
                    or getattr(ctrl, "capture_path", None) is not None):
                ctrl.stop()

    def home(self, clear_view: bool = False):
        """Move to FR3_INIT (approach-ready) or the clear-view pose (arm out of
        the cameras' view of the object) and open the hand. Free-space blocking
        move. Call ``home(clear_view=True)`` BEFORE perception so the arm does
        not occlude the object."""
        self._log("clear_view" if clear_view else "init")
        self._move_hand(self._convert(self._hand_init))
        self._last_hand_qpos = self._hand_init.copy()
        # ``home`` explicitly opens the hand before moving; no held-object
        # speed cap remains after that command.
        self._holding_object = False
        target = self._clear_view if clear_view else self._arm_init
        if clear_view and self.streaming_clear_view_home:
            state = self.arm.get_data()
            current = None if state is None else state.get("qpos")
            if current is None:
                raise RuntimeError("home: FR3 state unavailable before clear view")
            current = np.asarray(current, dtype=np.float64)[:7]
            delta = float(np.max(np.abs(target - current)))
            waypoint_count = max(2, int(np.ceil(delta / 0.005)) + 1)
            previous_land_tol = self.land_tol
            self.land_tol = math.inf
            try:
                self._follow(
                    np.linspace(current, target, waypoint_count),
                    speed=self.clear_view_stream_speed)
            finally:
                self.land_tol = previous_land_tol
            final = self.arm.get_data()
            final_q = None if final is None else final.get("qpos")
            if (final_q is None or
                    np.max(np.abs(np.asarray(final_q)[:7] - target)) > 0.04):
                raise RuntimeError("home: streamed clear-view move did not complete")
        else:
            self._move_to(target, what="home")
        self._last_release_wrist_reference = None
        self._pending_post_release_retract = None

    def execute(self, plan_result: PlanResult, planner=None, scene_cfg=None,
                lift_height: float = 0.10, skip_lift: bool = False,
                debug_dump_dir: Optional[str] = None,
                lift_traj_override: Optional[np.ndarray] = None,
                start_from_current: bool = False):
        """init -> approach -> pregrasp -> grasp -> squeeze -> lift.
        (mirrors real.py execute). Returns the squeezed hand action or None.

        ``debug_dump_dir`` / ``lift_traj_override`` exist so run_auto can drive
        this executor with the same call it makes for the xarm: the override is
        the lift trajectory the viz already planned (so what the user previewed
        is what runs), and the dump dir receives the Jacobian-stroke request
        and validation artifacts.

        ``start_from_current`` is for a continuous loop whose planner was
        seeded with measured joints. It skips the legacy return to ``FR3_INIT``
        so a verified empty-grasp retry stays local to the object."""
        if not plan_result.success:
            print("[franka] plan failed — nothing to execute")
            return None
        if planner is not None:
            self.set_speed_profile_planner(planner)
        self.set_speed_profile_object(scene_cfg)

        execute_started = time.perf_counter()
        self.state_timestamps = []
        self.last_execute_timing = new_pickup_timing()
        pickup_trace_id = (self._timing_recorder.begin(
            phase="execution", kind="motion", name="pickup_and_lift")
            if self._timing_recorder is not None else None)
        traj = np.asarray(plan_result.traj)
        pg_hand = self._convert(plan_result.pregrasp_pose)
        g_hand = self._convert(plan_result.grasp_pose)

        # 1. Legacy trials start from FR3_INIT. Continuous retries have a
        # trajectory from the measured state and must not silently undo that.
        self._log("current_start" if start_from_current else "init")
        if not start_from_current:
            t_init = time.perf_counter()
            self._move_to(self._arm_init, what="execute-init")
            self.last_execute_timing["init_motion_s"] = round(
                time.perf_counter() - t_init, 3)
        if self._is_parallel_gripper:
            # Keep the jaws open before and throughout the arm approach.  The
            # stock gripper is not a per-waypoint finger-servo device.
            self._move_hand(pg_hand)

        # 2. Approach — stream the planned arm path; hand follows the plan's hand
        #    columns.  Slow only this final approach based on the live
        #    nearest hand-link-to-object-mesh distance.  Abort (don't grasp)
        #    if the reflex trips.
        self._log("approach")
        print("[franka] approach speed profile: 1.00x at >=30cm, linear to "
              f"{self.object_safety_speed_scale:.2f}x at 15cm, then "
              f"{self.object_safety_speed_scale:.2f}x", flush=True)
        hand_traj = np.array([self._convert(traj[i, 7:]) for i in range(len(traj))])
        t_approach = time.perf_counter()
        self._follow(traj[:, :7], hand_traj, abort_on_contact=True,
                     slowdown_wrist_target=plan_result.wrist_se3,
                     proximity_hand_traj=traj[:, 7:])
        self.last_execute_timing["approach_motion_s"] = round(
            time.perf_counter() - t_approach, 3)

        # 3. Pregrasp
        self._log("pregrasp")
        t_pregrasp = time.perf_counter()
        self._move_hand(pg_hand)
        self.last_execute_timing["pregrasp_motion_s"] = round(
            time.perf_counter() - t_pregrasp, 3)
        self._last_hand_qpos = np.asarray(plan_result.pregrasp_pose, dtype=np.float64)

        # 4. Grasp — ramp pregrasp -> grasp for a controlled close.
        self._log("grasp")
        t_grasp = time.perf_counter()
        if self._is_parallel_gripper:
            measured_grasp_q = self._close_parallel_gripper()
            self._require_parallel_grasp_contact()
        else:
            for i in range(1, 51):
                t = i / 50.0
                self._move_hand(pg_hand * (1 - t) + g_hand * t)
                time.sleep(0.01)
        self.last_execute_timing["grasp_motion_s"] = round(
            time.perf_counter() - t_grasp, 3)

        # 5. Squeeze
        self._log("squeeze")
        t_squeeze = time.perf_counter()
        s_hand = (measured_grasp_q if self._is_parallel_gripper else g_hand)
        for i in range(0 if self._is_parallel_gripper else self.squeeze_level * 5):
            # clipped here (not only inside _move_hand) because s_hand is
            # RETURNED and then held for the whole lift / place descent — an
            # out-of-range value would persist through both.
            s_hand = self._clip_hand(g_hand * (1 + i / 5.0) - pg_hand * (i / 5.0))
            self._move_hand(s_hand)
            time.sleep(0.02)
        self.last_execute_timing["squeeze_motion_s"] = round(
            time.perf_counter() - t_squeeze, 3)
        # squeeze overshoots grasp; grasp_pose is the closest planner-representable
        # config, so that is what reset should plan the retract from.
        if not self._is_parallel_gripper:
            self._last_hand_qpos = np.asarray(
                plan_result.grasp_pose, dtype=np.float64)
        self._holding_object = True

        if skip_lift:
            self._log("squeeze_done")
            finish_pickup_timing(self.last_execute_timing, execute_started)
            if pickup_trace_id is not None:
                self._timing_recorder.end(pickup_trace_id, outcome="success", lift="skipped")
            return s_hand

        # 6. Lift — replay a candidate preflight only if the measured arm and
        #    hand state still match the model used for collision planning.
        #    Both arms deliberately refuse Cartesian/lateral fallback here.
        self._log("lift")
        preflight = getattr(plan_result, "lift_preflight", None)
        traj_lift = None
        if preflight is not None:
            t_lift_check = time.perf_counter()
            live_hand_qpos, hand_state_source = self.get_hand_qpos()
            start_check = check_lift_start(
                self.get_arm_qpos(), preflight.start_full_qpos,
                arm_dof=self.arm_dof, live_hand_qpos=live_hand_qpos)
            self.last_execute_timing.update({
                "lift_start_max_abs_rad": round(start_check.max_abs_rad, 4),
                "lift_start_l2_rad": round(start_check.l2_rad, 4),
                "lift_start_hand_checked": start_check.hand_checked,
                "lift_start_hand_accepted": start_check.hand_accepted,
                "lift_start_hand_max_abs": round(start_check.hand_max_abs, 4),
                "lift_start_hand_l2": round(start_check.hand_l2, 4),
                "lift_start_hand_source": hand_state_source,
            })
            self.last_execute_timing["lift_start_check_s"] = round(
                time.perf_counter() - t_lift_check, 3)
            if start_check.accepted:
                traj_lift = np.asarray(
                    lift_traj_override if lift_traj_override is not None
                    else preflight.traj)
                self.last_execute_timing["lift_plan_source"] = (
                    "precomputed" if lift_traj_override is not None
                    else "candidate_preflight")
            else:
                self.last_execute_timing["lift_plan_source"] = (
                    "live_replan_both_mismatch" if not start_check.hand_accepted
                    and not (start_check.max_abs_rad <= 0.12 and start_check.l2_rad <= 0.20)
                    else ("live_replan_hand_mismatch" if not start_check.hand_accepted
                          else "live_replan_arm_mismatch"))

        if traj_lift is None and preflight is None and lift_traj_override is not None:
            # Compatibility for standalone scripts which build PlanResult by
            # hand.  The normal pipeline always supplies LiftPreflight.
            traj_lift = np.asarray(lift_traj_override)
            self.last_execute_timing["lift_plan_source"] = "legacy_override"

        if traj_lift is None:
            if planner is None or scene_cfg is None:
                raise LiftExecutionError(
                    "no validated lift trajectory and no planner/scene for a "
                    "live replan; holding the object")
            live_hand_qpos, hand_state_source = self.get_hand_qpos()
            self.last_execute_timing.setdefault("lift_start_hand_source", hand_state_source)
            start_full = np.concatenate([
                self.get_arm_qpos().astype(np.float32),
                np.asarray(live_hand_qpos, dtype=np.float32)])
            print("[franka] lift preflight start drifted; replanning from live q ...",
                  flush=True)
            t_lift_plan = time.perf_counter()
            try:
                live_preflight = planner.plan_lift_preflight(
                    start_full, scene_cfg, lift_h=lift_height,
                    timing_parent_id=pickup_trace_id, timing_phase="execution")
            except Exception as exc:
                raise LiftExecutionError(
                    f"live lift replan raised {exc!r}; holding the object") from exc
            self.last_execute_timing["lift_runtime_replan_s"] = round(
                time.perf_counter() - t_lift_plan, 3)
            if live_preflight is None:
                raise LiftExecutionError(
                    "live lift replan failed; refusing Cartesian or lateral "
                    "fallback while the object is held")
            traj_lift = live_preflight.traj

        hold = np.tile(s_hand, (len(traj_lift), 1))
        print(f"[franka] held-object speed scale: {self.object_safety_speed_scale:.2f} "
              "(lift)", flush=True)
        t_lift_motion = time.perf_counter()
        self.follow_joint_trajectory(traj_lift, hold)
        self.last_execute_timing["lift_motion_s"] = round(
            time.perf_counter() - t_lift_motion, 3)
        self._log("lift_done")
        finish_pickup_timing(self.last_execute_timing, execute_started)
        if pickup_trace_id is not None:
            self._timing_recorder.end(
                pickup_trace_id, outcome="success",
                lift_plan_source=self.last_execute_timing.get("lift_plan_source"))
        return s_hand

    def execute_lift(self, lift_traj, hold_hand):
        """Joint-space lift: follow a pre-planned qpos trajectory (mirrors real.py)."""
        self._log("lift")
        # This public helper is only valid after a grasp closure.  Mark it
        # explicitly so standalone recovery callers receive the same cap.
        self._holding_object = True
        hold = np.tile(np.asarray(hold_hand, dtype=float), (len(lift_traj), 1))
        self.follow_joint_trajectory(np.asarray(lift_traj), hold)
        self._log("lift_done")

    def _release_ramp(self, pg_hand, g_hand, slow_factor: float = 1.0,
                      open_to_init: bool = False):
        """Reverse squeeze -> grasp -> pregrasp, then STOP (real.py
        ``_release_auto``). Opening ends at PREGRASP: that is the last config
        the plan guarantees is collision-free around the object, and reset then
        retracts with the hand held there.

        ``open_to_init=True`` continues pregrasp -> hand_init as a further ramp.
        Never send that as a single command — the inspire controller runs at
        ``setspeed`` 1000, so one step is a max-speed slam."""
        if self._is_parallel_gripper:
            self._move_hand(self._hand_init if open_to_init else pg_hand)
            return
        sl = self.squeeze_level
        # reverse squeeze (same step rate as the squeeze ramp)
        for i in range(sl * 5):
            s_hand = g_hand * (sl - i / 5) - pg_hand * (sl - 1 - i / 5)
            self._move_hand(s_hand)
            time.sleep(0.02 * slow_factor)
        # interpolated open ramp grasp -> pregrasp (mirrors the close ramp)
        n_open_steps = 50
        for i in range(1, n_open_steps + 1):
            t = i / n_open_steps
            self._move_hand(g_hand * (1 - t) + pg_hand * t)
            time.sleep(0.01 * slow_factor)
        if not open_to_init:
            return
        # continue pregrasp -> hand_init so the fingers actually clear the object
        init_hand = self._convert(self._hand_init)
        for i in range(1, n_open_steps + 1):
            t = i / n_open_steps
            self._move_hand(pg_hand * (1 - t) + init_hand * t)
            time.sleep(0.01 * slow_factor)

    def place(self, plan_result: Optional[PlanResult] = None, planner=None,
              scene_cfg=None, grasp_wrist=None, hand_qpos=None,
              pregrasp_qpos=None, lift_height: float = PLACE_VERTICAL_TRAVEL_M,
              debug_dump_dir: Optional[str] = None,
              use_current_wrist: bool = False,
              z_force_thresh: float = 12.0,
              placement_wrist: Optional[np.ndarray] = None,
              preplace_traj: Optional[np.ndarray] = None,
              preplace_wrist_target: Optional[np.ndarray] = None) -> dict:
        """Place through a mandatory 10 cm vertical down/up clearance.

        Target = the PLANNED grasp wrist (base_link) pose (``grasp_wrist`` =
        plan_result.wrist_se3) — i.e. exactly the object's resting spot on the
        table, which was collision-free at grasp time. Before descending, the
        wrist is planned to exactly 10 cm above that target. The second planned
        segment preserves wrist x/y/orientation and lowers exactly 10 cm; only
        after it finishes may the hand release. The matching 10 cm
        post-release lift and the following retract are also preflighted here
        and the lift runs immediately after release.

        When ``preplace_traj`` and ``preplace_wrist_target`` describe the
        trajectory just executed by the held-object reposition stage, and the
        real wrist is already at this place-high pose, its physical replay is
        skipped.  The descent, post-release lift and retract remain preflighted
        here; a stale/mismatched endpoint falls back to a fresh pre-place plan.

        We do NOT compute a target from ``O_T_EE @ link6_to_wrist`` (that
        double-applied the hand offset and drove the goal into the table).
        All arm movement is joint-space (general transfers use
        ``plan_pose_constrained``/``plan_cartesian_pose``; pure vertical
        clearance uses ``plan_vertical_stroke``); FR3 Cartesian commands are
        intentionally not used.

        ``plan_result`` is first so run_auto's ``executor.place(result, ...)``
        call works unchanged for both arms; the explicit ``grasp_wrist`` /
        ``hand_qpos`` / ``pregrasp_qpos`` keywords still win when given.

        The release wrist must always be explicit. Inferring it from the live
        carry height is unsafe when the carry height differs from 10 cm.

        Returns a place_info dict (``descended`` / ``target`` /
        ``stopped_on_contact``) in the same shape as real.py's place, which
        run_auto reads for its early-contact check."""
        # ``placement_wrist`` is the arm-neutral runner contract.  Keep the
        # older ``grasp_wrist`` keyword for standalone scripts.
        if placement_wrist is not None:
            if grasp_wrist is not None and not np.allclose(
                    placement_wrist, grasp_wrist, atol=1e-6):
                raise ValueError("place received conflicting placement wrists")
            grasp_wrist = placement_wrist
        self._log("place")
        place_started = time.perf_counter()
        place_timing = new_place_timing()
        self.last_place_timing = place_timing
        place_trace_id = (self._timing_recorder.begin(
            phase="execution", kind="motion", name="place")
            if self._timing_recorder is not None else None)

        def _finalize_place_timing() -> dict:
            result = finish_place_timing(place_timing, place_started)
            if place_trace_id is not None:
                self._timing_recorder.end(place_trace_id, outcome="success")
            return result
        self._pending_post_release_retract = None
        if planner is not None:
            self.set_speed_profile_planner(planner)
        if plan_result is not None:
            if grasp_wrist is None:
                grasp_wrist = plan_result.wrist_se3
            if hand_qpos is None:
                hand_qpos = plan_result.grasp_pose
            if pregrasp_qpos is None:
                pregrasp_qpos = plan_result.pregrasp_pose

        def _release():
            """Ramp squeeze -> grasp -> pregrasp and STOP there. Falls back to a
            single hand_init command only when the caller gave no finger configs."""
            if pregrasp_qpos is None or hand_qpos is None:
                self._ramp_hand(self._convert(self._hand_init))
                self._last_hand_qpos = self._hand_init.copy()
            else:
                self._release_ramp(self._convert(np.asarray(pregrasp_qpos, dtype=np.float64)),
                                   self._convert(np.asarray(hand_qpos, dtype=np.float64)))
                # opened only as far as pregrasp — reset plans its retract from
                # exactly this config and holds the fingers there
                self._last_hand_qpos = np.asarray(pregrasp_qpos, dtype=np.float64)
            self._record_release_wrist_reference()
            self._holding_object = False

        if planner is None or grasp_wrist is None:
            raise RuntimeError(
                "place requires planner and an explicit release wrist; "
                "refusing an unplanned release")
        if use_current_wrist:
            raise RuntimeError(
                "use_current_wrist is unsafe for fixed 10cm placement; "
                "pass the explicit table-height grasp_wrist instead")
        wrist_low = np.asarray(grasp_wrist, dtype=np.float64).copy()  # release pose

        # Pre-place point: every release is approached from exactly 10 cm
        # above, irrespective of the grasp lift or transfer height.
        wrist_high = wrist_low.copy()
        wrist_high[2, 3] += PLACE_VERTICAL_TRAVEL_M
        hand = (np.asarray(hand_qpos, dtype=np.float32) if hand_qpos is not None
                else np.zeros(6, dtype=np.float32))
        start_full = np.concatenate([
            np.asarray(self.arm.get_data()["qpos"][:7], dtype=np.float32), hand])

        # The general run_auto/rotate transfer may already have reached this
        # exact pose.  Avoid re-planning and replaying a second broad 7-DoF
        # route merely to correct the follower's millimetre-scale residual.
        # Do not trust a nominal target alone: both the supplied target and
        # the *live* wrist must agree with the fixed place-high pose.
        preplace_reused = False
        supplied_preplace = None
        if preplace_traj is not None and preplace_wrist_target is not None:
            candidate_traj = np.asarray(preplace_traj, dtype=np.float64)
            candidate_target = np.asarray(preplace_wrist_target, dtype=np.float64)
            target_pos_err, target_rot_err = self._pose_error(
                candidate_target, wrist_high)
            live_wrist = self._live_wrist_pose()
            live_pos_err, live_rot_err = (
                self._pose_error(live_wrist, wrist_high)
                if live_wrist is not None else (float("inf"), float("inf")))
            if (candidate_traj.ndim == 2 and len(candidate_traj) > 0
                    and candidate_traj.shape[1] >= 7
                    and np.isfinite(candidate_traj[:, :7]).all()
                    and target_pos_err <= PREPLACE_REUSE_POS_TOL_M
                    and target_rot_err <= PREPLACE_REUSE_ROT_TOL_RAD
                    and live_pos_err <= PREPLACE_REUSE_POS_TOL_M
                    and live_rot_err <= PREPLACE_REUSE_ROT_TOL_RAD):
                supplied_preplace = candidate_traj
                preplace_reused = True
                print("[franka] pre-place already reached by reposition; "
                      "skipping duplicate transfer", flush=True)
            else:
                print("[franka] reposition endpoint differs from place-high "
                      f"(target={target_pos_err * 1000:.1f}mm/"
                      f"{np.degrees(target_rot_err):.1f}deg, "
                      f"live={live_pos_err * 1000:.1f}mm/"
                      f"{np.degrees(live_rot_err):.1f}deg); "
                      "using a fresh pre-place plan", flush=True)

        # Preflight BOTH arm segments before the arm starts toward the table.
        # ``preplace`` may take any collision-free route while holding the
        # object; ``descend`` is constrained to retain its x/y/orientation so
        # the final 10 cm motion is perpendicular to the table.
        if preplace_reused:
            preplace_traj = supplied_preplace
        else:
            print(f"[franka] planning pre-place point (+{PLACE_VERTICAL_TRAVEL_M * 100:.0f}cm) ...",
                  flush=True)
            t_preplace_plan = time.perf_counter()
            preplace_traj = planner.plan_cartesian_pose(
                start_full, wrist_high,
                scene_cfg=scene_cfg, include_obj_obstacle=False,
                debug_dump_dir=debug_dump_dir, timing_parent_id=place_trace_id,
                timing_phase="execution")
            place_timing["preplace_plan_s"] = round(
                time.perf_counter() - t_preplace_plan, 3)
            if preplace_traj is None:
                raise RuntimeError(
                    "pre-place (+10cm) preflight failed; object remains held")
        descend_start = np.concatenate([preplace_traj[-1, :7], hand])
        T_obj_grasp = cart2se3(scene_cfg["mesh"]["target"]["pose"])
        T_obj_in_wrist = np.linalg.inv(plan_result.wrist_se3) @ T_obj_grasp
        object_at_descend_start = planner.fk_wrist(descend_start) @ T_obj_in_wrist
        print(f"[franka] planning perpendicular place descent (-{PLACE_VERTICAL_TRAVEL_M * 100:.0f}cm) ...",
              flush=True)
        t_descend_plan = time.perf_counter()
        descend_traj = self._plan_vertical_stroke(
            planner, descend_start, wrist_high, wrist_low, scene_cfg,
            include_obj_obstacle=False, label="place descent",
            debug_dump_dir=debug_dump_dir, timing_parent_id=place_trace_id,
            attached_object_pose_at_start=object_at_descend_start)
        place_timing["descend_plan_s"] = round(
            time.perf_counter() - t_descend_plan, 3)

        # Before releasing, also prove that the open hand can rise straight
        # back by 10cm and subsequently retract around the object at its new
        # resting pose. No part of this release-side chain is planned after the
        # object has been let go.
        if plan_result is None or scene_cfg is None:
            raise RuntimeError(
                "place requires plan_result and scene_cfg to preflight the "
                "post-release 10cm lift")
        released = wrist_low @ T_obj_in_wrist
        placed_scene = dict(scene_cfg)
        placed_scene["mesh"] = dict(scene_cfg.get("mesh", {}))
        placed_scene["mesh"]["target"] = dict(scene_cfg["mesh"]["target"])
        placed_scene["mesh"]["target"]["pose"] = se32cart(released).tolist()
        # From the instant after release onward, proximity must be measured to
        # this new physical resting pose, not to the pre-grasp perception pose.
        self.set_speed_profile_object(placed_scene)
        post_release_hand = (
            np.asarray(pregrasp_qpos, dtype=np.float32)
            if pregrasp_qpos is not None else self._hand_init.astype(np.float32))
        post_start = np.concatenate([
            np.asarray(descend_traj[-1, :7], dtype=np.float32),
            post_release_hand,
        ])
        print(f"[franka] planning post-release perpendicular lift (+{PLACE_VERTICAL_TRAVEL_M * 100:.0f}cm) ...",
              flush=True)
        t_post_lift_plan = time.perf_counter()
        post_lift_traj = self._plan_vertical_stroke(
            planner, post_start, wrist_low, wrist_high, placed_scene,
            include_obj_obstacle=True, label="post-release place lift",
            debug_dump_dir=debug_dump_dir, timing_parent_id=place_trace_id)
        place_timing["post_release_lift_plan_s"] = round(
            time.perf_counter() - t_post_lift_plan, 3)
        print("[franka] planning retract after post-release lift ...", flush=True)
        t_retract_plan = time.perf_counter()
        retract_traj = planner.plan_js_to_init(
            placed_scene, post_lift_traj[-1, :7],
            start_hand_qpos=post_release_hand,
            goal_arm_qpos=self.retract_goal[:7])
        place_timing["retract_plan_s"] = round(
            time.perf_counter() - t_retract_plan, 3)
        if retract_traj is None:
            raise RuntimeError(
                "post-release retract preflight failed; object remains held")

        if not preplace_reused:
            print(f"[franka] pre-place held-object cap: {self.object_safety_speed_scale:.2f}x",
                  flush=True)
            t_preplace_motion = time.perf_counter()
            self._follow(preplace_traj[:, :7], speed=1.0)
            place_timing["preplace_motion_s"] = round(
                time.perf_counter() - t_preplace_motion, 3)
        z_start = float((self.arm.get_data()["position"]
                         @ self._link6_to_wrist)[2, 3])
        print(f"[franka] perpendicular place descent: -{PLACE_VERTICAL_TRAVEL_M * 100:.0f}cm "
              f"(held cap {self.object_safety_speed_scale:.2f}x)", flush=True)
        t_descend_motion = time.perf_counter()
        self._follow(descend_traj[:, :7], speed=1.0,
                     stop_wrench_z=z_force_thresh,
                     slowdown_wrist_target=wrist_low)
        place_timing["descend_motion_s"] = round(
            time.perf_counter() - t_descend_motion, 3)
        contact = bool(self._last_stop_on_contact)
        z_end = float((self.arm.get_data()["position"]
                       @ self._link6_to_wrist)[2, 3])
        descended = float(abs(z_start - z_end))
        early_contact = (contact
                         and PLACE_VERTICAL_TRAVEL_M - descended > 0.005)
        if early_contact:
            # Do not release an object that has not reached its verified
            # placement point. The caller's safe recovery path keeps it held.
            self._log("place_contact_abort")
            return {"descended": descended,
                    "target": PLACE_VERTICAL_TRAVEL_M,
                    "stopped_on_contact": True,
                    "released": False,
                    "timing_s": _finalize_place_timing(),
                    "mode": "early_contact"}
        t_release = time.perf_counter()
        _release()                                            # squeeze -> grasp -> pregrasp
        place_timing["release_s"] = round(time.perf_counter() - t_release, 3)
        release_refs = ([] if self._last_release_wrist_reference is None
                        else [self._last_release_wrist_reference])
        print(f"[franka] post-release perpendicular lift: +{PLACE_VERTICAL_TRAVEL_M * 100:.0f}cm",
              flush=True)
        post_hand = np.tile(self._convert(post_release_hand),
                            (len(post_lift_traj), 1))
        t_post_lift_motion = time.perf_counter()
        self._follow(post_lift_traj[:, :7], post_hand,
                     slowdown_wrist_references=release_refs,
                     proximity_hand_traj=np.tile(
                         post_release_hand, (len(post_lift_traj), 1)))
        place_timing["post_release_lift_motion_s"] = round(
            time.perf_counter() - t_post_lift_motion, 3)
        self._pending_post_release_retract = {
            "retract_traj": np.asarray(retract_traj),
            "post_release_lift_n_waypoints": int(len(post_lift_traj)),
        }
        self._log("place_done")
        _finalize_place_timing()
        return {"descended": descended,
                "target": PLACE_VERTICAL_TRAVEL_M,
                "stopped_on_contact": contact,
                "released": True,
                "preplace_n_waypoints": (0 if preplace_reused
                                           else int(len(preplace_traj))),
                "preplace_preflight_n_waypoints": int(len(preplace_traj)),
                "preplace_reused": preplace_reused,
                "descent_n_waypoints": int(len(descend_traj)),
                "post_release_lift_n_waypoints": int(len(post_lift_traj)),
                "retract_n_waypoints": int(len(retract_traj)),
                "timing_s": place_timing,
                "mode": "current_wrist" if use_current_wrist else "grasp_wrist"}

    def release(self, plan_result: Optional[PlanResult] = None,
                slow_factor: float = 1.0, open_to_init: bool = False):
        """Open the hand as a ramp, squeeze -> grasp -> pregrasp, and stop there
        (real.py ``release``). Without a plan_result there are no finger configs
        to ramp between, so fall back to hand_init. Arm retract is done by
        ``reset``.

        ``open_to_init=True`` keeps ramping past pregrasp to the fully open
        hand. Pregrasp is only guaranteed clear of the object where it was
        planned; a caller that has already carried the object clear (a drop
        over the box, say) wants the fingers all the way out of the way."""
        self._log("release")
        if plan_result is not None and plan_result.pregrasp_pose is not None:
            self._release_ramp(self._convert(np.asarray(plan_result.pregrasp_pose, dtype=np.float64)),
                               self._convert(np.asarray(plan_result.grasp_pose, dtype=np.float64)),
                               slow_factor=slow_factor, open_to_init=open_to_init)
            # Track where the fingers actually ended: reset() and the retreat
            # plan their motion from this value.
            self._last_hand_qpos = (self._hand_init.copy() if open_to_init else
                                    np.asarray(plan_result.pregrasp_pose, dtype=np.float64))
        else:
            self._ramp_hand(self._convert(self._hand_init))
            self._last_hand_qpos = self._hand_init.copy()
        self._record_release_wrist_reference()
        self._holding_object = False
        # An externally initiated release has no matching preflighted
        # placement chain. reset() will build a fresh safe lift/retract plan.
        self._pending_post_release_retract = None

    def reset(self, plan_result: PlanResult, planner, scene_cfg: dict,
              *, missed_grasp: bool = False):
        """Leave a placed object or a missed grasp via a planned lift/retract.

        The hand must first lift vertically away from the released object and
        only then travel toward clear-view.  Both segments are planned against
        the placed object *before either segment moves*, preventing a fallback
        joint-space retract from sweeping sideways through the object. On a
        visual miss the key was never attached to the wrist, so keep the
        tabletop target pose instead of inventing a release pose at the hand.
        """
        self._log("reset")
        self.set_speed_profile_planner(planner)
        if self._holding_object:
            raise RuntimeError(
                "reset was requested while the object is still held; refusing "
                "a post-release path or an implicit drop")
        pending = self._pending_post_release_retract
        if pending is not None:
            # ``place()`` planned this retract before release, then executed
            # the matching +10cm vertical exit immediately after release.
            # Only the now-clear lateral route remains.
            retract = np.asarray(pending["retract_traj"])
            release_refs = ([] if self._last_release_wrist_reference is None
                            else [self._last_release_wrist_reference])
            print("[franka] using preflighted post-place retract ...", flush=True)
            hand_traj = np.array([self._convert(retract[i, 7:])
                                  for i in range(len(retract))])
            self._follow(retract[:, :7], hand_traj,
                         slowdown_wrist_references=release_refs,
                         proximity_hand_traj=retract[:, 7:])
            self._last_hand_qpos = self._hand_init.copy()
            self._last_release_wrist_reference = None
            self._pending_post_release_retract = None
            self._log("reset_done")
            final_qpos = np.asarray(self.arm.get_data()["qpos"][:7], dtype=np.float64)
            return {
                "mode": "preflighted_place_lift_then_retract",
                "lift_height_m": POST_RELEASE_LIFT_HEIGHT_M,
                "lift_n_waypoints": int(pending["post_release_lift_n_waypoints"]),
                "n_waypoints": int(len(retract)),
                "final_qpos_err": float(np.linalg.norm(
                    final_qpos - self.retract_goal[:7])),
            }
        if plan_result is None or not plan_result.success or planner is None:
            # This method is reached after the hand has opened.  A direct
            # clear-view motion from here can sweep through the object, so a
            # missing planner/result is a safety stop rather than permission
            # to use the historical unplanned home move.
            raise RuntimeError(
                "post-release reset requires a successful plan and planner; "
                "refusing an unverified lateral clear-view motion")

        if missed_grasp:
            new_scene = scene_for_reset(scene_cfg, key_was_carried=False)
        else:
            wrist_now = self.arm.get_data()["position"] @ self._link6_to_wrist
            new_scene = scene_for_reset(
                scene_cfg, key_was_carried=True,
                grasp_wrist=plan_result.wrist_se3, current_wrist=wrist_now)
        self.set_speed_profile_object(new_scene)

        cur_qpos = np.asarray(self.arm.get_data()["qpos"], dtype=np.float32)
        # Start from the finger config the hand was actually left in — pregrasp
        # after release, still pregrasp/grasp after a contact abort. Hard-coding
        # pregrasp made the planner check a hand shape the robot was not in.
        start_hand = np.asarray(self._last_hand_qpos, dtype=np.float64)
        start_full = np.concatenate([
            cur_qpos[:7], np.asarray(start_hand, dtype=np.float32)])

        # ── Preflight the complete post-release path before moving ─────────
        # The target mesh remains an obstacle: it is no longer held, and the
        # first segment is explicitly the clearance move that protects it.
        wrist_start, wrist_lift = vertical_clearance_poses(
            planner, start_full, POST_RELEASE_LIFT_HEIGHT_M)
        print(f"[franka] planning post-release vertical lift "
              f"(+{POST_RELEASE_LIFT_HEIGHT_M * 100:.0f}cm) ...", flush=True)
        lift_traj = self._plan_vertical_stroke(
            planner, start_full, wrist_start, wrist_lift, new_scene,
            include_obj_obstacle=True, label="post-release reset lift")

        approach_traj = None
        if self.retract_hold_orientation:
            approach_traj = self._plan_attitude_held_return(
                planner, lift_traj[-1, :7], start_hand, new_scene)
        retract_start = (lift_traj[-1, :7] if approach_traj is None
                         else approach_traj[-1, :7])
        print("[franka] planning reset retract from lifted hand ...", flush=True)
        retract = planner.plan_js_to_init(
            new_scene, retract_start, start_hand_qpos=start_hand,
            goal_arm_qpos=self.retract_goal[:7])
        if retract is None:
            raise RuntimeError(
                "post-release retract preflight failed after a valid lift; "
                "refusing to move sideways near the object")

        # ── Every segment passed: execute the vertical clearance first ──────
        lift_hand = np.tile(self._convert(start_hand), (len(lift_traj), 1))
        print(f"[franka] post-release lift: +{POST_RELEASE_LIFT_HEIGHT_M * 100:.0f}cm",
              flush=True)
        release_refs = ([] if self._last_release_wrist_reference is None
                        else [self._last_release_wrist_reference])
        self._follow(
            lift_traj[:, :7], lift_hand,
            slowdown_wrist_references=release_refs,
            proximity_hand_traj=np.tile(start_hand, (len(lift_traj), 1)))

        if approach_traj is not None:
            print("[franka] attitude-held return over the home position", flush=True)
            approach_hand = np.tile(self._convert(start_hand), (len(approach_traj), 1))
            self._follow(
                approach_traj[:, :7], approach_hand,
                slowdown_wrist_references=release_refs,
                proximity_hand_traj=np.tile(
                    start_hand, (len(approach_traj), 1)))

        # Follow the planned hand columns during the now-clear retract. The
        # planner checks their gradual opening against the placed object rather
        # than snapping fingers open at the release site.
        hand_traj = np.array([self._convert(retract[i, 7:])
                              for i in range(len(retract))])
        self._follow(
            retract[:, :7], hand_traj,
            slowdown_wrist_references=release_refs,
            proximity_hand_traj=retract[:, 7:])
        self._last_hand_qpos = self._hand_init.copy()
        self._last_release_wrist_reference = None
        self._log("reset_done")
        final_qpos = np.asarray(self.arm.get_data()["qpos"][:7], dtype=np.float64)
        return {
            "mode": ("post_release_lift_then_attitude_held_return_then_js"
                     if approach_traj is not None
                     else "post_release_lift_then_plan_js_to_init"),
            "lift_height_m": POST_RELEASE_LIFT_HEIGHT_M,
            "lift_n_waypoints": int(len(lift_traj)),
            "attitude_held_n_waypoints": (None if approach_traj is None
                                          else int(len(approach_traj))),
            "n_waypoints": int(len(retract)),
            "final_qpos_err": float(np.linalg.norm(
                final_qpos - self.retract_goal[:7])),
        }

    # ── run_auto compatibility ───────────────────────────────────────────────
    # run_auto drives the xarm through reset -> reset_hybrid -> reset_fallback.
    # Every rung uses the same preflighted lift-then-retract route: after
    # release, an unplanned direct clear-view move is unsafe.

    def _plan_attitude_held_return(self, planner, arm_qpos, start_hand,
                                   scene_cfg) -> Optional[np.ndarray]:
        """Plan a return over the home position that keeps the wrist attitude.

        The joint-space retract that follows then only has to reorient near
        home instead of rolling the wrist over the setup on the way.  This
        only *plans*: like every other segment of ``reset``, it is executed
        once the whole chain has been preflighted.  Returns ``None`` when the
        segment cannot be planned, so the caller keeps the plain retract.
        """
        home_wrist = self._trajectory_wrist_target(self.retract_goal[:7], warn=False)
        wrist_now = self._trajectory_wrist_target(arm_qpos, warn=False)
        if home_wrist is None or wrist_now is None:
            return None
        target = np.asarray(wrist_now, dtype=np.float64).copy()
        # Home's position, today's attitude: nothing rotates in this segment.
        target[:3, 3] = np.asarray(home_wrist, dtype=np.float64)[:3, 3]
        target[2, 3] = max(float(target[2, 3]), float(wrist_now[2, 3]))
        start_full = np.concatenate([
            np.asarray(arm_qpos[:7], dtype=np.float32),
            np.asarray(start_hand, dtype=np.float32)])
        print("[franka] planning attitude-held return over the home position ...",
              flush=True)
        traj = planner.plan_pose_constrained(
            start_full, target, hold_vec_weight=[1, 1, 1, 0, 0, 0],
            scene_cfg=scene_cfg, include_obj_obstacle=True)
        if traj is None:
            print("[franka] attitude-held return not plannable — using the plain "
                  "joint-space retract", flush=True)
            return None
        return np.asarray(traj)

    def reset_hybrid(self, plan_result: PlanResult, planner=None,
                     scene_cfg: dict = None) -> dict:
        """xarm's reset_hybrid equivalent — same retract as ``reset``."""
        return self.reset(plan_result, planner, scene_cfg)

    def reset_fallback(self, plan_result: Optional[PlanResult] = None,
                       planner=None, scene_cfg: Optional[dict] = None) -> dict:
        """Safety recovery after a failed execution or reset.

        Once the hand is open, only the fully preflighted vertical-lift and
        retract path in :meth:`reset` is allowed.  If its inputs/path are not
        available, leave the arm in place and raise instead of attempting the
        old unplanned clear-view motion.
        """
        self._log("reset_fallback")
        try:
            self.release(plan_result)
        except Exception as e:
            print(f"[franka] reset_fallback release failed: {e!r}")
        if planner is None or scene_cfg is None:
            raise RuntimeError(
                "reset_fallback has no planner/scene; refusing unverified "
                "post-release clear-view motion")
        try:
            log = self.reset(plan_result, planner, scene_cfg)
        except Exception as exc:
            raise RuntimeError(
                "reset_fallback could not preflight a safe post-release "
                "lift-and-retract path; arm left in place") from exc
        log["mode"] = "reset_fallback_verified_lift_then_retract"
        return log

    def _move_joints(self, arm_traj, hand_traj=None, speed: Optional[float] = None,
                     slowdown_wrist_target: Optional[np.ndarray] = None,
                     **_ignored):
        """xarm RealExecutor's dense-trajectory follower, mapped onto _follow.
        run_auto's reposition path calls this directly. The optional slowdown
        target is an object-proximity reference; arbitrary trajectory endpoints
        are deliberately not used for speed scaling."""
        arm = np.asarray(arm_traj)[:, :7]
        release_refs = ([] if self._last_release_wrist_reference is None
                        else [self._last_release_wrist_reference])
        self._follow(arm,
                     None if hand_traj is None else np.asarray(hand_traj),
                     speed=speed,
                     slowdown_wrist_target=slowdown_wrist_target,
                     slowdown_wrist_references=release_refs)

    def shutdown(self):
        # leave the daemon in a non-streaming state so the NEXT process's
        # commands aren't blocked on g_robot_mutex
        try:
            self.arm.stop_streaming()
        except Exception:
            pass
        try:
            self._speed_profile_mesh_executor.shutdown(wait=False,
                                                       cancel_futures=True)
        except Exception:
            pass
        controllers = ((self.arm,) if self._is_stock_gripper
                       else (self.arm, self.hand))
        for ctrl in controllers:
            try:
                ctrl.end()
            except Exception:
                pass
