"""Session-owned bridge to the isolated MV-GoTrack process on capture4."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4

import numpy as np

from .assets import AssetPaths
from .geometry import validate_se3
from .live_key_trial import ObservedLiveKey, PreparedLiveKeyTrial
from .mvgotrack import MVGoTrackSubscriber, alignment_from_tracker
from .timing_profile import timed


DEFAULT_CAPTURE4_CAMERAS = (
    "26053248", "25322639", "25305462", "25322642")


@dataclass(frozen=True)
class MVGoTrackCheckpointPose:
    """Exact stopped-frame pose returned by capture4 reinitialization.

    The resident tracker resumes publishing immediately after a checkpoint
    optimization.  Using the *next* publication can therefore replace the
    stopped-frame multiview solution with an occluded in-motion update.  The
    capture4 manager already returns the optimized matrix and its grouped
    frame index; preserve that result as the checkpoint measurement itself.
    """

    seq: int
    object_name: str
    pose_world: np.ndarray
    score: float | None
    frame_ids: dict[str, int]
    stamp_publish: float
    calibration_session: str | None
    fit_status: str

    @classmethod
    def from_manager_record(
        cls, record: dict, *, object_name: str,
        camera_ids: tuple[str, ...], calibration_session: str | None,
    ) -> "MVGoTrackCheckpointPose":
        frame = record.get("frame_index")
        if type(frame) is not int or frame < 0 or record.get("ok") is not True:
            raise ValueError("checkpoint result lacks a successful frame index")
        pose = validate_se3(
            record.get("T_w_o"), name="checkpoint optimized T_world_key")
        bootstrap = record.get("bootstrap")
        final = (bootstrap[-1] if isinstance(bootstrap, list) and bootstrap and
                 isinstance(bootstrap[-1], dict) else {})
        raw_score = final.get("score")
        score = None if raw_score is None else float(raw_score)
        if score is not None and not np.isfinite(score):
            score = None
        stamp = float(record.get("t", time.time()))
        if not np.isfinite(stamp):
            stamp = time.time()
        return cls(
            seq=frame, object_name=object_name, pose_world=pose,
            score=score,
            frame_ids={camera: frame for camera in camera_ids},
            stamp_publish=stamp, calibration_session=calibration_session,
            fit_status=str(final.get("fit_status", "checkpoint_reinit")))

    def to_record(self) -> dict:
        return {
            "schema": "precision_insertion_mvgotrack_checkpoint_pose_v1",
            "seq": self.seq,
            "object": self.object_name,
            "frame": "world",
            "T": self.pose_world.tolist(),
            "valid": True,
            "status": "checkpoint_multiview_optimized",
            "fit_status": self.fit_status,
            "score": self.score,
            "frame_ids": dict(self.frame_ids),
            "stamp_publish": self.stamp_publish,
            "calib_session": self.calibration_session,
            "source": "capture4_start_or_reinit_response",
        }


def _camera_subset_sha256(path: Path, camera_ids: tuple[str, ...]) -> str:
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"camera calibration is not a mapping: {path}")
    missing = [camera for camera in camera_ids if camera not in values]
    if missing:
        raise ValueError(f"camera calibration lacks {missing}: {path}")
    payload = json.dumps(
        {camera: values[camera] for camera in camera_ids},
        sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def calibration_identity(
    calibration_dir: Path,
    camera_ids: tuple[str, ...] = DEFAULT_CAPTURE4_CAMERAS,
) -> str:
    """Return the world-frame identity shared with capture4's tracker."""
    root = Path(calibration_dir).expanduser().resolve()
    if not camera_ids or len(set(camera_ids)) != len(camera_ids):
        raise ValueError(
            "MV-GoTrack calibration needs at least one unique camera ID")
    intrinsic = _camera_subset_sha256(root / "intrinsics.json", camera_ids)
    extrinsic = _camera_subset_sha256(root / "extrinsics.json", camera_ids)
    cameras = ",".join(camera_ids)
    return f"precision_calib_v1:{cameras}:{intrinsic}:{extrinsic}"


def require_matching_camera_world(
    expected: str | None,
    received: str | None,
) -> None:
    """Reject a tracker pose expressed in another calibrated world frame."""
    if expected is not None and received != expected:
        raise RuntimeError(
            "MV-GoTrack camera world differs from the active FoundPose "
            f"calibration: expected {expected}, received {received}")


def lift_retention_from_motion(
    *, key_start_world: np.ndarray, key_after_world: np.ndarray,
    hand_start_robot: np.ndarray, hand_after_robot: np.ndarray,
    minimum_motion_fraction: float = .5,
) -> dict:
    """Determine whether the tracked key accompanied the measured lift.

    This is a task-semantic motion check, not a tracker confidence gate.  A
    retained key must translate with the wrist during the first 10 cm lift;
    a Robotiq contact bit with a nearly stationary tracked key is a miss.
    Rotation is deliberately excluded because the cylindrical key is D-infinity
    symmetric and the commissioned lift is translational.
    """
    key_start = validate_se3(key_start_world, name="pre-lift tracked key")
    key_after = validate_se3(key_after_world, name="post-lift tracked key")
    hand_start = validate_se3(hand_start_robot, name="pre-lift hand FK")
    hand_after = validate_se3(hand_after_robot, name="post-lift hand FK")
    fraction = float(minimum_motion_fraction)
    if not np.isfinite(fraction) or not 0. < fraction <= 1.:
        raise ValueError("minimum lift motion fraction must be in (0, 1]")
    key_motion = float(np.linalg.norm(
        key_after[:3, 3] - key_start[:3, 3]))
    hand_motion = float(np.linalg.norm(
        hand_after[:3, 3] - hand_start[:3, 3]))
    if hand_motion <= 1e-6:
        raise ValueError("measured lift has no hand translation")
    ratio = key_motion / hand_motion
    return {
        "schema": "precision_insertion_mvgotrack_lift_retention_v1",
        "grasp_success": bool(ratio >= fraction),
        "key_translation_m": key_motion,
        "hand_translation_m": hand_motion,
        "key_to_hand_translation_ratio": ratio,
        "minimum_motion_fraction": fraction,
        "reason": (
            "tracked_key_accompanied_measured_lift" if ratio >= fraction else
            "robotiq_contact_without_tracked_key_lift"),
        "scope": "grasp_retention_motion_not_vlm_or_task_success",
    }


@dataclass(frozen=True)
class MVGoTrackRuntimeConfig:
    endpoint: str
    ssh_host: str
    ssh_port: int
    remote_manager: Path
    remote_session_root: Path
    timeout_s: float = 180.
    stop_on_close: bool = True
    calibration_dir: Path | None = None
    camera_ids: tuple[str, ...] = DEFAULT_CAPTURE4_CAMERAS
    reinitialize_at_checkpoint: bool = False

    @classmethod
    def from_environment(cls) -> "MVGoTrackRuntimeConfig":
        return cls(
            endpoint=os.environ.get(
                "PRECISION_MVGOTRACK_ENDPOINT",
                "tcp://147.46.219.136:5591"),
            ssh_host=os.environ.get(
                "PRECISION_MVGOTRACK_SSH_HOST",
                "capture4@147.46.219.136"),
            ssh_port=int(os.environ.get("PRECISION_MVGOTRACK_SSH_PORT", "77")),
            remote_manager=Path(os.environ.get(
                "PRECISION_MVGOTRACK_REMOTE_MANAGER",
                "/home/capture4/precision_insertion_mvgotrack/manage_mvgotrack.py")),
            remote_session_root=Path(os.environ.get(
                "PRECISION_MVGOTRACK_REMOTE_SESSION_ROOT",
                "/home/capture4/precision_insertion_mvgotrack/sessions")),
            timeout_s=float(os.environ.get(
                "PRECISION_MVGOTRACK_TIMEOUT_S", "180")),
            stop_on_close=(os.environ.get(
                "PRECISION_MVGOTRACK_STOP_ON_CLOSE", "1") == "1"),
            calibration_dir=(
                None if not os.environ.get("PRECISION_CALIB_DIR") else
                Path(os.environ["PRECISION_CALIB_DIR"]).expanduser().resolve()),
            camera_ids=tuple(filter(None, (
                value.strip() for value in os.environ.get(
                    "PRECISION_MVGOTRACK_CAMERA_IDS",
                    os.environ.get(
                        "PRECISION_CAPTURE4_CAMERA_IDS",
                        ",".join(DEFAULT_CAPTURE4_CAMERAS))).split(",")))),
            reinitialize_at_checkpoint=(os.environ.get(
                "PRECISION_MVGOTRACK_CHECKPOINT_REINIT", "1") == "1"),
        )

    def validate(self) -> None:
        if (not self.endpoint.startswith("tcp://") or
                not self.ssh_host or not 1 <= self.ssh_port <= 65535 or
                not self.remote_manager.is_absolute() or
                not self.remote_session_root.is_absolute() or
                not np.isfinite(self.timeout_s) or self.timeout_s <= 0):
            raise ValueError("invalid MV-GoTrack capture4 runtime configuration")
        if self.calibration_dir is not None:
            calibration_identity(self.calibration_dir, self.camera_ids)

    @property
    def expected_calibration_session(self) -> str | None:
        return (None if self.calibration_dir is None else
                calibration_identity(self.calibration_dir, self.camera_ids))


@dataclass
class MVGoTrackRuntime:
    """Initialize once from FoundPose and serve fresh poses to same-trial XY.

    capture4 owns image acquisition and GPU tracking.  This object only sends
    the accepted FoundPose initializer and consumes metric poses.  It does not
    add confidence, jump, workspace, age, or task-success gates.
    """

    config: MVGoTrackRuntimeConfig
    runner: object
    planner: object | None = None
    read_state: object | None = None
    _subscriber: MVGoTrackSubscriber | None = field(default=None, init=False)
    _last_seq: int = field(default=-1, init=False)
    _remote_session: Path | None = field(default=None, init=False)
    _initialized_capture_id: str | None = field(default=None, init=False)
    _initialization_pool: ThreadPoolExecutor | None = field(
        default=None, init=False)
    _initialization_future: Future | None = field(default=None, init=False)
    _remote_mesh: Path | None = field(default=None, init=False)
    _tracked_object: str | None = field(default=None, init=False)
    _checkpoint_index: int = field(default=0, init=False)
    _checkpoint_anchor_key_robot: np.ndarray | None = field(
        default=None, init=False, repr=False)
    _checkpoint_anchor_hand_robot: np.ndarray | None = field(
        default=None, init=False, repr=False)
    _lift_start_pose: object | None = field(default=None, init=False, repr=False)
    _lift_start_hand_robot: np.ndarray | None = field(
        default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.config.validate()

    def _ssh(self, *arguments: str, check: bool = True) -> subprocess.CompletedProcess:
        if self.config.ssh_host == "local":
            command = list(map(str, arguments))
        else:
            command = ["ssh", "-p", str(self.config.ssh_port),
                       self.config.ssh_host, *map(str, arguments)]
        result = subprocess.run(
            command, check=False, text=True, capture_output=True,
            timeout=max(10., self.config.timeout_s + 5.))
        if check and result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(
                f"capture4 MV-GoTrack command failed ({result.returncode}): "
                f"{detail or 'no remote diagnostic'}")
        return result

    def _scp(self, source: Path, destination: str) -> None:
        if self.config.ssh_host == "local":
            target = Path(destination)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            return
        subprocess.run(
            ["scp", "-P", str(self.config.ssh_port), str(source),
             f"{self.config.ssh_host}:{destination}"],
            check=True, text=True, capture_output=True,
            timeout=max(20., self.config.timeout_s + 10.))

    @staticmethod
    def _manager_result(stdout: str) -> dict | None:
        """Read the frame optimized by an in-place tracker reinitialization.

        The resident tracker publishes continuously.  Waiting merely for a
        sequence newer than the pre-command barrier can therefore consume a
        buffered pose produced *before* reinitialization.  The capture4
        manager returns the exact bootstrap frame index; that index is the
        temporal boundary for the first post-reinitialization measurement.
        """
        for line in reversed(str(stdout).splitlines()):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and type(row.get("frame_index")) is int:
                return row
        return None

    @classmethod
    def _manager_frame_index(cls, stdout: str) -> int | None:
        row = cls._manager_result(stdout)
        return None if row is None else row["frame_index"]

    def _remote_reinitialize(self, *, pose: Path, remote_pose: Path,
                             local_log: Path) -> tuple[int, dict | None]:
        if (self._remote_session is None or self._remote_mesh is None or
                self._tracked_object is None or self._subscriber is None):
            raise RuntimeError("MV-GoTrack remote session is not initialized")
        before = self._subscriber.newest_seq()
        self._scp(pose, str(remote_pose))
        result = self._ssh(
            str(self.config.remote_manager), "start-or-reinit",
            "--session", str(self._remote_session),
            "--object", self._tracked_object,
            "--mesh", str(self._remote_mesh),
            "--init-pose", str(remote_pose),
            "--endpoint", self.config.endpoint,
            "--cameras", *self.config.camera_ids)
        local_log.write_text(result.stdout, encoding="utf-8")
        optimized = self._manager_result(result.stdout)
        optimized_frame = (None if optimized is None else
                           optimized["frame_index"])
        return (max(before, -1 if optimized_frame is None else optimized_frame),
                optimized)

    def _checkpoint_prediction(self, *, runner) -> tuple[np.ndarray, np.ndarray]:
        """Predict the stopped key pose from the last optimized pose and FK.

        This is a deterministic rigid-motion prior, not a success/failure
        criterion.  The first checkpoint starts from the planned key pose.
        Later checkpoints apply the measured hand SE(3) delta to the previous
        multiview-optimized key pose, then MV-GoTrack optimizes all views again.
        """
        if self.planner is None or not callable(self.read_state):
            raise RuntimeError(
                "checkpoint reinitialization needs planner FK and robot state")
        state = self.read_state()
        full_q = np.asarray(getattr(state, "full_q", None), dtype=float)
        if full_q.ndim != 1 or not np.all(np.isfinite(full_q)):
            raise ValueError("MV-GoTrack checkpoint needs finite robot joints")
        hand_robot = np.asarray(self.planner.fk_wrist(full_q), dtype=float)
        if hand_robot.shape != (4, 4) or not np.all(np.isfinite(hand_robot)):
            raise ValueError("MV-GoTrack checkpoint FK is not a finite SE(3)")
        if (self._checkpoint_anchor_key_robot is None or
                self._checkpoint_anchor_hand_robot is None):
            predicted_robot = np.asarray(
                runner._postlift_preflight.targets.T_robot_key_preinsert,
                dtype=float).copy()
            self._checkpoint_anchor_key_robot = predicted_robot.copy()
            self._checkpoint_anchor_hand_robot = hand_robot.copy()
        else:
            predicted_robot = (
                hand_robot @ np.linalg.inv(self._checkpoint_anchor_hand_robot) @
                self._checkpoint_anchor_key_robot)
        world_robot = np.asarray(runner.calibration.record["c2r"], dtype=float)
        return world_robot @ predicted_robot, hand_robot

    def _reinitialize_checkpoint(self, *, runner):
        predicted_world, hand_robot = self._checkpoint_prediction(runner=runner)
        root = (Path(self.runner.output_dir) / "mvgotrack" /
                "checkpoint_reinitializations")
        checkpoint_index = self._checkpoint_index
        while True:
            local = root / f"{checkpoint_index:03d}"
            try:
                local.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                # The directory is session evidence, not an attempt-local
                # scratch path.  A later trial (or a resumed process) must
                # append rather than overwrite the preceding trial's
                # checkpoint reinitializations.
                checkpoint_index += 1
                continue
            break
        self._checkpoint_index = checkpoint_index + 1
        pose_path = local / "T_world_key_prediction.txt"
        np.savetxt(pose_path, predicted_world, fmt="%.12g")
        remote_pose = self._remote_session / (
            f"checkpoint_{checkpoint_index:03d}_T_world_key.txt")
        with timed("mvgotrack.checkpoint_reinit", phase="tracker", kind="gpu",
                   iteration=checkpoint_index):
            barrier, optimized = self._remote_reinitialize(
                pose=pose_path, remote_pose=remote_pose,
                local_log=local / "manager_stdout.txt")
        if optimized is not None and optimized.get("T_w_o") is not None:
            pose = MVGoTrackCheckpointPose.from_manager_record(
                optimized, object_name=self._tracked_object,
                camera_ids=self.config.camera_ids,
                calibration_session=self.config.expected_calibration_session)
            pose_source = "exact_stopped_frame_multiview_optimization"
        else:
            # Compatibility with older capture4 managers that returned only
            # the frame barrier.  New deployments return T_w_o and avoid this
            # extra continuously tracked frame.
            with timed("mvgotrack.checkpoint_pose", phase="tracker", kind="wait",
                       iteration=checkpoint_index):
                pose = self._subscriber.wait_for_valid(
                    after_seq=barrier, timeout_s=self.config.timeout_s)
            pose_source = "first_published_pose_after_checkpoint"
        require_matching_camera_world(
            self.config.expected_calibration_session,
            pose.calibration_session)
        world_robot = np.asarray(runner.calibration.record["c2r"], dtype=float)
        (local / "result.json").write_text(json.dumps({
            "schema": "precision_insertion_mvgotrack_checkpoint_reinit_v1",
            "prediction_T_world_key": predicted_world.tolist(),
            "tracker_pose": pose.to_record(),
            "sequence_barrier": barrier,
            "method": "multiview_reoptimization_from_measured_fk_prediction",
            "prediction_policy": (
                "fixed_planned_preinsert_anchor_plus_measured_wrist_delta"),
            "pose_source": pose_source,
            "scope": "pose_estimation_not_task_success_gate",
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return pose

    def initialize(self, prepared: ObservedLiveKey | PreparedLiveKeyTrial) -> None:
        observation = prepared.observation
        if observation.family != "cylinder":
            raise ValueError("MV-GoTrack mode is defined for the cylindrical key")
        local = (Path(self.runner.output_dir) / "mvgotrack" /
                 f"init_{observation.capture_id}")
        local.mkdir(parents=True, exist_ok=False)
        if self._subscriber is None:
            self._subscriber = MVGoTrackSubscriber(
                self.config.endpoint, expected_object=observation.key_object,
                journal_path=(local.parent / "mvgotrack_pose_stream.jsonl"))
        pose = local / "T_world_key.txt"
        np.savetxt(pose, observation.pose_world, fmt="%.12g")
        paths = AssetPaths(Path(self.runner.shared_root), self.runner.mode)
        mesh_source = paths.raw_mesh(observation.key_object)
        mesh = local / mesh_source.name
        shutil.copy2(mesh_source, mesh)
        metadata = {
            "schema": "precision_insertion_mvgotrack_initialization_v1",
            "capture_id": observation.capture_id,
            "key_object": observation.key_object,
            "pose_frame": "camera_calibration_world",
            "pose_source": "accepted_sam3_foundpose_tabletop",
            "pose_world": observation.pose_world.tolist(),
            "source_capture_dir": str(observation.source_capture_dir),
            "tracker_endpoint": self.config.endpoint,
            "tracker_camera_ids": list(self.config.camera_ids),
            "expected_calibration_session": (
                self.config.expected_calibration_session),
        }
        (local / "initialization.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        remote = self.config.remote_session_root / (
            f"{observation.capture_id}_{uuid4().hex[:8]}")
        with timed("mvgotrack.remote_prepare", phase="tracker", kind="network"):
            self._ssh("mkdir", "-p", str(remote))
            self._scp(pose, str(remote / pose.name))
            self._scp(mesh, str(remote / mesh.name))
            self._scp(local / "initialization.json",
                      str(remote / "initialization.json"))
        # Cleanup owns this remote session even when start-or-reinit reports an
        # error after partially starting capture4 processes.
        self._remote_session = remote
        self._remote_mesh = remote / mesh.name
        self._tracked_object = observation.key_object
        self._checkpoint_anchor_key_robot = None
        self._checkpoint_anchor_hand_robot = None
        before = self._subscriber.newest_seq()
        with timed("mvgotrack.start_or_reinit", phase="tracker", kind="gpu"):
            result = self._ssh(
                str(self.config.remote_manager), "start-or-reinit",
                "--session", str(remote),
                "--object", observation.key_object,
                "--mesh", str(remote / mesh.name),
                "--init-pose", str(remote / pose.name),
                "--endpoint", self.config.endpoint,
                "--cameras", *self.config.camera_ids)
        (local / "manager_stdout.txt").write_text(
            result.stdout, encoding="utf-8")
        optimized_frame = self._manager_frame_index(result.stdout)
        barrier = max(before, -1 if optimized_frame is None else optimized_frame)
        with timed("mvgotrack.first_pose", phase="tracker", kind="wait"):
            first = self._subscriber.wait_for_valid(
                after_seq=barrier, timeout_s=self.config.timeout_s)
        require_matching_camera_world(
            self.config.expected_calibration_session,
            getattr(first, "calibration_session", None))
        self._last_seq = first.seq
        self._initialized_capture_id = observation.capture_id
        (local / "first_pose.json").write_text(
            json.dumps(first.to_record(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8")

    def begin_initialize(self, observed: ObservedLiveKey) -> None:
        """Start capture4 tracking as soon as the absolute key pose is accepted.

        Remote startup and the first tracker frame overlap cuRobo candidate
        planning.  ``await_initialized`` joins this exact future before the
        action loop can expose a pickup decision.
        """
        if not isinstance(observed, ObservedLiveKey):
            raise TypeError("MV-GoTrack initialization needs an observed live key")
        prior = self._initialization_future
        if prior is not None:
            if not prior.done():
                raise RuntimeError("MV-GoTrack initialization is already running")
            prior.result()
        if self._initialization_pool is None:
            self._initialization_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="precision-mvgotrack-init")
        context = copy_context()
        self._initialization_future = self._initialization_pool.submit(
            context.run, self.initialize, observed)

    def await_initialized(self, prepared: PreparedLiveKeyTrial) -> None:
        """Join the tracker initializer after planning and before pickup."""
        if not isinstance(prepared, PreparedLiveKeyTrial):
            raise TypeError("MV-GoTrack join needs a prepared live key trial")
        future = self._initialization_future
        if future is None:
            raise RuntimeError("MV-GoTrack initialization was not started")
        future.result()
        if self._initialized_capture_id != prepared.observation.capture_id:
            raise RuntimeError("MV-GoTrack initialized another key capture")

    def begin_lift_motion_observation(
        self, *, runner, robot_state, attempt_id: str,
    ) -> None:
        """Bind a fresh tracker pose and measured hand FK before lift."""
        if runner is not self.runner or self._subscriber is None:
            raise RuntimeError("MV-GoTrack has not been initialized for lift")
        full_q = np.asarray(getattr(robot_state, "full_q", None), dtype=float)
        if full_q.ndim != 1 or not np.all(np.isfinite(full_q)):
            raise ValueError("pre-lift tracker check needs measured joints")
        barrier = max(self._last_seq, self._subscriber.newest_seq())
        pose = self._subscriber.wait_for_valid(
            after_seq=barrier, timeout_s=self.config.timeout_s)
        require_matching_camera_world(
            self.config.expected_calibration_session,
            pose.calibration_session)
        self._last_seq = pose.seq
        self._lift_start_pose = pose
        self._lift_start_hand_robot = np.asarray(
            self.planner.fk_wrist(full_q), dtype=float)

    def finish_lift_motion_observation(
        self, *, runner, robot_state, attempt_id: str,
    ) -> dict:
        """Save whether the continuously tracked key accompanied the lift."""
        if (runner is not self.runner or self._subscriber is None or
                self._lift_start_pose is None or
                self._lift_start_hand_robot is None):
            raise RuntimeError("pre-lift MV-GoTrack observation is missing")
        full_q = np.asarray(getattr(robot_state, "full_q", None), dtype=float)
        if full_q.ndim != 1 or not np.all(np.isfinite(full_q)):
            raise ValueError("post-lift tracker check needs measured joints")
        barrier = max(self._last_seq, self._subscriber.newest_seq())
        pose = self._subscriber.wait_for_valid(
            after_seq=barrier, timeout_s=self.config.timeout_s)
        require_matching_camera_world(
            self.config.expected_calibration_session,
            pose.calibration_session)
        fraction = float(os.environ.get(
            "PRECISION_MVGOTRACK_LIFT_MIN_MOTION_FRACTION", ".5"))
        result = lift_retention_from_motion(
            key_start_world=self._lift_start_pose.pose_world,
            key_after_world=pose.pose_world,
            hand_start_robot=self._lift_start_hand_robot,
            hand_after_robot=np.asarray(self.planner.fk_wrist(full_q), dtype=float),
            minimum_motion_fraction=fraction)
        result.update({
            "attempt_id": attempt_id,
            "start_tracker_pose": self._lift_start_pose.to_record(),
            "after_tracker_pose": pose.to_record(),
        })
        attempt_dir = (Path(runner.output_dir) / "attempts" / attempt_id)
        path = attempt_dir / "mvgotrack_lift_retention.json"
        path.write_text(json.dumps(
            result, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        result["evidence_path"] = str(path)
        self._last_seq = pose.seq
        self._lift_start_pose = None
        self._lift_start_hand_robot = None
        return result

    def measure(self, *, runner) -> dict:
        if runner is not self.runner or self._subscriber is None:
            raise RuntimeError("MV-GoTrack has not been initialized for this session")
        if self.config.reinitialize_at_checkpoint:
            pose = self._reinitialize_checkpoint(runner=runner)
        else:
            # The caller invokes this only after the FR3 endpoint is measured.
            # Establish the sequence barrier now so a buffered in-motion frame
            # cannot be mistaken for the stopped pre-insertion observation.
            barrier = max(self._last_seq, self._subscriber.newest_seq())
            pose = self._subscriber.wait_for_valid(
                after_seq=barrier, timeout_s=self.config.timeout_s)
        self._last_seq = pose.seq
        return alignment_from_tracker(runner=runner, pose=pose)

    def close(self) -> None:
        try:
            future = self._initialization_future
            if future is not None:
                # Do not race a remote stop against an in-flight start. Any
                # initialization error has already surfaced at the pre-pickup
                # join on normal execution; cleanup still owns termination.
                try:
                    future.result()
                except BaseException:
                    pass
            if self.config.stop_on_close and self._remote_session is not None:
                self._ssh(str(self.config.remote_manager), "stop", check=False)
        finally:
            if self._subscriber is not None:
                self._subscriber.close()
                self._subscriber = None
            if self._initialization_pool is not None:
                self._initialization_pool.shutdown(wait=True)
                self._initialization_pool = None
            self._initialization_future = None
