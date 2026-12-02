"""Native MV-GoTrack multi-object runtime for a moving cylindrical socket.

The fixed-socket runtime remains the default.  This opt-in runtime starts one
capture4 process with both key and socket, consumes same-frame v2 poses, and
publishes the current symmetry-reduced socket pose to the existing correction
and planning stages.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np

from .assets import AssetPaths
from .live_key_trial import ObservedLiveKey, PreparedLiveKeyTrial
from .mvgotrack import (
    MVGoTrackMultiSubscriber, MVGoTrackPosePair,
    alignment_from_tracker_pair, average_axisymmetric_socket_poses,
    canonicalize_axisymmetric_socket_pose,
)
from .mvgotrack_runtime import (
    MVGoTrackRuntime, MVGoTrackRuntimeConfig, lift_retention_from_motion,
    require_matching_camera_world,
)
from .geometry import validate_se3
from .timing_profile import timed
from .world import validated_frozen_socket_pose


@dataclass
class MovingSocketMVGoTrackRuntime(MVGoTrackRuntime):
    """Track key and socket continuously in one capture4 GPU process."""

    config: MVGoTrackRuntimeConfig
    runner: object
    planner: object | None = None
    read_state: object | None = None
    _subscriber: MVGoTrackMultiSubscriber | None = field(
        default=None, init=False)
    _last_frame_seq: int = field(default=-1, init=False)
    _lift_start_pair: MVGoTrackPosePair | None = field(
        default=None, init=False, repr=False)
    _socket_pose_history: deque = field(
        default_factory=deque, init=False, repr=False)
    _socket_filter_frames: int = field(default=3, init=False, repr=False)

    def _held_key_pose_from_wrist(self) -> tuple[np.ndarray, dict]:
        """Return held key pose from live wrist FK and the selected grasp.

        MV-GoTrack continues to publish the key for diagnostics, but the key is
        substantially occluded after squeeze.  The rigid grasp relation already
        used by the transfer/insertion planner is therefore the control source;
        the synchronized tracker remains the control source for the socket.
        """
        state = self.read_state()
        wrist = validate_se3(
            self.planner.fk_wrist(np.asarray(state.full_q, dtype=float)),
            name="measured wrist FK")
        relation = validate_se3(
            self.runner._postlift_preflight.relation.T_key_hand,
            name="selected T_key_hand")
        key = validate_se3(
            wrist @ np.linalg.inv(relation), name="FK-derived T_robot_key")
        return key, {
            "schema": "precision_insertion_held_key_control_pose_v1",
            "source": "measured_wrist_fk_plus_selected_grasp_relation",
            "robot_state_sample_timestamp_s": float(
                state.sample_timestamp_s),
            "T_robot_wrist": wrist.tolist(),
            "T_key_hand": relation.tolist(),
            "T_robot_key": key.tolist(),
        }

    def _accept_pair(self, pair: MVGoTrackPosePair) -> dict:
        expected = self.config.expected_calibration_session
        require_matching_camera_world(expected, pair.key.calibration_session)
        require_matching_camera_world(expected, pair.socket.calibration_session)
        self._last_frame_seq = pair.frame_seq
        self._last_seq = pair.key.seq
        nominal_socket = validated_frozen_socket_pose(
            mode=self.runner.mode, shared_root=self.runner.shared_root,
            calibration=self.runner.calibration)
        socket_raw = canonicalize_axisymmetric_socket_pose(
            tracked_pose_world=pair.socket.pose_world,
            T_world_robot=np.asarray(
                self.runner.calibration.record["c2r"], dtype=float),
            nominal_socket_robot=nominal_socket)
        history = getattr(self, "_socket_pose_history", None)
        if history is None:
            history = deque()
            self._socket_pose_history = history
        frame_count = int(getattr(self, "_socket_filter_frames", 3))
        history.append(socket_raw)
        while len(history) > frame_count:
            history.popleft()
        socket = average_axisymmetric_socket_poses(
            list(history), nominal_socket_robot=nominal_socket)
        self.runner._online_socket_pose_robot = socket
        self.runner._online_socket_frame_seq = pair.frame_seq
        if getattr(self.runner, "_postlift_preflight", None) is None:
            return {
                "status": "multi_object_tracker_initialized",
                "reason": "relative_alignment_deferred_until_planning_complete",
                "frame_seq": pair.frame_seq,
                "T_robot_socket": socket.tolist(),
                "T_robot_socket_raw": socket_raw.tolist(),
                "socket_pose_filter_frames": len(history),
                "tracker_pose": pair.key.to_record(),
                "socket_tracker_pose": pair.socket.to_record(),
            }
        key_pose_robot, held_key_record = self._held_key_pose_from_wrist()
        alignment = alignment_from_tracker_pair(
            runner=self.runner, pair=pair, socket_pose_robot=socket,
            key_pose_robot=key_pose_robot)
        alignment["held_key_control_pose"] = held_key_record
        alignment["T_robot_socket_raw"] = socket_raw.tolist()
        alignment["socket_pose_filter_frames"] = len(history)
        self.runner._online_alignment = alignment
        return alignment

    def initialize(self, prepared: ObservedLiveKey | PreparedLiveKeyTrial) -> None:
        observation = prepared.observation
        if observation.family != "cylinder":
            raise ValueError("moving-socket MV-GoTrack requires a cylinder mode")
        self._socket_filter_frames = int(os.environ.get(
            "PRECISION_MOVING_SOCKET_FILTER_FRAMES", "3"))
        if self._socket_filter_frames < 1:
            raise ValueError(
                "PRECISION_MOVING_SOCKET_FILTER_FRAMES must be positive")
        self._socket_pose_history.clear()
        local = (Path(self.runner.output_dir) / "mvgotrack_multi" /
                 f"init_{observation.capture_id}")
        local.mkdir(parents=True, exist_ok=False)
        if self._subscriber is None:
            self._subscriber = MVGoTrackMultiSubscriber(
                self.config.endpoint, key_object=observation.key_object,
                socket_object=self.runner.mode.socket_object,
                journal_path=(local.parent / "mvgotrack_pose_stream.jsonl"))

        paths = AssetPaths(Path(self.runner.shared_root), self.runner.mode)
        key_pose = local / "T_world_key.txt"
        socket_pose = local / "T_world_socket.txt"
        np.savetxt(key_pose, observation.pose_world, fmt="%.12g")
        nominal_socket = validated_frozen_socket_pose(
            mode=self.runner.mode, shared_root=self.runner.shared_root,
            calibration=self.runner.calibration)
        T_world_robot = np.asarray(
            self.runner.calibration.record["c2r"], dtype=float)
        np.savetxt(socket_pose, T_world_robot @ nominal_socket, fmt="%.12g")

        key_mesh_source = paths.raw_mesh(observation.key_object)
        socket_mesh_source = paths.raw_mesh(self.runner.mode.socket_object)
        key_mesh = local / f"key_{key_mesh_source.name}"
        socket_mesh = local / f"socket_{socket_mesh_source.name}"
        shutil.copy2(key_mesh_source, key_mesh)
        shutil.copy2(socket_mesh_source, socket_mesh)
        remote = self.config.remote_session_root / (
            f"moving_{observation.capture_id}_{uuid4().hex[:8]}")
        remote_key_mesh = remote / key_mesh.name
        remote_socket_mesh = remote / socket_mesh.name
        remote_key_pose = remote / key_pose.name
        remote_socket_pose = remote / socket_pose.name
        objects = {
            "objects": [
                {"name": observation.key_object, "object_id": 1,
                 "mesh": str(remote_key_mesh),
                 "init_pose": str(remote_key_pose),
                 "schedule": {"period": 1, "static_skip": False}},
                {"name": self.runner.mode.socket_object, "object_id": 2,
                 "mesh": str(remote_socket_mesh),
                 "init_pose": str(remote_socket_pose),
                 "schedule": {"period": 1, "static_skip": False}},
            ]}
        objects_path = local / "objects.json"
        objects_path.write_text(json.dumps(
            objects, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        metadata = {
            "schema": "precision_insertion_moving_socket_initialization_v1",
            "capture_id": observation.capture_id,
            "key_object": observation.key_object,
            "socket_object": self.runner.mode.socket_object,
            "key_pose_source": "accepted_sam3_foundpose_tabletop",
            "socket_pose_source": "session_measurement_initialization_only",
            "continuous_objects": [observation.key_object,
                                   self.runner.mode.socket_object],
            "tracker_endpoint": self.config.endpoint,
            "expected_calibration_session": (
                self.config.expected_calibration_session),
        }
        metadata_path = local / "initialization.json"
        metadata_path.write_text(json.dumps(
            metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        with timed("mvgotrack_multi.remote_prepare", phase="tracker",
                   kind="network"):
            self._ssh("mkdir", "-p", str(remote))
            for source in (key_pose, socket_pose, key_mesh, socket_mesh,
                           objects_path, metadata_path):
                self._scp(source, str(remote / source.name))
        self._remote_session = remote
        self._remote_mesh = remote_key_mesh
        self._tracked_object = observation.key_object
        before = self._subscriber.newest_frame_seq()
        with timed("mvgotrack_multi.start", phase="tracker", kind="gpu"):
            result = self._ssh(
                str(self.config.remote_manager), "start-multi",
                "--session", str(remote),
                "--objects", str(remote / objects_path.name),
                "--endpoint", self.config.endpoint)
        (local / "manager_stdout.txt").write_text(
            result.stdout, encoding="utf-8")
        with timed("mvgotrack_multi.first_pair", phase="tracker", kind="wait"):
            first = self._subscriber.wait_for_pair(
                after_frame_seq=before, timeout_s=self.config.timeout_s)
        initialization = self._accept_pair(first)
        self._initialized_capture_id = observation.capture_id
        (local / "first_pair.json").write_text(json.dumps({
            "frame_seq": first.frame_seq,
            "key": first.key.to_record(),
            "socket": first.socket.to_record(),
            "initialization": initialization,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def await_initialized(self, prepared: PreparedLiveKeyTrial) -> None:
        super().await_initialized(prepared)

    def next_pair(self) -> MVGoTrackPosePair:
        if self._subscriber is None:
            raise RuntimeError("moving-socket tracker has not been initialized")
        barrier = max(
            self._last_frame_seq, self._subscriber.newest_frame_seq())
        pair = self._subscriber.wait_for_pair(
            after_frame_seq=barrier, timeout_s=self.config.timeout_s)
        self._accept_pair(pair)
        return pair

    def measure(self, *, runner) -> dict:
        if runner is not self.runner:
            raise RuntimeError("moving-socket tracker belongs to another session")
        self.next_pair()
        return dict(self.runner._online_alignment)

    def begin_lift_motion_observation(
        self, *, runner, robot_state, attempt_id: str,
    ) -> None:
        if runner is not self.runner:
            raise RuntimeError("moving-socket tracker belongs to another session")
        full_q = np.asarray(getattr(robot_state, "full_q", None), dtype=float)
        if full_q.ndim != 1 or not np.all(np.isfinite(full_q)):
            raise ValueError("pre-lift tracker check needs measured joints")
        self._lift_start_pair = self.next_pair()
        self._lift_start_hand_robot = np.asarray(
            self.planner.fk_wrist(full_q), dtype=float)

    def finish_lift_motion_observation(
        self, *, runner, robot_state, attempt_id: str,
    ) -> dict:
        if (runner is not self.runner or self._lift_start_pair is None or
                self._lift_start_hand_robot is None):
            raise RuntimeError("pre-lift moving-socket observation is missing")
        full_q = np.asarray(getattr(robot_state, "full_q", None), dtype=float)
        if full_q.ndim != 1 or not np.all(np.isfinite(full_q)):
            raise ValueError("post-lift tracker check needs measured joints")
        after = self.next_pair()
        fraction = float(os.environ.get(
            "PRECISION_MVGOTRACK_LIFT_MIN_MOTION_FRACTION", ".5"))
        result = lift_retention_from_motion(
            key_start_world=self._lift_start_pair.key.pose_world,
            key_after_world=after.key.pose_world,
            hand_start_robot=self._lift_start_hand_robot,
            hand_after_robot=np.asarray(
                self.planner.fk_wrist(full_q), dtype=float),
            minimum_motion_fraction=fraction)
        result.update({
            "attempt_id": attempt_id,
            "start_frame_seq": self._lift_start_pair.frame_seq,
            "after_frame_seq": after.frame_seq,
            "start_key_pose": self._lift_start_pair.key.to_record(),
            "after_key_pose": after.key.to_record(),
            "after_socket_pose": after.socket.to_record(),
        })
        path = (Path(runner.output_dir) / "attempts" / attempt_id /
                "mvgotrack_lift_retention.json")
        path.write_text(json.dumps(
            result, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
        result["evidence_path"] = str(path)
        self._lift_start_pair = None
        self._lift_start_hand_robot = None
        return result

    @property
    def current_socket_pose_robot(self) -> np.ndarray:
        value = getattr(self.runner, "_online_socket_pose_robot", None)
        if value is None:
            raise RuntimeError("no synchronized socket pose has been accepted")
        return np.asarray(value, dtype=float).copy()
