"""MV-GoTrack bridge for the cylindrical precision-insertion task.

MV-GoTrack publishes a full CAD-frame pose in the frozen camera world frame.
For a D-infinity cylinder, axial yaw and exchange of the two geometrically
identical ends are not observable task variables.  This module therefore
turns the raw pose into the two quantities insertion actually uses:

* the free key end selected by the planned pre-insertion key axis; and
* the unoriented cylinder axis, signed toward that free end.

No score, workspace, jump, or task-success threshold is introduced here.
The publisher's native ``valid`` bit and a finite SE(3) matrix are the only
measurement contract.  Motion bounds remain owned by the existing
same-trial XY/axis planner.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from queue import SimpleQueue
import threading
import time
from typing import Mapping

import numpy as np

from .assets import AssetPaths
from .geometry import validate_se3
from .symmetry import load_axial_symmetry
from .world import validated_frozen_socket_pose


TRACKED_POSE_SCHEMA = "forgehand.tracked_pose.v1"
TRACKED_POSE_SCHEMA_MULTI = "forgehand.tracked_pose.v2"
_JOURNAL_STOP = object()


@dataclass(frozen=True)
class MVGoTrackPose:
    seq: int
    object_name: str
    pose_world: np.ndarray
    valid: bool
    status: str
    score: float | None
    frame_ids: dict[str, int]
    stamp_capture: float
    stamp_publish: float
    calibration_session: str | None
    schema: str = TRACKED_POSE_SCHEMA
    frame_seq: int | None = None
    object_id: int | None = None

    @classmethod
    def from_message(cls, value: Mapping) -> "MVGoTrackPose":
        schema = value.get("schema") if isinstance(value, Mapping) else None
        if schema not in {TRACKED_POSE_SCHEMA, TRACKED_POSE_SCHEMA_MULTI}:
            raise ValueError("MV-GoTrack message has the wrong schema")
        seq = value.get("seq")
        frame_ids = value.get("frame_ids")
        if (type(seq) is not int or seq < 0 or
                value.get("frame") != "world" or
                not isinstance(value.get("object"), str) or
                not value["object"] or type(value.get("valid")) is not bool or
                not isinstance(value.get("status"), str) or
                not isinstance(frame_ids, Mapping) or len(frame_ids) < 2 or
                any(not isinstance(camera, str) or type(frame) is not int
                    for camera, frame in frame_ids.items())):
            raise ValueError("MV-GoTrack message is incomplete")
        capture = float(value.get("stamp_capture", float("nan")))
        publish = float(value.get("stamp_publish", float("nan")))
        if not math.isfinite(capture) or not math.isfinite(publish):
            raise ValueError("MV-GoTrack timestamps must be finite")
        score_value = value.get("score")
        score = None if score_value is None else float(score_value)
        if score is not None and not math.isfinite(score):
            raise ValueError("MV-GoTrack score must be finite when present")
        pose = validate_se3(value.get("T"), name="MV-GoTrack T_world_key")
        frame_seq = value.get("frame_seq")
        object_id = value.get("object_id")
        if schema == TRACKED_POSE_SCHEMA_MULTI and (
                type(frame_seq) is not int or frame_seq < 0 or
                type(object_id) is not int or object_id < 0):
            raise ValueError("multi-object MV-GoTrack identity is incomplete")
        return cls(
            seq=seq, object_name=value["object"], pose_world=pose,
            valid=value["valid"], status=value["status"], score=score,
            frame_ids={str(camera): int(frame)
                       for camera, frame in frame_ids.items()},
            stamp_capture=capture, stamp_publish=publish,
            calibration_session=(
                None if value.get("calib_session") is None else
                str(value["calib_session"])), schema=schema,
            frame_seq=frame_seq, object_id=object_id)

    def to_record(self) -> dict:
        record = {
            "schema": self.schema,
            "seq": self.seq,
            "object": self.object_name,
            "frame": "world",
            "T": self.pose_world.tolist(),
            "valid": self.valid,
            "status": self.status,
            "score": self.score,
            "frame_ids": dict(self.frame_ids),
            "stamp_capture": self.stamp_capture,
            "stamp_publish": self.stamp_publish,
            "calib_session": self.calibration_session,
        }
        if self.frame_seq is not None:
            record["frame_seq"] = self.frame_seq
        if self.object_id is not None:
            record["object_id"] = self.object_id
        return record

class MVGoTrackPoseJournal:
    """Asynchronously preserve every received pose without gating control.

    The subscriber must remain responsive even when the run directory is on
    NAS.  It therefore enqueues immutable JSON records and a separate writer
    owns file I/O.  A writer failure is exposed through ``error`` for offline
    evidence auditing; it is deliberately not raised into robot execution.
    """

    def __init__(self, path: Path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: SimpleQueue[dict | object] = SimpleQueue()
        self._error: str | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._write, name="precision-mvgotrack-journal",
            daemon=True)
        self._thread.start()

    @property
    def error(self) -> str | None:
        return self._error

    def append(self, pose: MVGoTrackPose) -> None:
        if self._closed or self._error is not None:
            return
        record = pose.to_record()
        record["received_unix_ns"] = time.time_ns()
        record["received_monotonic_ns"] = time.monotonic_ns()
        self._queue.put(record)

    def _write(self) -> None:
        try:
            with self.path.open("x", encoding="utf-8", buffering=1) as stream:
                while True:
                    record = self._queue.get()
                    if record is _JOURNAL_STOP:
                        return
                    stream.write(json.dumps(
                        record, sort_keys=True, separators=(",", ":")) + "\n")
        except BaseException as exc:  # evidence failure must not stop motion
            self._error = repr(exc)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(_JOURNAL_STOP)
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            self._error = "journal writer did not stop within 5 seconds"
            return
        if self._error is not None:
            error_path = self.path.with_name(self.path.stem + "_error.json")
            try:
                error_path.write_text(json.dumps({
                    "schema": "precision_insertion_mvgotrack_journal_error_v1",
                    "journal": str(self.path),
                    "error": self._error,
                }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            except OSError:
                pass


class MVGoTrackSubscriber:
    """Keep the newest tracker message while robot stages continue to run."""

    def __init__(self, endpoint: str, *, expected_object: str,
                 journal_path: Path | None = None):
        if (not isinstance(endpoint, str) or not endpoint.startswith("tcp://") or
                not isinstance(expected_object, str) or not expected_object):
            raise ValueError("MV-GoTrack needs a TCP endpoint and object name")
        try:
            import zmq
        except ImportError as exc:  # pragma: no cover - deployment dependency
            raise RuntimeError("pyzmq is required by MV-GoTrack mode") from exc
        self.endpoint = endpoint
        self.expected_object = expected_object
        self._zmq = zmq
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self._socket.setsockopt(zmq.CONFLATE, 1)
        self._socket.connect(endpoint)
        self._condition = threading.Condition()
        self._latest: MVGoTrackPose | None = None
        self._error: BaseException | None = None
        self._closed = False
        self._journal = (None if journal_path is None else
                         MVGoTrackPoseJournal(journal_path))
        self._thread = threading.Thread(
            target=self._receive, name="precision-mvgotrack-sub", daemon=True)
        self._thread.start()

    def _receive(self) -> None:
        try:
            while True:
                with self._condition:
                    if self._closed:
                        return
                if not self._socket.poll(100):
                    continue
                message = self._socket.recv_json()
                pose = MVGoTrackPose.from_message(message)
                if pose.object_name != self.expected_object:
                    continue
                if self._journal is not None:
                    self._journal.append(pose)
                with self._condition:
                    self._latest = pose
                    self._condition.notify_all()
        except BaseException as exc:
            with self._condition:
                if not self._closed:
                    self._error = exc
                    self._condition.notify_all()

    def newest_seq(self) -> int:
        with self._condition:
            return -1 if self._latest is None else self._latest.seq

    def wait_for_valid(self, *, after_seq: int, timeout_s: float) -> MVGoTrackPose:
        """Return one native-valid pose newer than ``after_seq``.

        Waiting for a new processed frame is a temporal association contract,
        not a pose-quality gate.  In particular, no elapsed-age, score, jump,
        or workspace limit is applied by this subscriber.
        """
        if type(after_seq) is not int or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("tracker wait needs an integer sequence and timeout")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                if self._error is not None:
                    raise RuntimeError("MV-GoTrack subscriber stopped") from self._error
                pose = self._latest
                if pose is not None and pose.seq > after_seq and pose.valid:
                    return pose
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    detail = "no message" if pose is None else (
                        f"latest seq={pose.seq} valid={pose.valid} status={pose.status}")
                    raise TimeoutError(
                        f"no new native-valid MV-GoTrack pose within {timeout_s:g}s ({detail})")
                self._condition.wait(min(remaining, .1))

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
        self._thread.join(timeout=2.)
        self._socket.close(linger=0)
        self._context.term()
        if self._journal is not None:
            self._journal.close()

@dataclass(frozen=True)
class MVGoTrackPosePair:
    """Key and socket estimates produced from the same capture frame set."""

    frame_seq: int
    key: MVGoTrackPose
    socket: MVGoTrackPose


class MVGoTrackMultiSubscriber:
    """Collect native multi-object publications into same-frame pose pairs.

    MV-GoTrack v2 emits multipart messages on ``pose/<object>``.  The socket
    and key must share ``frame_seq``; pairing merely enforces temporal
    association and introduces no confidence, jump, or workspace gate.
    """

    def __init__(self, endpoint: str, *, key_object: str, socket_object: str,
                 journal_path: Path | None = None):
        if (not isinstance(endpoint, str) or not endpoint.startswith("tcp://") or
                not key_object or not socket_object or key_object == socket_object):
            raise ValueError("multi-object tracking needs one endpoint and two objects")
        try:
            import zmq
        except ImportError as exc:  # pragma: no cover - deployment dependency
            raise RuntimeError("pyzmq is required by MV-GoTrack mode") from exc
        self.endpoint = endpoint
        self.key_object = key_object
        self.socket_object = socket_object
        self._objects = {key_object, socket_object}
        self._zmq = zmq
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt_string(zmq.SUBSCRIBE, "pose/")
        self._socket.setsockopt(zmq.RCVHWM, 16)
        self._socket.connect(endpoint)
        self._condition = threading.Condition()
        self._frames: dict[int, dict[str, MVGoTrackPose]] = {}
        self._latest_frame_seq = -1
        self._error: BaseException | None = None
        self._closed = False
        self._journal = (None if journal_path is None else
                         MVGoTrackPoseJournal(journal_path))
        self._thread = threading.Thread(
            target=self._receive, name="precision-mvgotrack-multi-sub",
            daemon=True)
        self._thread.start()

    def _receive(self) -> None:
        try:
            while True:
                with self._condition:
                    if self._closed:
                        return
                if not self._socket.poll(100):
                    continue
                parts = self._socket.recv_multipart()
                if len(parts) != 2:
                    continue
                pose = MVGoTrackPose.from_message(json.loads(parts[1]))
                if (pose.schema != TRACKED_POSE_SCHEMA_MULTI or
                        pose.object_name not in self._objects or
                        pose.frame_seq is None):
                    continue
                topic = parts[0].decode("utf-8")
                if topic != f"pose/{pose.object_name}":
                    continue
                if self._journal is not None:
                    self._journal.append(pose)
                with self._condition:
                    self._frames.setdefault(pose.frame_seq, {})[
                        pose.object_name] = pose
                    self._latest_frame_seq = max(
                        self._latest_frame_seq, pose.frame_seq)
                    cutoff = self._latest_frame_seq - 16
                    self._frames = {frame: values for frame, values in
                                    self._frames.items() if frame >= cutoff}
                    self._condition.notify_all()
        except BaseException as exc:
            with self._condition:
                if not self._closed:
                    self._error = exc
                    self._condition.notify_all()

    def newest_frame_seq(self) -> int:
        with self._condition:
            return self._latest_frame_seq

    def wait_for_pair(self, *, after_frame_seq: int,
                      timeout_s: float) -> MVGoTrackPosePair:
        if (type(after_frame_seq) is not int or not math.isfinite(timeout_s) or
                timeout_s <= 0):
            raise ValueError("pose-pair wait needs an integer frame and timeout")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                if self._error is not None:
                    raise RuntimeError("multi-object subscriber stopped") from self._error
                for frame in sorted(self._frames):
                    values = self._frames[frame]
                    if (frame > after_frame_seq and self.key_object in values and
                            self.socket_object in values and
                            values[self.key_object].valid and
                            values[self.socket_object].valid):
                        return MVGoTrackPosePair(
                            frame_seq=frame, key=values[self.key_object],
                            socket=values[self.socket_object])
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "no same-frame native-valid key/socket poses within "
                        f"{timeout_s:g}s")
                self._condition.wait(min(remaining, .1))
    def close(self) -> None:

        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
        self._thread.join(timeout=2.)
        self._socket.close(linger=0)
        self._context.term()
        if self._journal is not None:
            self._journal.close()


def symmetry_reduced_alignment(
    *, tracked_pose_world: np.ndarray, T_world_robot: np.ndarray,
    T_robot_socket: np.ndarray, T_robot_key_nominal: np.ndarray,
    object_root: Path, key_object: str, task_geometry: Mapping,
) -> dict:
    """Map one raw key pose to task-relevant socket-frame tip and axis.

    ``Dinf`` permits arbitrary axial yaw and end exchange.  The planned
    pre-insertion pose supplies only the sign of the free insertion end; it
    does not replace the measured center or tilt.  Consequently raw tracker
    yaw cannot leak into the robot correction.
    """
    tracked_world = validate_se3(tracked_pose_world, name="tracked key pose")
    world_robot = validate_se3(T_world_robot, name="T_world_robot")
    robot_socket = validate_se3(T_robot_socket, name="T_robot_socket")
    nominal = validate_se3(T_robot_key_nominal, name="nominal key pose")
    symmetry = load_axial_symmetry(Path(object_root), key_object)
    if not symmetry.end_exchange:
        raise ValueError("cylindrical key tracking expects Dinf end exchange")
    key_frame = task_geometry.get("key_frame")
    if not isinstance(key_frame, Mapping):
        raise ValueError("task geometry lacks key_frame")
    tip_z = float(key_frame.get("tip_z_m", float("nan")))
    key_axis = np.asarray(key_frame.get("insertion_axis"), dtype=float)
    if (key_axis.shape != (3,) or not np.all(np.isfinite(key_axis)) or
            np.linalg.norm(key_axis) <= 1e-12 or not math.isfinite(tip_z)):
        raise ValueError("task key tip/axis is invalid")
    key_axis /= np.linalg.norm(key_axis)
    if abs(float(np.dot(key_axis, symmetry.axis_local))) < 1. - 1e-6:
        raise ValueError("task insertion axis differs from symmetry axis")

    tracked_robot = validate_se3(
        np.linalg.inv(world_robot) @ tracked_world,
        name="tracked T_robot_key")
    center_robot = (tracked_robot[:3, :3] @ symmetry.center_local +
                    tracked_robot[:3, 3])
    measured_axis = tracked_robot[:3, :3] @ symmetry.axis_local
    measured_axis /= np.linalg.norm(measured_axis)
    nominal_axis = nominal[:3, :3] @ key_axis
    nominal_axis /= np.linalg.norm(nominal_axis)
    end_exchanged = float(np.dot(measured_axis, nominal_axis)) < 0.
    if end_exchanged:
        measured_axis = -measured_axis

    tip_local = np.array([0., 0., tip_z])
    half_extent = abs(float(np.dot(
        tip_local - symmetry.center_local, symmetry.axis_local)))
    if half_extent <= 0:
        raise ValueError("key tip must differ from its Dinf symmetry center")
    tip_robot = center_robot + half_extent * measured_axis
    socket_robot = np.linalg.inv(robot_socket)
    tip_socket = socket_robot[:3, :3] @ tip_robot + socket_robot[:3, 3]
    axis_socket = socket_robot[:3, :3] @ measured_axis
    axis_socket /= np.linalg.norm(axis_socket)
    preinsert = validate_se3(
        task_geometry.get("T_socket_key_preinsert"),
        name="T_socket_key_preinsert")
    target_tip_socket = (preinsert @ np.r_[tip_local, 1.])[:3]
    target_axis_socket = preinsert[:3, :3] @ key_axis
    target_axis_socket /= np.linalg.norm(target_axis_socket)
    translation_correction = target_tip_socket - tip_socket
    correction = translation_correction[:2]
    return {
        "status": "diagnostic_metric_xy_correction",
        "reason": "mvgotrack_relative_pose_symmetry_reduced",
        "xy_source": "mvgotrack_relative_6d_pose",
        "estimator": "mvgotrack_symmetry_reduced_6d",
        "tip_socket_m": tip_socket.tolist(),
        "insertion_axis_socket": axis_socket.tolist(),
        "target_tip_socket_m": target_tip_socket.tolist(),
        "target_insertion_axis_socket": target_axis_socket.tolist(),
        "translation_correction_socket_m": translation_correction.tolist(),
        "xy_correction_socket_m": correction.tolist(),
        "xy_correction_norm_m": float(np.linalg.norm(correction)),
        "axis_translation_correction_socket_m": float(
            translation_correction[2]),
        "symmetry_reduction": {
            "type": "Dinf",
            "axial_yaw_used": False,
            "end_exchange_applied": end_exchanged,
            "center_local_m": symmetry.center_local.tolist(),
            "axis_local": symmetry.axis_local.tolist(),
            "free_tip_half_extent_m": half_extent,
            "sign_reference": "planned_T_robot_key_preinsert_axis",
        },
    }

def canonicalize_axisymmetric_socket_pose(
    *, tracked_pose_world: np.ndarray, T_world_robot: np.ndarray,
    nominal_socket_robot: np.ndarray,
) -> np.ndarray:
    """Reduce a cylindrical socket pose to tracked center and signed axis.

    A round socket has no observable axial yaw.  Preserve the tracked center
    and axis, anchor the opening direction to the initialized socket +Z, and
    choose the remaining yaw gauge from the initialized +X direction.
    """
    world_robot = validate_se3(T_world_robot, name="T_world_robot")
    nominal = validate_se3(nominal_socket_robot, name="nominal T_robot_socket")
    tracked = validate_se3(
        np.linalg.inv(world_robot) @ validate_se3(
            tracked_pose_world, name="tracked T_world_socket"),
        name="tracked T_robot_socket")
    z_axis = tracked[:3, 2].copy()
    z_axis /= np.linalg.norm(z_axis)
    if float(z_axis @ nominal[:3, 2]) < 0.:
        z_axis = -z_axis
    x_axis = nominal[:3, 0] - z_axis * float(nominal[:3, 0] @ z_axis)
    if np.linalg.norm(x_axis) <= 1e-9:
        x_axis = nominal[:3, 1] - z_axis * float(nominal[:3, 1] @ z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    result = np.eye(4)
    result[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    result[:3, 3] = tracked[:3, 3]
    return validate_se3(result, name="symmetry-reduced T_robot_socket")


def average_axisymmetric_socket_poses(
    poses_robot: list[np.ndarray], *, nominal_socket_robot: np.ndarray,
) -> np.ndarray:
    """Average only the observable C-infinity center and signed +Z axis."""
    if not poses_robot:
        raise ValueError("socket pose average requires at least one pose")
    nominal = validate_se3(
        nominal_socket_robot, name="nominal T_robot_socket")
    centers, axes = [], []
    for index, value in enumerate(poses_robot):
        pose = validate_se3(value, name=f"socket pose sample {index}")
        axis = pose[:3, 2].copy()
        axis /= np.linalg.norm(axis)
        if float(axis @ nominal[:3, 2]) < 0.:
            axis = -axis
        centers.append(pose[:3, 3])
        axes.append(axis)
    z_axis = np.mean(np.asarray(axes), axis=0)
    if np.linalg.norm(z_axis) <= 1e-9:
        raise ValueError("socket pose average has an undefined opening axis")
    z_axis /= np.linalg.norm(z_axis)
    x_axis = nominal[:3, 0] - z_axis * float(nominal[:3, 0] @ z_axis)
    if np.linalg.norm(x_axis) <= 1e-9:
        x_axis = nominal[:3, 1] - z_axis * float(nominal[:3, 1] @ z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    result = np.eye(4)
    result[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    result[:3, 3] = np.mean(np.asarray(centers), axis=0)
    return validate_se3(result, name="temporally averaged T_robot_socket")


def socket_motion(
    reference_socket_robot: np.ndarray, current_socket_robot: np.ndarray,
) -> dict:
    """Return translation and axis change; axial yaw is intentionally absent."""
    reference = validate_se3(reference_socket_robot, name="reference socket")
    current = validate_se3(current_socket_robot, name="current socket")
    translation = current[:3, 3] - reference[:3, 3]
    cosine = float(np.clip(reference[:3, 2] @ current[:3, 2], -1., 1.))
    return {
        "translation_robot_m": translation.tolist(),
        "translation_norm_m": float(np.linalg.norm(translation)),
        "axis_change_rad": float(math.acos(cosine)),
    }


def socket_motion_exceeds_alignment(
    reference_socket_robot: np.ndarray, current_socket_robot: np.ndarray,
    *, translation_tolerance_m: float, axis_tolerance_rad: float,
) -> tuple[bool, dict]:
    """Use the task's existing alignment tolerances as a re-correction rule."""
    if (not math.isfinite(translation_tolerance_m) or
            translation_tolerance_m < 0 or not math.isfinite(axis_tolerance_rad) or
            axis_tolerance_rad < 0):
        raise ValueError("socket motion tolerances must be finite and nonnegative")
    motion = socket_motion(reference_socket_robot, current_socket_robot)
    moved = bool(motion["translation_norm_m"] > translation_tolerance_m or
                 motion["axis_change_rad"] > axis_tolerance_rad)
    return moved, {**motion,
                   "translation_tolerance_m": translation_tolerance_m,
                   "axis_tolerance_rad": axis_tolerance_rad,
                   "requires_recorrection": moved}


def alignment_from_tracker_pair(
    *, runner, pair: MVGoTrackPosePair,
    socket_pose_robot: np.ndarray | None = None,
    key_pose_robot: np.ndarray | None = None,
) -> dict:
    """Build a key-to-current-socket alignment from one synchronized frame."""
    paths = AssetPaths(Path(runner.shared_root), runner.mode)
    geometry = json.loads(paths.task_geometry.read_text(encoding="utf-8"))
    nominal_socket = validated_frozen_socket_pose(
        mode=runner.mode, shared_root=runner.shared_root,
        calibration=runner.calibration)
    world_robot = np.asarray(runner.calibration.record["c2r"], dtype=float)
    socket = (canonicalize_axisymmetric_socket_pose(
        tracked_pose_world=pair.socket.pose_world,
        T_world_robot=world_robot, nominal_socket_robot=nominal_socket)
        if socket_pose_robot is None else
        validate_se3(socket_pose_robot, name="current T_robot_socket"))
    tracked_key_world = (
        pair.key.pose_world if key_pose_robot is None else
        validate_se3(world_robot, name="T_world_robot") @ validate_se3(
            key_pose_robot, name="FK-derived T_robot_key"))
    alignment = symmetry_reduced_alignment(
        tracked_pose_world=tracked_key_world, T_world_robot=world_robot,
        T_robot_socket=socket,
        T_robot_key_nominal=(
            runner._postlift_preflight.targets.T_robot_key_preinsert),
        object_root=paths.object_root, key_object=runner.mode.key_object,
        task_geometry=geometry)
    alignment.update({
        "reason": "mvgotrack_synchronized_key_socket_pose",
        "frame_seq": pair.frame_seq,
        "T_robot_socket": socket.tolist(),
        "inlier_cameras": sorted(set(pair.key.frame_ids) &
                                  set(pair.socket.frame_ids)),
        "tracker_pose": pair.key.to_record(),
        "key_pose_source": (
            "mvgotrack_raw" if key_pose_robot is None else
            "measured_wrist_fk_plus_selected_grasp_relation"),
        "socket_tracker_pose": pair.socket.to_record(),
        "socket_symmetry_reduction": {
            "type": "Cinf", "axial_yaw_used": False,
            "opening_axis_sign": "anchored_to_initialized_socket_plus_z",
        },
    })
    return alignment

def alignment_from_tracker(*, runner, pose: MVGoTrackPose) -> dict:
    """Build the existing same-trial alignment record from MV-GoTrack."""
    paths = AssetPaths(Path(runner.shared_root), runner.mode)
    geometry = json.loads(paths.task_geometry.read_text(encoding="utf-8"))
    socket = validated_frozen_socket_pose(
        mode=runner.mode, shared_root=runner.shared_root,
        calibration=runner.calibration)
    alignment = symmetry_reduced_alignment(
        tracked_pose_world=pose.pose_world,
        T_world_robot=np.asarray(runner.calibration.record["c2r"], dtype=float),
        T_robot_socket=socket,
        T_robot_key_nominal=(
            runner._postlift_preflight.targets.T_robot_key_preinsert),
        object_root=paths.object_root, key_object=runner.mode.key_object,
        task_geometry=geometry)
    alignment["inlier_cameras"] = sorted(pose.frame_ids)
    alignment["tracker_pose"] = pose.to_record()
    return alignment
