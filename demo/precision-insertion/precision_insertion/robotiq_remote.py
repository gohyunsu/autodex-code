"""Robotiq 2F-85 client for the Capture4-owned RS-485 server.

The camera PC owns the serial adapter.  This module deliberately contains
only the network client used by the precision runtime, so installing or
changing the shared Capture4 service is not part of a robot episode.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from typing import Any

import msgpack
import numpy as np
import zmq

from .end_effector import robotiq_position_from_q, robotiq_q_from_position


class RobotiqRemote:
    """ParaDex-like controller facade backed by Capture4 ZMQ."""

    def __init__(self, host: str | None = None, *, command_port: int | None = None,
                 state_port: int | None = None, timeout_ms: int = 3000) -> None:
        self.host = host or os.environ.get(
            "PRECISION_ROBOTIQ_HOST", "147.46.219.136")
        self.command_port = int(command_port or os.environ.get(
            "PRECISION_ROBOTIQ_COMMAND_PORT", "5565"))
        self.state_port = int(state_port or os.environ.get(
            "PRECISION_ROBOTIQ_STATE_PORT", "5566"))
        self.timeout_ms = int(timeout_ms)
        self.speed = int(os.environ.get("PRECISION_ROBOTIQ_SPEED", "255"))
        self.force = int(os.environ.get("PRECISION_ROBOTIQ_FORCE", "255"))
        if not 0 <= self.speed <= 255 or not 0 <= self.force <= 255:
            raise ValueError("Robotiq speed and force must be in [0, 255]")
        self._context = zmq.Context()
        # The session-long feedback sampler calls get_data() while the motion
        # thread calls move().  A ZMQ REQ socket permits exactly one
        # send/receive exchange at a time; serialize those exchanges instead
        # of allowing the two threads to put the socket into EFSM state.
        self._request_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._command = self._new_command_socket()
        self._state = self._context.socket(zmq.SUB)
        self._state.setsockopt(zmq.SUBSCRIBE, b"")
        # Only the newest 50 Hz status packet is useful to robot feedback and
        # motion-completion checks.  Do not let an old queue build while
        # cuRobo or a VLM occupies the main thread.
        self._state.setsockopt(zmq.CONFLATE, 1)
        self._state.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self._state.setsockopt(zmq.LINGER, 0)
        self._state.connect(f"tcp://{self.host}:{self.state_port}")
        self._last_command_position = 0
        # Exact terminal status returned by the most recent close command.
        # `object_state == 2` means the fingers stopped on an object while
        # closing; `3` means they reached the requested fully-closed position.
        # Keep this state beside the measured planner joint so reset logic can
        # distinguish a real regrasp from an empty close.
        self.last_close_state: dict[str, Any] | None = None
        self.save_path: str | None = None

    def _new_command_socket(self):
        socket = self._context.socket(zmq.REQ)
        socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(f"tcp://{self.host}:{self.command_port}")
        return socket

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._request_lock:
            try:
                self._command.send(msgpack.packb(payload, use_bin_type=True))
                packed = self._command.recv()
            except zmq.Again as exc:
                self._command.close(linger=0)
                self._command = self._new_command_socket()
                raise TimeoutError(
                    f"Capture4 Robotiq request timed out: "
                    f"{payload['type']}") from exc
        response = msgpack.unpackb(packed, raw=False)
        if response.get("ok") is not True:
            raise RuntimeError(response.get("error", "Robotiq request failed"))
        return response

    @staticmethod
    def _state_body(response: dict[str, Any]) -> dict[str, Any]:
        state = response.get("state")
        if not isinstance(state, dict):
            raise RuntimeError("Capture4 Robotiq response has no state")
        return state

    def ping(self) -> dict[str, Any]:
        return self._request({"type": "ping"})

    def activate(self) -> dict[str, Any]:
        """Reset/activate on the serial owner and return completed status."""
        response = self._request({"type": "activate"})
        state = self._state_body(response)
        self._last_command_position = int(state.get(
            "requested_position", self._last_command_position))
        return state

    def read_state(self) -> dict[str, Any]:
        # Capture4 already polls the serial device and publishes status at
        # 50 Hz.  Reading that stream avoids issuing a second Modbus
        # transaction for every feedback-sampler tick.  The lock is required
        # because the sampler and the motion-completion loop share this SUB
        # socket, just as they share the command socket above.
        deadline = time.monotonic() + self.timeout_ms / 1000.0
        last_error: str | None = None
        while True:
            try:
                with self._state_lock:
                    packed = self._state.recv()
            except zmq.Again as exc:
                detail = f"; last device error: {last_error}" if last_error else ""
                raise TimeoutError(
                    f"Capture4 Robotiq state stream timed out{detail}") from exc
            response = msgpack.unpackb(packed, raw=False)
            if response.get("type") != "gripper_error":
                break
            # Capture4 publishes one error packet when a single Modbus poll
            # misses its 11-byte reply.  The next 50 Hz status packet normally
            # contains the valid state.  Do not turn that one dropped serial
            # sample into a robot-episode abort; keep the existing timeout as
            # the bound for a genuinely unavailable gripper.
            last_error = str(response.get(
                "error", "Capture4 Robotiq state stream failed"))
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Capture4 Robotiq state stream remained unavailable; "
                    f"last device error: {last_error}")
        if response.get("type") != "gripper_state":
            raise RuntimeError("Capture4 Robotiq state stream is malformed")
        state = self._state_body(response)
        self._last_command_position = int(state.get(
            "requested_position", self._last_command_position))
        return {**state, "time_ns": int(response.get("time_ns", time.time_ns()))}

    def get_data(self) -> dict[str, Any]:
        state = self.read_state()
        state["qpos"] = robotiq_q_from_position(state["position"])
        state["action"] = robotiq_q_from_position(
            state.get("requested_position", self._last_command_position))
        state["time"] = state["time_ns"] / 1e9
        return state

    def _set_position(self, position: int, *, speed: int, force: int) -> dict:
        response = self._request({
            "type": "set_position", "position": int(position),
            "speed": int(speed), "force": int(force),
        })
        self._last_command_position = int(position)
        return self._state_body(response)

    @staticmethod
    def _motion_finished_for_target(state: dict[str, Any], target: int) -> bool:
        """Return true only for a terminal status belonging to this command.

        The RS-485 server writes the command registers and immediately reads
        one status packet. On the real 2F-85 that first packet can still
        describe the preceding command (for example, fully open with
        object_state == 3 immediately after requesting a close). Matching
        requested_position prevents that stale packet from being mistaken
        for completion. A normal target completion must also report the
        requested physical position; contact states are already terminal.
        """
        try:
            requested = int(state.get("requested_position", -1))
            position = int(state.get("position", -1))
            object_state = int(state.get("object_state", -1))
        except (TypeError, ValueError):
            return False
        if requested != int(target):
            return False
        if object_state in (1, 2):
            return True
        if object_state != 3:
            return False
        # The commissioned gripper reports rPO=3 at its mechanical open stop
        # and rPO=230 at its mechanical closed stop for rPR=255. These are
        # device endpoints, not object contact; callers still distinguish
        # object_state 2 (held object) from object_state 3 (empty/full travel).
        if int(target) == 255:
            return position >= 225
        return abs(position - int(target)) <= 5

    def move(self, q: np.ndarray, *, speed: int | None = None,
             force: int | None = None,
             wait: bool = True, timeout_s: float = 5.0) -> dict[str, Any]:
        """Command one planner-space joint and optionally wait for completion."""
        target = robotiq_position_from_q(q)
        state = self._set_position(
            target, speed=self.speed if speed is None else speed,
            force=self.force if force is None else force)
        if not wait:
            return state
        deadline = time.monotonic() + float(timeout_s)
        while True:
            if self._motion_finished_for_target(state, target):
                return state
            if time.monotonic() >= deadline:
                raise TimeoutError("Robotiq motion did not finish within timeout")
            time.sleep(0.02)
            state = self.read_state()

    def close_until_contact(self, *, speed: int | None = None,
                            force: int | None = None,
                            timeout_s: float = 5.0) -> np.ndarray:
        self.last_close_state = None
        state = self._set_position(
            255, speed=self.speed if speed is None else speed,
            force=self.force if force is None else force)
        deadline = time.monotonic() + float(timeout_s)
        while True:
            if self._motion_finished_for_target(state, 255):
                self.last_close_state = dict(state)
                return robotiq_q_from_position(state["position"])
            if time.monotonic() >= deadline:
                raise TimeoutError("Robotiq close did not finish within timeout")
            time.sleep(0.02)
            state = self.read_state()

    def start(self, save_path: str) -> None:
        Path(save_path).mkdir(parents=True, exist_ok=True)
        self.save_path = str(save_path)

    def stop(self) -> None:
        self.save_path = None

    def end(self) -> None:
        self._command.close(linger=0)
        self._state.close(linger=0)
        self._context.term()
