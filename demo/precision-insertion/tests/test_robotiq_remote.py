"""Robotiq network adapter preserves the planner/rPR command contract."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time

import msgpack
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from precision_insertion.end_effector import robotiq_q_from_position  # noqa: E402
from precision_insertion.robotiq_remote import RobotiqRemote  # noqa: E402


def _client(states):
    client = object.__new__(RobotiqRemote)
    client.speed = 255
    client.force = 255
    client._last_command_position = 0
    client.sent = []
    client._set_position = lambda position, *, speed, force: (
        client.sent.append((position, speed, force)) or states[0])
    iterator = iter(states)
    client.read_state = lambda: next(iterator)
    return client


def test_open_joint_maps_to_rpr_zero_and_uses_profile_registers():
    final = {"position": 3, "requested_position": 0,
             "object_state": 3, "go_to": True}
    client = _client([final])

    state = client.move(np.asarray([0.0]))

    assert client.sent == [(0, 255, 255)]
    assert state == final


def test_close_until_contact_returns_measured_not_requested_joint():
    moving = {"position": 100, "requested_position": 255,
              "object_state": 0, "go_to": True}
    contact = {"position": 166, "requested_position": 255,
               "object_state": 2, "go_to": True}
    client = _client([moving, contact])

    measured = client.close_until_contact()

    assert client.sent == [(255, 255, 255)]
    np.testing.assert_allclose(measured, robotiq_q_from_position(166))
    assert client.last_close_state == contact


def test_close_records_full_close_without_mislabeling_contact():
    empty = {"position": 230, "requested_position": 255,
             "object_state": 3, "go_to": True}
    client = _client([empty])

    client.close_until_contact()

    assert client.last_close_state == empty


def test_close_ignores_stale_terminal_open_status_after_command():
    stale_open = {"position": 3, "requested_position": 0,
                  "object_state": 3, "go_to": True}
    moving = {"position": 100, "requested_position": 255,
              "object_state": 0, "go_to": True}
    contact = {"position": 166, "requested_position": 255,
               "object_state": 2, "go_to": True}
    client = _client([stale_open, moving, contact])

    measured = client.close_until_contact()

    np.testing.assert_allclose(measured, robotiq_q_from_position(166))
    assert client.last_close_state == contact


def test_open_ignores_stale_terminal_closed_status_after_command():
    stale_closed = {"position": 255, "requested_position": 255,
                    "object_state": 3, "go_to": True}
    moving = {"position": 100, "requested_position": 0,
              "object_state": 0, "go_to": True}
    opened = {"position": 0, "requested_position": 0,
              "object_state": 3, "go_to": True}
    client = _client([stale_closed, moving, opened])

    state = client.move(np.asarray([0.0]))

    assert state == opened


def test_feedback_and_motion_requests_share_one_req_socket_serially():
    class StrictReqSocket:
        def __init__(self):
            self.in_flight = False
            self.types = []

        def send(self, packed):
            if self.in_flight:
                raise AssertionError("REQ send interleaved before its recv")
            self.in_flight = True
            self.types.append(msgpack.unpackb(packed, raw=False)["type"])
            # Release the GIL so the other worker would interleave here if
            # RobotiqRemote did not own a request lock.
            time.sleep(.02)

        def recv(self):
            assert self.in_flight
            self.in_flight = False
            return msgpack.packb({"ok": True}, use_bin_type=True)

    client = object.__new__(RobotiqRemote)
    client._request_lock = threading.RLock()
    client._command = StrictReqSocket()
    with ThreadPoolExecutor(max_workers=2) as pool:
        answers = list(pool.map(
            client._request, ({"type": "read_state"}, {"type": "ping"})))

    assert answers == [{"ok": True}, {"ok": True}]
    assert sorted(client._command.types) == ["ping", "read_state"]


def test_activate_returns_completed_remote_state():
    client = object.__new__(RobotiqRemote)
    client._last_command_position = 0
    client._request = lambda payload: {
        "ok": True,
        "state": {
            "activated": True, "activation_state": 3, "fault": 0,
            "position": 0, "requested_position": 0,
            "object_state": 3,
        },
    } if payload == {"type": "activate"} else None

    state = client.activate()

    assert state["activation_state"] == 3
    assert state["fault"] == 0
    assert client._last_command_position == 0


def test_feedback_reads_capture4_published_state_not_command_port():
    class PublishedState:
        def recv(self):
            return msgpack.packb({
                "type": "gripper_state", "time_ns": 123_000_000_000,
                "state": {
                    "activated": True, "go_to": False,
                    "object_state": 3, "requested_position": 120,
                    "position": 118,
                },
            }, use_bin_type=True)

    class ForbiddenCommand:
        def send(self, _packed):
            raise AssertionError("feedback must not poll the command port")

    client = object.__new__(RobotiqRemote)
    client.timeout_ms = 3000
    client._state_lock = threading.Lock()
    client._state = PublishedState()
    client._command = ForbiddenCommand()
    client._last_command_position = 0

    state = client.get_data()

    assert state["time_ns"] == 123_000_000_000
    assert state["requested_position"] == 120
    np.testing.assert_allclose(state["qpos"], robotiq_q_from_position(118))
    np.testing.assert_allclose(state["action"], robotiq_q_from_position(120))


def test_feedback_skips_one_transient_capture4_serial_error():
    packets = iter((
        {"type": "gripper_error", "time_ns": 122_000_000_000,
         "error": "serial response timeout: got 0/11 bytes ()"},
        {"type": "gripper_state", "time_ns": 123_000_000_000,
         "state": {"activated": True, "go_to": False,
                   "object_state": 2, "requested_position": 255,
                   "position": 166}},
    ))

    class PublishedState:
        def recv(self):
            return msgpack.packb(next(packets), use_bin_type=True)

    client = object.__new__(RobotiqRemote)
    client.timeout_ms = 3000
    client._state_lock = threading.Lock()
    client._state = PublishedState()
    client._last_command_position = 0

    state = client.get_data()

    assert state["time_ns"] == 123_000_000_000
    assert state["object_state"] == 2
    np.testing.assert_allclose(state["qpos"], robotiq_q_from_position(166))
