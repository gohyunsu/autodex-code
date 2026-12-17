"""Control protocol guarantees for the dedicated precision daemon."""

from collections import deque
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synchronized_command_receiver import (
    SynchronizedCommandReceiver,
)


def _receiver():
    receiver = SynchronizedCommandReceiver.__new__(
        SynchronizedCommandReceiver)
    receiver.event_dict = {name: threading.Event()
                           for name in ("init", "run", "exit")}
    receiver.event_info = {}
    receiver.init_timeout_s = 1.0
    receiver._completion_events = {
        name: threading.Event() for name in receiver.event_dict}
    receiver._completion_errors = {}
    receiver._seen_run_ids = set()
    receiver._seen_run_order = deque(maxlen=4)
    return receiver


def test_init_payload_precedes_event_and_ack_waits_for_ready():
    receiver = _receiver()
    result = []
    worker = threading.Thread(
        target=lambda: result.append(receiver._response(
            "init", {"obj_name": "bread"})))
    worker.start()
    assert receiver.event_dict["init"].wait(0.5)
    assert receiver.event_info["init"] == {"obj_name": "bread"}
    assert worker.is_alive()
    receiver.complete("init")
    worker.join(0.5)
    assert result == [{"state": "success", "message": "init ready"}]


def test_duplicate_run_id_is_acknowledged_without_second_event():
    receiver = _receiver()
    first = receiver._response("run", {"request_id": 42, "prompt": "bread"})
    assert first["state"] == "success"
    assert receiver.event_dict["run"].is_set()
    receiver.event_dict["run"].clear()
    duplicate = receiver._response(
        "run", {"request_id": 42, "prompt": "holder"})
    assert duplicate["state"] == "success"
    assert duplicate["duplicate"] is True
    assert not receiver.event_dict["run"].is_set()
    assert receiver.event_info["run"]["prompt"] == "bread"


def test_second_run_is_rejected_while_first_is_active():
    receiver = _receiver()
    receiver._response("run", {"request_id": 1})
    busy = receiver._response("run", {"request_id": 2})
    assert busy == {"state": "error", "message": "run already in progress"}
    assert receiver.event_info["run"]["request_id"] == 1
