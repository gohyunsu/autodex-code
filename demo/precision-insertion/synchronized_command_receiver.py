"""Reliable control receiver for a dedicated precision init daemon."""

from __future__ import annotations

from collections import deque
import threading

import zmq


class SynchronizedCommandReceiver:
    """Order payload delivery, wait for init readiness, and deduplicate runs.

    This class is process-local to the dedicated precision daemon.  It does
    not modify the shared ParaDex service or its on-disk installation.
    """

    def __init__(self, event_dict=None, port: int = 6890,
                 init_timeout_s: float = 180.0):
        self.port = int(port)
        self.event_dict = event_dict or {}
        self.event_info = {}
        self.init_timeout_s = float(init_timeout_s)
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.bind(f"tcp://*:{self.port}")
        self.exit_event = threading.Event()
        self._completion_events = {
            name: threading.Event() for name in self.event_dict}
        self._completion_errors = {}
        self._seen_run_ids = set()
        self._seen_run_order = deque(maxlen=512)
        self.thread = threading.Thread(
            target=self._recv_loop, daemon=True,
            name=f"precision-command-{self.port}")
        self.thread.start()
        print(f"[SynchronizedCommandReceiver] Listening on port {self.port}")

    def complete(self, command: str, error=None) -> None:
        """Publish completion of a synchronous command to its REP waiter."""
        if command not in self._completion_events:
            return
        self._completion_errors[command] = (
            None if error is None else str(error))
        self._completion_events[command].set()

    def _remember_run(self, request_id: int) -> None:
        if len(self._seen_run_order) == self._seen_run_order.maxlen:
            expired = self._seen_run_order.popleft()
            self._seen_run_ids.discard(expired)
        self._seen_run_order.append(request_id)
        self._seen_run_ids.add(request_id)

    def _response(self, command: str, info) -> dict:
        event = self.event_dict.get(command)
        if event is None:
            return {"state": "error", "message": f"Unknown command: {command}"}
        if not isinstance(info, dict):
            return {"state": "error", "message": "Command info must be an object"}

        if command == "run":
            request_id = info.get("request_id")
            if type(request_id) is not int or request_id <= 0:
                return {"state": "error",
                        "message": "run needs a positive request_id"}
            if request_id in self._seen_run_ids:
                return {
                    "state": "success", "duplicate": True,
                    "message": (f"run {request_id} already accepted; "
                                "duplicate suppressed"),
                }
            if event.is_set():
                return {"state": "error", "message": "run already in progress"}
            # Critical ordering: daemon must never observe a new event with the
            # previous request's payload.
            self.event_info[command] = dict(info)
            self._remember_run(request_id)
            event.set()
            return {
                "state": "success", "request_id": request_id,
                "message": f"run {request_id} accepted",
            }

        if event.is_set():
            return {"state": "error",
                    "message": f"{command} already in progress"}
        completion = self._completion_events[command]
        completion.clear()
        self._completion_errors.pop(command, None)
        self.event_info[command] = dict(info)
        event.set()
        if command == "exit":
            return {"state": "success", "message": "exit accepted"}
        if not completion.wait(self.init_timeout_s):
            return {
                "state": "error",
                "message": (f"{command} did not complete within "
                            f"{self.init_timeout_s:.0f}s"),
            }
        error = self._completion_errors.pop(command, None)
        if error is not None:
            return {"state": "error",
                    "message": f"{command} failed: {error}"}
        return {"state": "success", "message": f"{command} ready"}

    def _recv_loop(self) -> None:
        while not self.exit_event.is_set():
            try:
                if not self.socket.poll(timeout=100):
                    continue
                request = self.socket.recv_json()
                response = self._response(
                    str(request.get("command", "")), request.get("info", {}))
                self.socket.send_json(response)
            except zmq.ContextTerminated:
                return
            except Exception as exc:
                try:
                    self.socket.send_json(
                        {"state": "error", "message": str(exc)})
                except Exception:
                    pass

    def start(self) -> None:
        """Compatibility no-op; construction already starts the receiver."""

    def end(self) -> None:
        self.exit_event.set()
        self.thread.join(timeout=2.0)
        self.socket.close()
        self.context.term()
