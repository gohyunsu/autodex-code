"""ParaDex-reader-compatible client for the experiment-owned HTTP stream."""

from __future__ import annotations

import http.client
import os
import struct
import threading
from urllib.parse import urlparse

import cv2
import numpy as np


_HEADER = struct.Struct("!QQI")


def _read_exact(response: http.client.HTTPResponse, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = response.read(size - len(chunks))
        if not chunk:
            raise EOFError("remote camera stream closed")
        chunks.extend(chunk)
    return bytes(chunks)


class _Stream:
    def __init__(self, base_url: str, camera: str):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError("remote camera URL must be an http URL")
        self.connection = http.client.HTTPConnection(
            parsed.hostname, parsed.port or 80, timeout=10)
        prefix = parsed.path.rstrip("/")
        self.connection.request("GET", f"{prefix}/stream/{camera}")
        self.response = self.connection.getresponse()
        if self.response.status != 200:
            raise ConnectionError(
                f"remote camera {camera} returned HTTP {self.response.status}")

    def read(self, *, timeout_s: float) -> tuple[np.ndarray, int]:
        sock = getattr(self.connection, "sock", None)
        if sock is None:
            raw = getattr(getattr(self.response, "fp", None), "raw", None)
            sock = getattr(raw, "_sock", None)
        if sock is not None:
            sock.settimeout(timeout_s)
        frame_id, _stamp_ns, size = _HEADER.unpack(
            _read_exact(self.response, _HEADER.size))
        encoded = np.frombuffer(_read_exact(self.response, size), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("remote camera JPEG decode failed")
        return image, int(frame_id)

    def close(self) -> None:
        self.response.close()
        self.connection.close()


class RemoteHttpCameraReader:
    """Small subset of ``MultiCameraReader`` consumed by InitDaemon."""

    def __init__(self, camera_names, *, base_url: str):
        self.camera_names = [str(name) for name in camera_names]
        self._base_url = str(base_url)
        # Open a fresh HTTP stream for each snapshot request. Keeping the
        # streams connected while FoundPose is idle lets encoded frames pile
        # up in the TCP receive queues, so the next request would consume an
        # old frame rather than the current camera view.
        self._stream_factory = lambda name: _Stream(self._base_url, name)

    def wait_for_new_frames(self, timeout: float = 5.0):
        if not 0 < timeout <= 30:
            raise ValueError("camera timeout must be in (0, 30] seconds")
        output, errors = {}, []
        lock = threading.Lock()

        def receive(name: str) -> None:
            stream = None
            try:
                stream = self._stream_factory(name)
                row = stream.read(timeout_s=timeout)
                with lock:
                    output[name] = row
            except Exception as exc:  # surfaced after all readers return
                with lock:
                    errors.append((name, exc))
            finally:
                if stream is not None:
                    stream.close()

        threads = [threading.Thread(target=receive, args=(name,), daemon=True)
                   for name in self.camera_names]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        # Normal precision-insertion runs require every configured camera.
        # Partial evidence is reserved for the explicit view-ablation profile;
        # it must never silently leak into the four-view experiment path.
        allow_partial = os.environ.get(
            "PRECISION_REMOTE_CAMERA_ALLOW_PARTIAL", "0") == "1"
        if errors and (not allow_partial or not output):
            failed = ", ".join(name for name, _ in errors)
            raise ConnectionError(
                f"remote camera acquisition failed: {failed}") from errors[0][1]
        return output

    def close(self) -> None:
        return None
