#!/usr/bin/env python3
"""Snapshot daemon — JPEG snapshot of every camera SHM on request.

Runs on each capture PC (capture1-3, 5, 6) alongside init_daemon. On a "snap"
command from the robot PC, reads ONE latest frame per camera from the
shared-memory ring buffer (paradex MultiCameraReader) and PUBs a JPEG of each
to the orchestrator. No undistort, no inference — purely a frame courier.

Used to grab a charuco lift-check image WITHOUT stopping the ongoing video
recording (rcc.start("video", ...) keeps writing the AVI; the daemon and the
video writer share the same SHM ring buffer that camera.py keeps populated
because we run cameras in "full" mode — see paradex camera.py line 224-225).

Channels:
    REQ/REP control:    CommandReceiver  port 6894
    PUB snapshots:      DataPublisher    port 5009  ("snapshot")

Snap payload:
    {"request_id": int, "save_dir": optional NFS path string (capture PC side)
     for the daemon to also dump the JPEG to disk in addition to PUBing}

Per-camera publish item:
    meta = {"req_id", "serial", "fid", "h", "w", "ts"}
    blob = JPEG bytes

Launch via scripts/snapshot_daemons.sh (one process per capture PC, same env
as init_daemon: gotrack_cu128).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paradex.io.camera_system.camera_reader import MultiCameraReader  # noqa: E402
from paradex.io.capture_pc.data_sender import DataPublisher  # noqa: E402
from paradex.io.capture_pc.command_sender import CommandReceiver  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="[snapshot_daemon] %(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_SHM_SUFFIXES = ("_image_a", "_image_b", "_fid_a", "_fid_b", "_flag")


def discover_shared_memory_cameras(root: Path = Path("/dev/shm")) -> list[str]:
    """Return camera IDs that currently expose a complete double buffer."""
    names = []
    suffix = "_image_a"
    for image_a in root.glob(f"*{suffix}"):
        serial = image_a.name[:-len(suffix)]
        required = (
            root / f"{serial}_image_b",
            root / f"{serial}_fid_a",
            root / f"{serial}_fid_b",
            root / f"{serial}_flag",
        )
        if serial and all(path.exists() for path in required):
            names.append(serial)
    return sorted(set(names))


def shared_memory_fingerprint(
        camera_names: list[str], root: Path = Path("/dev/shm")) -> tuple:
    """Identify the concrete SHM objects behind a set of camera names.

    A camera daemon reload unlinks and recreates the same ``<serial>_*`` names.
    Existing ``SharedMemory`` handles still point at the unlinked, frozen
    objects, so comparing names alone cannot detect that a reader must reopen.
    The tmpfs inode/ctime pair changes when each object is recreated.
    """
    rows = []
    for serial in sorted(camera_names):
        objects = []
        for suffix in _SHM_SUFFIXES:
            stat = (root / f"{serial}{suffix}").stat()
            objects.append((suffix, stat.st_dev, stat.st_ino,
                            stat.st_size, stat.st_ctime_ns))
        rows.append((serial, tuple(objects)))
    return tuple(rows)


class SnapshotDaemon:
    def __init__(self, port_snap: int, port_cmd: int, jpeg_quality: int = 90):
        self.port_snap = port_snap
        self.port_cmd = port_cmd
        self.jpeg_quality = int(jpeg_quality)
        self.pub = DataPublisher(port=port_snap, name="snapshot")
        self.reader: Optional[MultiCameraReader] = None
        self._reader_fingerprint: Optional[tuple] = None

        self.snap_event = threading.Event()
        self.exit_event = threading.Event()
        self.cmd_receiver = CommandReceiver(
            event_dict={"snap": self.snap_event, "exit": self.exit_event},
            port=port_cmd,
        )

    def _close_reader(self):
        if self.reader is not None:
            try:
                self.reader.close()
            except Exception as exc:
                logger.warning(f"[reader] close failed: {exc!r}")
        self.reader = None
        self._reader_fingerprint = None

    def _ensure_reader(self) -> bool:
        # ParaDex's configured camera list can temporarily contain a
        # disconnected commissioned camera. Read the buffers that the running
        # camera daemon actually created so healthy cameras stay observable and
        # the caller can render missing slots explicitly.
        active = discover_shared_memory_cameras()
        if not active:
            self._close_reader()
            logger.warning("[reader] no active camera SHM buffers")
            return False
        try:
            fingerprint = shared_memory_fingerprint(active)
        except FileNotFoundError:
            # A daemon reload can race this scan by unlinking between glob and
            # stat. The next snapshot request will retry against its new set.
            self._close_reader()
            logger.info("[reader] camera SHM changed during discovery; retrying")
            return False
        if self.reader is not None and fingerprint == self._reader_fingerprint:
            return True

        self._close_reader()
        self.reader = MultiCameraReader(camera_names=active)
        self._reader_fingerprint = fingerprint
        logger.info(f"[reader] attached SHM for {len(self.reader.camera_names)} "
                    f"cameras: {self.reader.camera_names}")
        return True

    def _do_snap(self):
        info = self.cmd_receiver.event_info.get("snap", {}) or {}
        req_id = int(info.get("request_id", int(time.time() * 1000) & 0x7fffffff))
        save_dir = info.get("save_dir")
        if save_dir:
            save_dir = str(Path(save_dir).expanduser())
            Path(save_dir).mkdir(parents=True, exist_ok=True)

        try:
            ready = self._ensure_reader()
        except Exception as exc:
            logger.error(f"[snap {req_id}] reader attach failed: {exc!r}")
            self.snap_event.clear()
            return
        if not ready or self.reader is None:
            self.snap_event.clear()
            return

        params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        n_published = 0
        # Wait independently so one disconnected camera cannot delay healthy
        # views. Publish each result as soon as its camera advances; a timed-out
        # camera simply contributes no item to this request.
        with ThreadPoolExecutor(
                max_workers=max(1, len(self.reader.readers)),
                thread_name_prefix="snapshot-camera") as pool:
            pending = {
                pool.submit(reader.wait_for_new_frame, timeout=2.0): name
                for name, reader in zip(
                    self.reader.camera_names, self.reader.readers)
            }
            frames = ((pending[future], future.result())
                      for future in as_completed(pending))
            for s, (img, fid) in frames:
                if img is None or fid is None:
                    logger.warning(
                        f"[snap {req_id}] {s}: no new frame within 2.0s")
                    continue
                try:
                    ok, buf = cv2.imencode(".jpg", img, params)
                    if not ok:
                        continue
                    blob = buf.tobytes()
                    meta = [{
                        "req_id": int(req_id), "serial": s, "fid": int(fid),
                        "h": int(img.shape[0]), "w": int(img.shape[1]),
                        "ts": time.time(),
                    }]
                    self.pub.send_data(meta, [blob])
                    n_published += 1
                    if save_dir:
                        out_path = Path(save_dir) / f"{s}.jpg"
                        threading.Thread(
                            target=lambda p=out_path, b=blob:
                                p.write_bytes(b),
                            daemon=True,
                        ).start()
                except Exception as exc:
                    logger.warning(f"[snap {req_id}] {s}: {exc!r}")
        logger.info(f"[snap {req_id}] published {n_published}/{len(self.reader.camera_names)}")
        self.snap_event.clear()

    def loop(self):
        logger.info(f"[daemon] cmd port {self.port_cmd}, snap port {self.port_snap}")
        while not self.exit_event.is_set():
            if self.snap_event.is_set():
                try:
                    self._do_snap()
                except Exception as exc:
                    logger.exception(f"[snap] failed: {exc}")
                    self.snap_event.clear()
                continue
            time.sleep(0.01)
        logger.info("[daemon] exit")

    def close(self):
        self.exit_event.set()
        try:
            self.pub.close()
        except Exception:
            pass
        self._close_reader()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port-snap", type=int, default=5009)
    parser.add_argument("--port-cmd", type=int, default=6894)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    args = parser.parse_args()
    d = SnapshotDaemon(args.port_snap, args.port_cmd, args.jpeg_quality)
    try:
        d.loop()
    except KeyboardInterrupt:
        pass
    finally:
        d.close()


if __name__ == "__main__":
    main()
