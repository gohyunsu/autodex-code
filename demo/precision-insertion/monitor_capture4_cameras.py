#!/usr/bin/env python3
"""Display cameras from one or two capture PCs in a fault-tolerant live grid."""

from __future__ import annotations

import argparse
import importlib
import logging
import math
import queue
import shlex
import subprocess
import threading
import time

import cv2
import numpy as np

from autodex.perception.snapshot_orchestrator import SnapshotOrchestrator
from calibration.monitor import TkMonitor
from precision_insertion.camera_stream import open_autodex_camera_stream


def _tile(image: np.ndarray, serial: str, width: int, *, stale: bool) -> np.ndarray:
    height = int(round(width * image.shape[0] / image.shape[1]))
    tile = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, serial, (18, 38), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(tile, serial, (18, 38), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 255), 2, cv2.LINE_AA)
    if stale:
        cv2.putText(tile, "STALE", (18, 88), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (0, 0, 255), 3, cv2.LINE_AA)
    return tile


def _missing_tile(serial: str, width: int) -> np.ndarray:
    tile = np.zeros((int(round(width * 0.75)), width, 3), dtype=np.uint8)
    cv2.putText(tile, serial, (18, 38), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(tile, "NO FRAME", (18, 88), cv2.FONT_HERSHEY_SIMPLEX,
                1.1, (0, 0, 255), 3, cv2.LINE_AA)
    return tile


def _grid(images: dict[str, np.ndarray], order: list[str], width: int,
          last_seen: dict[str, float], stale_after_s: float) -> np.ndarray:
    now = time.monotonic()
    tiles = [(_tile(
                  images[serial], serial, width,
                  stale=now - last_seen.get(serial, 0.0) > stale_after_s)
              if serial in images else _missing_tile(serial, width))
             for serial in order]
    tile_height = max(tile.shape[0] for tile in tiles)
    padded = []
    for tile in tiles:
        if tile.shape[0] < tile_height:
            tile = cv2.copyMakeBorder(
                tile, 0, tile_height - tile.shape[0], 0, 0,
                cv2.BORDER_CONSTANT, value=(0, 0, 0))
        padded.append(tile)
    columns = int(math.ceil(math.sqrt(len(padded))))
    rows = int(math.ceil(len(padded) / columns))
    while len(padded) < rows * columns:
        padded.append(np.zeros_like(padded[0]))
    return np.vstack([
        np.hstack(padded[row * columns:(row + 1) * columns])
        for row in range(rows)
    ])


def _stale_serials(order: list[str], last_seen: dict[str, float], *,
                   now: float, started_at: float,
                   stale_after_s: float) -> list[str]:
    """Return stable grid slots that have not advanced recently."""
    return [
        serial for serial in order
        if not serial.startswith("camera ")
        and now - last_seen.get(serial, started_at) >= stale_after_s
    ]


def _probe_camera_serials(*, ssh_host: str, ssh_port: int,
                          state_path: str) -> list[str]:
    """Read serials published by capture4's in-process PySpin watcher."""
    remote_command = f"cat -- {shlex.quote(state_path)}"
    result = subprocess.run(
        ["ssh", "-p", str(ssh_port), "-o", "BatchMode=yes",
         "-o", "ConnectTimeout=3", ssh_host, remote_command],
        check=True, capture_output=True, text=True, timeout=8.0)
    line = result.stdout.strip().splitlines()
    return [] if not line else [
        item.strip() for item in line[-1].split(",") if item.strip()
    ]


def _recover_stream(controller, fps: int, results: queue.SimpleQueue,
                    stale: tuple[str, ...], tracked: tuple[str, ...], probe, *,
                    expected_count: int,
                    allow_partial: bool = False) -> None:
    """Reload after stale devices return or a replacement set is visible."""
    try:
        available = list(dict.fromkeys(probe()))
        missing = sorted(set(stale) - set(available))
        newly_visible = sorted(set(available) - set(tracked))
        # A stale named slot plus a smaller visible set means the physical
        # topology changed (camera removed/replaced): reload that partial set
        # once and turn the vacated slot into a placeholder. When we already
        # have placeholders and no named stale slot, wait until a new device
        # appears instead of repeatedly disrupting the healthy cameras.
        if (not available or
                (not allow_partial and len(available) < expected_count
                 and not stale and not newly_visible)):
            results.put(("waiting", {
                "missing": missing, "available": available,
                "newly_visible": newly_visible}))
            return
        controller.reload_cameras()
        controller.start("stream", syncMode=False, fps=fps)
    except BaseException as exc:
        results.put(("error", exc))
    else:
        results.put(("recovered", available))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-ip", default="147.46.219.136")
    parser.add_argument("--pc", default="capture4")
    parser.add_argument("--extra-pc")
    parser.add_argument("--extra-capture-ip")
    parser.add_argument("--extra-ssh-host")
    parser.add_argument("--extra-remote-camera-state")
    parser.add_argument("--camera-count", type=int, default=4)
    parser.add_argument(
        "--fps", type=int, default=30,
        help="camera acquisition rate (default: 30 FPS)")
    parser.add_argument(
        "--camera-ids",
        help="comma-separated stable grid slots; missing cameras show NO FRAME")
    parser.add_argument("--tile-width", type=int, default=500)
    parser.add_argument("--timeout-s", type=float, default=3.0)
    parser.add_argument(
        "--reconnect-after-s", type=float, default=5.0,
        help="reload/re-arm the capture PC after a slot has been stale this long")
    parser.add_argument(
        "--reconnect-cooldown-s", type=float, default=10.0,
        help="minimum delay between automatic reconnect attempts")
    parser.add_argument("--ssh-host",
                        help="capture PC SSH target (default: capture4@capture-ip)")
    parser.add_argument("--ssh-port", type=int, default=77)
    parser.add_argument(
        "--remote-camera-state",
        default="/tmp/precision_capture4_visible_cameras")
    args = parser.parse_args(argv)
    if (args.camera_count < 1 or args.fps < 1 or args.tile_width < 240
            or args.timeout_s <= 0
            or args.reconnect_after_s <= 0
            or args.reconnect_cooldown_s <= 0 or args.ssh_port <= 0):
        parser.error("camera count, tile width and timeout must be positive")
    requested_ids = ([] if not args.camera_ids else
                     [item.strip() for item in args.camera_ids.split(",")
                      if item.strip()])
    if requested_ids and len(requested_ids) != args.camera_count:
        parser.error("--camera-ids must contain exactly --camera-count IDs")
    if len(set(requested_ids)) != len(requested_ids):
        parser.error("--camera-ids cannot contain duplicates")
    extra_values = (
        args.extra_pc, args.extra_capture_ip, args.extra_ssh_host,
        args.extra_remote_camera_state)
    if any(extra_values) and not all(extra_values):
        parser.error(
            "all --extra-pc/--extra-capture-ip/--extra-ssh-host/"
            "--extra-remote-camera-state values are required together")
    pc_list = [args.pc]
    capture_ips = [args.capture_ip]
    probes = [(args.ssh_host or f"capture4@{args.capture_ip}",
               args.remote_camera_state)]
    if args.extra_pc:
        if (args.extra_pc == args.pc or
                args.extra_capture_ip == args.capture_ip):
            parser.error("extra capture PC and IP must be distinct")
        pc_list.append(args.extra_pc)
        capture_ips.append(args.extra_capture_ip)
        probes.append((args.extra_ssh_host,
                       args.extra_remote_camera_state))

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    monitor = TkMonitor(
        f"{len(pc_list)} capture PC(s), {args.camera_count} cameras | "
        "r: refresh | q: quit")
    monitor.add_button("Refresh cameras (R)", "refresh", key="r")
    snapshots = None
    images: dict[str, np.ndarray] = {}
    last_seen: dict[str, float] = {}
    order = list(requested_ids)
    recovery_thread: threading.Thread | None = None
    recovery_results: queue.SimpleQueue = queue.SimpleQueue()
    last_recovery_started = float("-inf")
    def probe():
        serials = []
        for ssh_host, state_path in probes:
            serials.extend(_probe_camera_serials(
                ssh_host=ssh_host, ssh_port=args.ssh_port,
                state_path=state_path))
        return list(dict.fromkeys(serials))

    try:
        with open_autodex_camera_stream(
                tuple(pc_list), capture_ips=tuple(capture_ips),
                name="capture_multihost_live_monitor", warmup_s=1,
                acquisition_mode="stream", fps=args.fps) as controller:
            stream_started_at = time.monotonic()
            # SnapshotOrchestrator routes its SUB side with capture_ips, but
            # its command sender otherwise consults ParaDex system/current.
            # Keep both paths on the explicitly requested capture PC.
            sender_module = importlib.import_module(
                "paradex.io.capture_pc.command_sender")
            original_get_pc_ip = sender_module.get_pc_ip
            addresses = dict(zip(pc_list, capture_ips))
            sender_module.get_pc_ip = lambda pc: (
                addresses[pc] if pc in addresses else original_get_pc_ip(pc))
            try:
                snapshots = SnapshotOrchestrator(
                    pc_list, capture_ips)
            finally:
                sender_module.get_pc_ip = original_get_pc_ip
            while True:
                payload, timing = snapshots.snap(
                    n_expected=args.camera_count,
                    timeout_s=args.timeout_s, decode=True)
                received = 0
                for serial, row in payload.items():
                    image = row.get("image")
                    if isinstance(image, np.ndarray) and image.size:
                        images[serial] = image
                        last_seen[serial] = time.monotonic()
                        received += 1
                for serial in sorted(images):
                    if serial in order:
                        continue
                    placeholder = next(
                        (index for index, value in enumerate(order)
                         if value.startswith("camera ")), None)
                    if placeholder is not None:
                        order[placeholder] = serial
                    elif len(order) < args.camera_count:
                        order.append(serial)
                while len(order) < args.camera_count:
                    order.append(f"camera {len(order) + 1}")
                if received < args.camera_count:
                    logging.warning(
                        "received %d/%d cameras in %.2f s",
                        received, args.camera_count,
                        timing["dispatch_to_collected_s"])

                now = time.monotonic()
                if recovery_thread is not None and not recovery_thread.is_alive():
                    recovery_thread.join()
                    status, detail = recovery_results.get()
                    if status == "recovered":
                        logging.info("camera stream reload/re-arm completed")
                        refreshed = list(detail[:args.camera_count])
                        while len(refreshed) < args.camera_count:
                            refreshed.append(f"camera {len(refreshed) + 1}")
                        if refreshed != order[:args.camera_count]:
                            logging.info(
                                "camera slots refreshed: %s -> %s",
                                order[:args.camera_count], refreshed)
                        order = refreshed
                        active = set(detail)
                        images = {serial: image for serial, image in images.items()
                                  if serial in active}
                        last_seen = {
                            serial: seen for serial, seen in last_seen.items()
                            if serial in active}
                        stream_started_at = now
                        # Give the restarted stream and snapshot SHM reader a
                        # full cooldown before evaluating stale slots again.
                        last_recovery_started = now
                    elif status == "waiting":
                        logging.info(
                            "waiting for cameras to reappear: %s",
                            detail)
                    else:
                        logging.warning(
                            "camera stream recovery failed: %r", detail)
                    recovery_thread = None

                stale = _stale_serials(
                    order[:args.camera_count], last_seen, now=now,
                    started_at=stream_started_at,
                    stale_after_s=args.reconnect_after_s)
                has_placeholder = any(
                    serial.startswith("camera ")
                    for serial in order[:args.camera_count])
                if ((stale or has_placeholder) and recovery_thread is None and
                        now - last_recovery_started >=
                        args.reconnect_cooldown_s):
                    logging.warning(
                        "stale cameras %s; reloading and re-arming capture PCs",
                        stale)
                    last_recovery_started = now
                    tracked = tuple(
                        serial for serial in order[:args.camera_count]
                        if not serial.startswith("camera "))
                    recovery_thread = threading.Thread(
                        target=_recover_stream,
                        args=(controller, args.fps, recovery_results,
                              tuple(stale), tracked, probe),
                        kwargs={"expected_count": args.camera_count},
                        daemon=True, name="capture4-recovery")
                    recovery_thread.start()
                command = monitor.show(_grid(
                        images, order[:args.camera_count],
                        args.tile_width, last_seen,
                        stale_after_s=max(2.5, args.timeout_s * 2)))
                if command == "quit":
                    break
                if command == "refresh":
                    if recovery_thread is not None:
                        logging.info("camera refresh already in progress")
                    else:
                        tracked = tuple(
                            serial for serial in order[:args.camera_count]
                            if not serial.startswith("camera "))
                        logging.info("manual camera refresh requested: %s", tracked)
                        last_recovery_started = time.monotonic()
                        recovery_thread = threading.Thread(
                            target=_recover_stream,
                            args=(controller, args.fps, recovery_results,
                                  tracked, tracked, probe),
                            kwargs={"expected_count": args.camera_count,
                                    "allow_partial": True},
                            daemon=True, name="capture4-manual-refresh")
                        recovery_thread.start()
            if recovery_thread is not None:
                recovery_thread.join(timeout=45.0)
                if recovery_thread.is_alive():
                    logging.warning("camera recovery still active during monitor shutdown")
    finally:
        if snapshots is not None:
            snapshots.close()
        monitor.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
