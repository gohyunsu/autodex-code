#!/usr/bin/env python3
"""Fast camera-only ChArUco extrinsic capture for one or more capture PCs.

This intentionally avoids importing runtime task, FoundPose, fixture, and NAS
asset validation code.  It writes the same images/markers_2d/overlays layout
consumed by ``solve_zerodex_extrinsic.py``.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib
import json
from pathlib import Path
import secrets
import time
from types import SimpleNamespace

import cv2
import numpy as np

from autodex.perception.snapshot_orchestrator import SnapshotOrchestrator
from calibration.charuco import detect, draw_detection, load_board
from calibration.monitor import (
    append_capture_points,
    load_capture_points,
    preview_grid,
    TkMonitor,
)
from calibration.multihost import parse_capture_endpoint
from precision_insertion.camera_stream import open_autodex_camera_stream


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _next_index(session_dir: Path) -> int:
    indices = [
        int(path.name) for path in session_dir.iterdir()
        if path.is_dir() and path.name.isdigit()
    ]
    return 0 if not indices else max(indices) + 1


def _save_capture(session_dir: Path, index: int, snapshot, detector) -> dict:
    capture_dir = session_dir / f"{index:04d}"
    image_dir = capture_dir / "images"
    marker_dir = capture_dir / "markers_2d"
    overlay_dir = capture_dir / "overlays"
    for path in (image_dir, marker_dir, overlay_dir):
        path.mkdir(parents=True, exist_ok=False)
    views = {}
    for serial, image in sorted(snapshot.images_bgr.items()):
        corners, ids = detect(detector, image)
        cv2.imwrite(str(image_dir / f"{serial}.png"), image)
        cv2.imwrite(
            str(overlay_dir / f"{serial}.png"),
            draw_detection(image, corners, ids),
        )
        np.save(marker_dir / f"{serial}_corner.npy", corners)
        np.save(marker_dir / f"{serial}_id.npy", ids)
        views[serial] = {
            "corner_count": int(len(ids)),
            "corner_ids": ids.tolist(),
            "frame_evidence": snapshot.frame_evidence[serial],
        }
    record = {
        "capture_index": index,
        "request_id": snapshot.request_id,
        "views": views,
    }
    _write_json(capture_dir / "capture.json", record)
    return record


def _snapshot(orchestrator, camera_ids: set[str], timeout_s: float):
    deadline = time.monotonic() + max(timeout_s, 5.0)
    while True:
        request_id = secrets.randbelow(2**31 - 1) + 1
        payload, timing = orchestrator.snap(
            n_expected=len(camera_ids),
            timeout_s=timeout_s,
            request_id=request_id,
            decode=True,
        )
        if set(payload) == camera_ids:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"snapshot returned {sorted(payload)}, expected "
                f"{sorted(camera_ids)} after camera warm-up")
        print(
            "[capture] incomplete warm-up snapshot; retrying: "
            f"{sorted(payload)}", flush=True)
        time.sleep(0.15)
    images = {}
    evidence = {}
    for serial, row in payload.items():
        image = row.get("image")
        if not isinstance(image, np.ndarray) or image.ndim != 3:
            raise RuntimeError(f"camera {serial} returned no decoded image")
        images[serial] = image
        evidence[serial] = {
            "request_id": request_id,
            "frame_id": row.get("frame_id"),
            "transport": "snapshot_daemon_jpeg",
        }
    return SimpleNamespace(
        request_id=request_id,
        images_bgr=images,
        frame_evidence=evidence,
        timing=dict(timing),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="append", required=True,
                        metavar="NAME=IP")
    parser.add_argument("--camera-id", action="append", required=True,
                        metavar="SERIAL")
    parser.add_argument("--board-config", type=Path, required=True)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--preview-tile-width", type=int, default=420)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--timeout-s", type=float, default=3.0)
    args = parser.parse_args(argv)

    endpoints = [parse_capture_endpoint(value) for value in args.capture]
    pc_list = tuple(name for name, _address in endpoints)
    capture_ips = tuple(address for _name, address in endpoints)
    camera_ids = {str(value).strip() for value in args.camera_id}
    if (len(pc_list) != len(set(pc_list)) or
            len(capture_ips) != len(set(capture_ips)) or
            len(camera_ids) != len(args.camera_id) or
            len(camera_ids) < 2 or
            any(not serial.isdigit() for serial in camera_ids) or
            args.preview_tile_width < 240 or args.fps < 1 or
            args.timeout_s <= 0):
        parser.error("capture endpoints, camera IDs, size, FPS and timeout are invalid")

    session_dir = args.session_dir.expanduser().resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    board_info, _, detector = load_board(args.board_config)
    manifest = session_dir / "session.json"
    if not manifest.exists():
        _write_json(manifest, {
            "schema_version": 1,
            "created_at": datetime.now().astimezone().isoformat(),
            "capture_endpoints": dict(endpoints),
            "camera_ids": sorted(camera_ids),
            "board_config": str(args.board_config.expanduser().resolve()),
            "board": board_info,
            "transport": "direct_camera_only",
        })

    history = load_capture_points(session_dir, camera_ids)
    monitor = TkMonitor("Precision insertion extrinsic | c: capture | q: quit")
    monitor.add_button("Capture (C)", "capture", key="c")
    monitor.add_button("Quit (Q)", "quit", key="q")
    orchestrator = None
    try:
        with open_autodex_camera_stream(
                pc_list, capture_ips=capture_ips,
                name="precision_extrinsic_capture_direct",
                warmup_s=0.25, fps=args.fps,
                acquisition_mode="stream"):
            sender_module = importlib.import_module(
                "paradex.io.capture_pc.command_sender")
            original_get_pc_ip = sender_module.get_pc_ip
            addresses = dict(endpoints)
            sender_module.get_pc_ip = lambda pc: (
                addresses[pc] if pc in addresses else original_get_pc_ip(pc))
            try:
                orchestrator = SnapshotOrchestrator(
                    list(pc_list), list(capture_ips))
            finally:
                sender_module.get_pc_ip = original_get_pc_ip

            while True:
                snapshot = _snapshot(orchestrator, camera_ids, args.timeout_s)
                grid, _counts = preview_grid(
                    snapshot, detector,
                    tile_width=args.preview_tile_width,
                    history=history,
                    camera_ids=camera_ids,
                )
                command = monitor.show(grid)
                if command == "quit":
                    break
                if command != "capture":
                    continue
                record = _save_capture(
                    session_dir, _next_index(session_dir), snapshot, detector)
                append_capture_points(
                    history, record["capture_index"], snapshot, detector)
                counts = {
                    serial: row["corner_count"]
                    for serial, row in record["views"].items()
                }
                print(json.dumps({
                    "capture": record["capture_index"],
                    "corners": counts,
                }, sort_keys=True), flush=True)
    finally:
        if orchestrator is not None:
            orchestrator.close()
        monitor.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
