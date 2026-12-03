#!/usr/bin/env python3
"""Capture project-owned four-view ChArUco extrinsic observations.

The shared ParaDex ``system/current`` and calibration directories are read by
neither this tool nor its board detector. Camera transport uses the already
namespaced precision-insertion capture4 services.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from uuid import uuid4

import cv2
import numpy as np

from calibration.charuco import detect, draw_detection, load_board
from calibration.monitor import (
    append_capture_points,
    load_capture_points,
    preview_grid,
    TkMonitor,
)
from calibration.multihost import (
    add_multihost_arguments,
    extend_launch_from_args,
    parse_capture_endpoint,
)
from precision_insertion.camera_stream import open_autodex_camera_stream
from precision_insertion.config import select_mode
from precision_insertion.live_capture import (
    collect_board_snapshot, IncompleteBoardSnapshotError,
)
from precision_insertion.perception_evidence import SocketViewLimits
from precision_insertion.session_launch import (
    SessionLaunch,
    load_session_launch,
    open_session_cameras,
)


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _next_index(session_dir: Path) -> int:
    indices = [int(path.name) for path in session_dir.iterdir()
               if path.is_dir() and path.name.isdigit()]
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
        cv2.imwrite(str(overlay_dir / f"{serial}.png"),
                    draw_detection(image, corners, ids))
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


def _direct_calibration_launch(args, evidence_dir: Path) -> SessionLaunch:
    """Build a camera-only launch without reading runtime/NAS task assets.

    Extrinsic capture needs only the commissioned camera transport and bounded
    request timestamps.  Keeping this mode explicit prevents a temporarily
    unavailable NAS from blocking calibration while preserving the exact same
    snapshot, frame-evidence, ChArUco detection, and on-disk capture format.
    """
    endpoints = [parse_capture_endpoint(value) for value in args.direct_capture]
    camera_ids = [str(value).strip() for value in args.direct_camera_id]
    names = [name for name, _address in endpoints]
    addresses = [address for _name, address in endpoints]
    if (not endpoints or len(camera_ids) < 2 or
            len(set(names)) != len(names) or
            len(set(addresses)) != len(addresses) or
            len(set(camera_ids)) != len(camera_ids) or
            any(not serial.isdigit() for serial in camera_ids)):
        raise ValueError(
            "direct calibration needs unique capture endpoints and at least "
            "two unique numeric camera IDs")
    limits = SocketViewLimits(
        minimum_mask_pixels=1,
        minimum_foundpose_quality=1.0,
        minimum_foundpose_inliers=1,
        minimum_border_clearance_px=0,
        maximum_capture_skew_s=10.0,
        minimum_accepted_views=2,
    )
    return SessionLaunch(
        mode=select_mode("cylinder", 5),
        shared_root=evidence_dir.parent,
        capture_root=evidence_dir.parent,
        evidence_dir=evidence_dir,
        pc_list=tuple(names),
        capture_ips=tuple(addresses),
        camera_ids=set(camera_ids),
        intrinsics_full={},
        extrinsics_full={},
        image_hw=(1536, 2048),
        c2r=np.eye(4, dtype=float),
        base_scene={},
        camera_times={},
        view_limits=limits,
        socket_prompt="calibration only",
        socket_capture_count=1,
        board_timeout_s=10.0,
        socket_timeout_s=10.0,
        image_write_timeout_s=10.0,
        max_socket_translation_mm=1.0,
        max_socket_angle_deg=1.0,
        minimum_socket_refined_iou=0.0,
        socket_perception_mode="board_constrained_body",
        board_id=None,
        minimum_board_corners=None,
        board_capture_phase=None,
        board_fit_camera_ids=tuple(camera_ids),
        camera_time_mode="bounded_request_interval",
        camera_acquisition_mode="stream",
        init_frame_transport="inline_png",
        execution_scope="live",
        fixture_contract_validated=False,
        scene_mode="board_free",
        table_surface_z_m=0.0,
        upright_cylinder_only=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-config", type=Path)
    parser.add_argument("--board-config", type=Path, required=True)
    parser.add_argument("--session-dir", type=Path, required=True)
    parser.add_argument("--once", action="store_true",
                        help="capture one observation without an interactive loop")
    parser.add_argument("--monitor", action="store_true",
                        help="show a refreshing 4-view overlay; c saves and q exits")
    parser.add_argument("--preview-tile-width", type=int, default=640,
                        help="display width per camera; source images stay full resolution")
    add_multihost_arguments(parser)
    parser.add_argument(
        "--direct-capture", action="append", default=[], metavar="NAME=IP",
        help="camera-only endpoint; bypasses runtime/NAS task-asset preflight")
    parser.add_argument(
        "--direct-camera-id", action="append", default=[], metavar="SERIAL",
        help="camera serial used with --direct-capture")
    args = parser.parse_args(argv)
    if args.once and args.monitor:
        parser.error("--once and --monitor are mutually exclusive")
    if args.preview_tile_width < 240:
        parser.error("--preview-tile-width must be at least 240 pixels")
    direct = bool(args.direct_capture or args.direct_camera_id)
    if direct and (not args.direct_capture or not args.direct_camera_id):
        parser.error("--direct-capture and --direct-camera-id are both required")
    if direct and (args.launch_config is not None or
                   args.extra_capture or args.extra_camera_id):
        parser.error("direct mode cannot be combined with launch/extra capture options")
    if not direct and args.launch_config is None:
        parser.error("--launch-config is required unless direct mode is used")
    session_dir = args.session_dir.expanduser().resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    board_info, _, detector = load_board(args.board_config)
    manifest = session_dir / "session.json"
    if not manifest.exists():
        _write_json(manifest, {
            "schema_version": 1,
            "created_at": datetime.now().astimezone().isoformat(),
            "launch_config": (None if args.launch_config is None else
                              str(args.launch_config.expanduser().resolve())),
            "direct_capture": args.direct_capture,
            "direct_camera_ids": args.direct_camera_id,
            "board_config": str(args.board_config.expanduser().resolve()),
            "board": board_info,
        })
    # SessionLaunch requires a path that has not already been used as runtime
    # evidence. This token is connection metadata only and is never created.
    evidence_token = session_dir / ("_connection_" + uuid4().hex)
    if direct:
        launch = _direct_calibration_launch(args, evidence_token)
    else:
        launch = load_session_launch(
            args.launch_config, evidence_dir_override=evidence_token)
        launch = extend_launch_from_args(launch, args)
    history = load_capture_points(session_dir, launch.camera_ids)
    monitor = (TkMonitor(
        "Precision insertion extrinsic | c: capture | q: quit")
        if args.monitor else None)
    if monitor is not None:
        monitor.add_button("Capture (C)", "capture", key="c")
        monitor.add_button("Quit (Q)", "quit", key="q")
    with open_autodex_camera_stream(
            launch.pc_list, capture_ips=launch.capture_ips,
            name="precision_extrinsic_capture", warmup_s=1,
            acquisition_mode=launch.camera_acquisition_mode):
        with open_session_cameras(launch) as cameras:
            while True:
                if not args.once and not args.monitor:
                    answer = input(
                        "Move the board to a new shared view, then press Enter "
                        "to capture (q to finish): ").strip().lower()
                    if answer == "q":
                        break
                try:
                    snapshot = collect_board_snapshot(
                        snapshot_orchestrator=cameras.snapshot_orchestrator,
                        calibrated_camera_ids=launch.camera_ids,
                        acquisition_metadata_for_request=(
                            cameras.acquisition_metadata_for_request),
                        timeout_s=launch.board_timeout_s)
                except IncompleteBoardSnapshotError as error:
                    # A remote camera can briefly disappear while RCC clears
                    # and re-registers an orphaned daemon. Interactive preview
                    # must wait for the next complete request, but headless
                    # one-shot capture remains fail-closed.
                    if not args.monitor:
                        raise
                    print(
                        f"[extrinsic] incomplete preview; retrying: {error}",
                        file=sys.stderr, flush=True)
                    continue
                if args.monitor:
                    grid, _counts = preview_grid(
                        snapshot, detector,
                        tile_width=args.preview_tile_width,
                        history=history, camera_ids=launch.camera_ids)
                    command = monitor.show(grid)
                    if command == "quit":
                        break
                    if command != "capture":
                        continue
                record = _save_capture(
                    session_dir, _next_index(session_dir), snapshot, detector)
                append_capture_points(
                    history, record["capture_index"], snapshot, detector)
                counts = {serial: row["corner_count"]
                          for serial, row in record["views"].items()}
                print(json.dumps({"capture": record["capture_index"],
                                  "corners": counts}, sort_keys=True))
                if args.once:
                    break
    if monitor is not None:
        monitor.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
