#!/usr/bin/env python3
"""Render a focused, synchronized explanation of one correction sequence.

The renderer is deliberately read-only.  It aligns the natural-speed 2x2
capture recording with MV-GoTrack poses, measured FR3 controller state, and
the saved XY/axis correction reports.  Each camera is digitally cropped around
the key/socket workspace; no source pixels are synthesized.
"""

from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import cv2
import numpy as np
from yourdfpy import URDF

import render_live_episode_diagnostics as live


CROP_WIDTH = 640
CROP_HEIGHT = 360
PANEL_WIDTH = 960
PANEL_HEIGHT = 540


def tracker_time_by_seq(rows: list[dict], seq: int) -> float:
    for row in rows:
        if int(row.get("seq", -1)) == int(seq):
            return float(row["received_unix_ns"]) * 1e-9
    raise KeyError(f"tracker sequence {seq} is absent from the pose stream")


def key_tip_and_axis(T_world_key: np.ndarray, T_world_socket: np.ndarray):
    T_socket_key = np.linalg.inv(T_world_socket) @ T_world_key
    ends = live.transform(T_socket_key, np.array([[0., 0., 0.],
                                                  [0., 0., .08]]))
    tip_i = int(np.argmin(ends[:, 2]))
    tip_socket = ends[tip_i]
    other_socket = ends[1 - tip_i]
    axis_socket = other_socket - tip_socket
    axis_socket /= np.linalg.norm(axis_socket)
    tilt_deg = float(np.degrees(np.arccos(np.clip(axis_socket[2], -1., 1.))))
    tip_world = live.transform(T_world_socket, tip_socket[None])[0]
    other_world = live.transform(T_world_socket, other_socket[None])[0]
    target_socket = tip_socket.copy()
    target_socket[:2] = 0.
    target_world = live.transform(T_world_socket, target_socket[None])[0]
    target_axis_world = live.transform(
        T_world_socket,
        np.vstack([target_socket, target_socket + np.array([0., 0., .06])]))
    return (tip_socket, tip_world, other_world, target_world,
            target_axis_world, tilt_deg)


def local_panel_uv(points_world: np.ndarray, camera: str, calibration: dict):
    uv = live.project(points_world, camera, calibration)
    uv *= live.PANEL_SCALE
    uv[:, 0] += live.PANEL_X_PAD
    return uv


def focused_uv(points_world: np.ndarray, camera: str, panel: int,
               calibration: dict, crops: dict[str, tuple[int, int]]):
    uv = local_panel_uv(points_world, camera, calibration)
    crop_x, crop_y = crops[camera]
    uv[:, 0] = (uv[:, 0] - crop_x) * PANEL_WIDTH / CROP_WIDTH
    uv[:, 1] = (uv[:, 1] - crop_y) * PANEL_HEIGHT / CROP_HEIGHT
    x0, y0 = live.PANEL_ORIGINS[panel]
    uv[:, 0] += x0
    uv[:, 1] += y0
    return uv


def compute_crops(calibration: dict, T_world_socket: np.ndarray,
                  tracker_rows: list[tuple[float, dict]], start: float,
                  end: float):
    socket_points = live.transform(
        T_world_socket,
        np.array([[0., 0., .055], [.06, 0., .005], [-.06, 0., .005],
                  [0., .06, .005], [0., -.06, .005]]))
    active = [np.asarray(row[1]["T"], float) for row in tracker_rows
              if start <= row[0] <= end]
    crops = {}
    for camera in live.CAMERAS:
        samples = [local_panel_uv(socket_points, camera, calibration)]
        for T in active[::max(1, len(active) // 24)]:
            key = live.transform(T, np.array([[0., 0., 0.],
                                              [0., 0., .08]]))
            samples.append(local_panel_uv(key, camera, calibration))
        values = np.vstack(samples)
        center = np.nanmedian(values, axis=0)
        crop_x = int(np.clip(round(center[0] - CROP_WIDTH / 2),
                             0, PANEL_WIDTH - CROP_WIDTH))
        crop_y = int(np.clip(round(center[1] - CROP_HEIGHT / 2),
                             0, PANEL_HEIGHT - CROP_HEIGHT))
        crops[camera] = (crop_x, crop_y)
    return crops


def crop_frame(frame: np.ndarray, crops: dict[str, tuple[int, int]]):
    output = np.zeros_like(frame)
    for panel, camera in enumerate(live.CAMERAS):
        x0, y0 = live.PANEL_ORIGINS[panel]
        crop_x, crop_y = crops[camera]
        source = frame[y0 + crop_y:y0 + crop_y + CROP_HEIGHT,
                       x0 + crop_x:x0 + crop_x + CROP_WIDTH]
        output[y0:y0 + PANEL_HEIGHT, x0:x0 + PANEL_WIDTH] = cv2.resize(
            source, (PANEL_WIDTH, PANEL_HEIGHT), interpolation=cv2.INTER_CUBIC)
    return output


def draw_socket(frame, camera, panel, T_world_socket, calibration, crops):
    outer0, outer1 = live.cylinder(.025, .005, .055)
    bore0, bore1 = live.cylinder(.020, .005, .055)
    flange0, _ = live.cylinder(.060, .005, .005)
    for circle, color, width in ((outer1, (255, 0, 255), 3),
                                 (bore1, (255, 0, 255), 4),
                                 (flange0, (180, 30, 180), 2)):
        live.line(frame, focused_uv(live.transform(T_world_socket, circle),
                                    camera, panel, calibration, crops),
                  color, width, True)
    axis = live.transform(T_world_socket,
                          np.array([[0., 0., .005], [0., 0., .135]]))
    uv = focused_uv(axis, camera, panel, calibration, crops)
    live.line(frame, uv, (40, 230, 80), 4)
    live.point(frame, uv[0], (40, 230, 80), 7)


def draw_key_and_residual(frame, camera, panel, T_world_key,
                          T_world_socket, calibration, crops):
    c0, c1 = live.cylinder(.015, 0., .08)
    for circle in (c0, c1):
        live.line(frame, focused_uv(live.transform(T_world_key, circle),
                                    camera, panel, calibration, crops),
                  (255, 255, 0), 3, True)
    for i in (0, 10, 20, 30):
        edge = live.transform(T_world_key, np.vstack([c0[i], c1[i]]))
        live.line(frame, focused_uv(edge, camera, panel, calibration, crops),
                  (255, 255, 0), 2)
    (tip_socket, tip_world, other_world, target_world,
     target_axis_world, tilt_deg) = key_tip_and_axis(
         T_world_key, T_world_socket)
    current_axis_uv = focused_uv(np.vstack([tip_world, other_world]), camera,
                                 panel, calibration, crops)
    target_axis_uv = focused_uv(target_axis_world, camera, panel,
                                calibration, crops)
    live.line(frame, current_axis_uv, (0, 255, 255), 4)
    live.line(frame, target_axis_uv, (40, 230, 80), 4)
    tip_uv = focused_uv(tip_world[None], camera, panel,
                        calibration, crops)[0]
    target_uv = focused_uv(target_world[None], camera, panel,
                           calibration, crops)[0]
    live.point(frame, tip_uv, (0, 255, 255), 8)
    live.point(frame, target_uv, (40, 230, 80), 10, 3)
    if np.linalg.norm(target_uv - tip_uv) > 2.:
        cv2.arrowedLine(frame, tuple(np.rint(tip_uv).astype(int)),
                        tuple(np.rint(target_uv).astype(int)), (30, 30, 255),
                        4, cv2.LINE_AA, tipLength=.22)
    return tip_socket, tilt_deg


def draw_gripper(frame, camera, panel, meshes_world, calibration, crops):
    """Project the complete Robotiq visual meshes as image-space borders."""
    for vertices in meshes_world:
        uv = focused_uv(vertices, camera, panel, calibration, crops)
        if len(uv) < 3 or not np.isfinite(uv).all():
            continue
        hull = cv2.convexHull(np.rint(uv).astype(np.int32))
        cv2.polylines(frame, [hull], True, (0, 165, 255), 3, cv2.LINE_AA)


def put(frame, text, xy, scale=.60, color=(255, 255, 255), width=2):
    cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                width, cv2.LINE_AA)


def draw_xy_inset(frame: np.ndarray, current_tip: np.ndarray | None,
                  history: list[np.ndarray], saved_tips: list[np.ndarray]):
    """Draw a metric top-down socket-frame view without altering geometry."""
    left, top, right, bottom = 1580, 850, 1904, 1000
    overlay = frame.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), (7, 11, 16), -1)
    cv2.addWeighted(overlay, .84, frame, .16, 0., frame)
    center = np.array([1748., 931.])
    radius = 59
    scale = radius / .010  # the ring is exactly +/-10 mm
    cv2.circle(frame, tuple(center.astype(int)), radius, (90, 100, 110), 1,
               cv2.LINE_AA)
    cv2.line(frame, (int(center[0] - radius), int(center[1])),
             (int(center[0] + radius), int(center[1])), (65, 75, 85), 1,
             cv2.LINE_AA)
    cv2.line(frame, (int(center[0]), int(center[1] - radius)),
             (int(center[0]), int(center[1] + radius)), (65, 75, 85), 1,
             cv2.LINE_AA)

    def uv(tip):
        return np.array([center[0] + scale * tip[0],
                         center[1] - scale * tip[1]])

    if len(history) > 1:
        trail = np.asarray([uv(tip) for tip in history], float)
        live.line(frame, trail, (255, 190, 60), 2)
    for i, tip in enumerate(saved_tips, start=1):
        value = uv(tip)
        live.point(frame, value, (235, 235, 235), 5, 2)
        put(frame, str(i), tuple(np.rint(value + np.array([7., -6.])).astype(int)),
            .35, (235, 235, 235), 1)
    live.point(frame, center, (40, 230, 80), 8, 2)
    if current_tip is not None:
        current = uv(current_tip)
        live.point(frame, current, (0, 255, 255), 7)
        cv2.arrowedLine(frame, tuple(np.rint(current).astype(int)),
                        tuple(center.astype(int)), (30, 30, 255), 3,
                        cv2.LINE_AA, tipLength=.22)
    put(frame, "SOCKET XY  (+/-10 mm)", (left + 12, top + 23), .43,
        (225, 230, 235), 1)
    put(frame, "target", (1815, 937), .38, (80, 240, 110), 1)


def draw_xy_panel(frame: np.ndarray, panel: int,
                  current_tip: np.ndarray | None,
                  history: list[np.ndarray], saved_tips: list[np.ndarray]):
    """Fill one camera panel with a text-free socket-frame XY view."""
    x0, y0 = live.PANEL_ORIGINS[panel]
    x1, y1 = x0 + PANEL_WIDTH, y0 + PANEL_HEIGHT
    frame[y0:y1, x0:x1] = (7, 11, 16)
    center = np.array([x0 + PANEL_WIDTH / 2., y0 + PANEL_HEIGHT / 2.])
    radius = 205
    scale = radius / .010
    for fraction in (.5, 1.):
        cv2.circle(frame, tuple(np.rint(center).astype(int)),
                   int(round(radius * fraction)), (75, 85, 95), 2,
                   cv2.LINE_AA)
    cv2.line(frame, (int(center[0] - radius - 40), int(center[1])),
             (int(center[0] + radius + 40), int(center[1])),
             (55, 70, 85), 2, cv2.LINE_AA)
    cv2.line(frame, (int(center[0]), int(center[1] - radius - 40)),
             (int(center[0]), int(center[1] + radius + 40)),
             (55, 70, 85), 2, cv2.LINE_AA)

    def uv(tip):
        return np.array([center[0] + scale * tip[0],
                         center[1] - scale * tip[1]])

    if len(history) > 1:
        trail = np.asarray([uv(tip) for tip in history], float)
        live.line(frame, trail, (255, 190, 60), 5)
    for tip in saved_tips:
        live.point(frame, uv(tip), (235, 235, 235), 9, 3)
    live.point(frame, center, (40, 230, 80), 14, 3)
    if current_tip is not None:
        current = uv(current_tip)
        live.point(frame, current, (0, 255, 255), 12, 3)
        cv2.arrowedLine(frame, tuple(np.rint(current).astype(int)),
                        tuple(np.rint(center).astype(int)), (30, 30, 255),
                        6, cv2.LINE_AA, tipLength=.18)


def correction_kind(report: dict) -> str:
    """Classify a saved shift from its command, not its directory name."""
    tilt = np.asarray(report.get("tilt_rotvec_socket_rad", [0., 0., 0.]),
                      dtype=float)
    backend = str(report.get("planning_backend", ""))
    return "axis" if np.linalg.norm(tilt) > 1e-10 or "axis" in backend else "xy"


def load_shift_reports(attempt_root: Path) -> list[dict]:
    """Load the executed correction sequence in timestamp order.

    Older recordings named XY first and axis second.  The current controller
    may align the axis first and execute more than one XY correction, so the
    renderer must follow saved execution timestamps rather than fixed folder
    names.
    """
    reports = []
    for path in (attempt_root / "same_trial_xy/shifts").glob("*/report.json"):
        report = live.read_json(path)
        report["_path"] = str(path)
        report["_kind"] = correction_kind(report)
        reports.append(report)
    reports.sort(key=lambda row: float(row["started_at_s"]))
    if not reports:
        raise ValueError("focused correction render needs an executed shift")
    return reports


def stage_at(t: float, reports: list[dict]) -> tuple[int, str, dict]:
    """Return the actual correction stage and the command relevant to it."""
    first = reports[0]
    if t < float(first["started_at_s"]):
        return 0, "1  MEASURE KEY TIP AND AXIS", first
    for index, report in enumerate(reports):
        start = float(report["started_at_s"])
        end = float(report["completed_at_s"])
        if start <= t <= end:
            action = ("ALIGN KEY AXIS" if report["_kind"] == "axis"
                      else "APPLY XY CORRECTION")
            return 2 * index + 1, f"{2 * index + 2}  {action}", report
        if index + 1 < len(reports) and t < float(
                reports[index + 1]["started_at_s"]):
            return 2 * index + 2, f"{2 * index + 3}  RE-OBSERVE", report
    return 2 * len(reports), f"{2 * len(reports) + 1}  VERIFY CORRECTION", reports[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--attempt-root", type=Path, required=True)
    parser.add_argument("--frame-index-root", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path)
    parser.add_argument(
        "--show-gripper", action="store_true",
        help="project Robotiq visual meshes; disabled by default for fast rendering")
    parser.add_argument(
        "--speedup", type=int, default=2,
        help=("render every Nth source frame while retaining the source FPS "
              "(default: 2 for a 2x focused-analysis clip)"))
    parser.add_argument("--lead-s", type=float, default=1.2)
    parser.add_argument("--tail-s", type=float, default=1.5)
    parser.add_argument(
        "--minimal", action="store_true",
        help="omit explanatory text and retain only geometric overlays")
    parser.add_argument(
        "--xy-panel-camera", choices=live.CAMERAS,
        help=("replace this camera panel with an enlarged, text-free "
              "socket-frame XY correction view"))
    args = parser.parse_args()
    if args.speedup < 1:
        parser.error("--speedup must be at least 1")

    calibration = live.read_json(args.run_root / "frozen_session_calibration.json")
    T_world_robot = np.asarray(calibration["c2r"], float)
    T_world_socket = T_world_robot @ np.asarray(
        calibration["socket_pose_robot"], float)
    tracker = [row for row in live.read_jsonl(
        args.run_root / "mvgotrack/mvgotrack_pose_stream.jsonl")
        if row.get("valid") and row.get("status") == "ok"]
    tracker_rows = sorted((float(row["received_unix_ns"]) * 1e-9, row)
                          for row in tracker)
    tracker_times = [row[0] for row in tracker_rows]
    observation_paths = sorted((args.attempt_root /
        "same_trial_xy/observations").glob("*.json"))
    if not observation_paths:
        raise ValueError("focused correction render needs at least one observation")
    observations = [live.read_json(path) for path in observation_paths]
    observation_times = [tracker_time_by_seq(
        tracker, obs["alignment"]["tracker_pose"]["seq"])
        for obs in observations]
    clip_start = observation_times[0] - args.lead_s
    clip_end = observation_times[-1] + args.tail_s

    shift_reports = load_shift_reports(args.attempt_root)
    initial_T = np.asarray(observations[0]["alignment"]["tracker_pose"]["T"],
                           float)
    final_T = np.asarray(observations[-1]["alignment"]["tracker_pose"]["T"],
                         float)
    initial_tip, initial_tilt, _ = live.key_metrics(initial_T, T_world_socket)
    final_tip, final_tilt, _ = live.key_metrics(final_T, T_world_socket)
    initial_r = 1000. * float(np.linalg.norm(initial_tip[:2]))
    final_r = 1000. * float(np.linalg.norm(final_tip[:2]))
    saved_tips = [live.key_metrics(
        np.asarray(obs["alignment"]["tracker_pose"]["T"], float),
        T_world_socket)[0] for obs in observations]

    indices = {camera: live.read_jsonl(live.frame_index_path(
        args.frame_index_root, camera))
        for camera in live.CAMERAS}
    episode_stage_starts = live.pipeline_stage_starts(args.attempt_root)
    episode_start_s = next(
        value for value in episode_stage_starts if value is not None)
    episode_end_s = float(np.median([
        float(indices[camera][-1]["read_unix_ns"]) * 1e-9
        for camera in live.CAMERAS]))
    episode_stage_durations = live.pipeline_stage_durations(
        args.attempt_root, episode_end_s)
    robot_rows = live.load_robot_samples(args.run_root)
    robot_times = [row[0] for row in robot_rows]
    crops = compute_crops(calibration, T_world_socket, tracker_rows,
                          clip_start, clip_end)

    robot = None
    gripper_hulls = {}
    if args.show_gripper:
        if args.robot_urdf is None:
            parser.error("--show-gripper requires --robot-urdf")
        robot = URDF.load(str(args.robot_urdf), build_scene_graph=True,
                          load_meshes=True)
        gripper_hulls = live.gripper_mesh_local_hulls(robot)
    cap = cv2.VideoCapture(str(args.input))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    source_frame_i = 0
    written = 0
    tip_history = []
    while True:
        ok, source = cap.read()
        if not ok:
            break
        frame_times = []
        selected_frame_i = source_frame_i
        source_frame_i += 1
        if selected_frame_i % args.speedup:
            continue
        for camera in live.CAMERAS:
            rows = indices[camera]
            j = min(selected_frame_i, len(rows) - 1)
            frame_times.append(float(rows[j]["read_unix_ns"]) * 1e-9)
        t = float(np.median(frame_times))
        if t < clip_start:
            continue
        if t > clip_end:
            break
        frame = crop_frame(source, crops)
        tracked = live.nearest(tracker_rows, tracker_times, t, max_gap=.5)
        state = live.nearest(robot_rows, robot_times, t, max_gap=10.)
        T_key = None if tracked is None else np.asarray(tracked["T"], float)
        gripper = None
        force = np.nan
        state_source = "unavailable"
        if state is not None:
            force = state["force"]
            state_source = state["source"]
            if robot is not None:
                gripper = live.gripper_meshes_world(
                    robot, state["q"], T_world_robot, gripper_hulls)

        metrics = None
        for panel, camera in enumerate(live.CAMERAS):
            if camera == args.xy_panel_camera:
                continue
            draw_socket(frame, camera, panel, T_world_socket,
                        calibration, crops)
            if T_key is not None:
                metrics = draw_key_and_residual(
                    frame, camera, panel, T_key, T_world_socket,
                    calibration, crops)
            if gripper is not None:
                draw_gripper(frame, camera, panel, gripper,
                             calibration, crops)
            if not args.minimal:
                x0, y0 = live.PANEL_ORIGINS[panel]
                put(frame, camera, (x0 + 18, y0 + 36), .55,
                    (235, 240, 245), 2)

        if T_key is not None:
            key_geometry = key_tip_and_axis(T_key, T_world_socket)
            metrics = key_geometry[0], key_geometry[-1]

        if metrics is None:
            current_tip = None
        else:
            current_tip = metrics[0]
            tip_history.append(current_tip.copy())
        if args.xy_panel_camera is not None:
            draw_xy_panel(frame, live.CAMERAS.index(args.xy_panel_camera),
                          current_tip, tip_history, saved_tips)

        if args.minimal:
            writer.write(frame)
            written += 1
            continue

        live.translucent_bar(frame, 0, 72, .78)
        live.translucent_bar(frame, height - 226, height, .82)
        stage_index, stage, active_report = stage_at(t, shift_reports)
        put(frame, stage, (24, 47), .88, (255, 255, 255), 2)
        put(frame, "key", (585, 43), .48, (255, 255, 0), 2)
        put(frame, "socket", (655, 43), .48, (255, 0, 255), 2)
        put(frame, "target/axis", (760, 43), .48, (40, 230, 80), 2)
        if args.show_gripper:
            put(frame, "Robotiq mesh FK", (910, 43), .48, (0, 165, 255), 2)
        put(frame, "residual", (1055, 43), .48, (30, 30, 255), 2)
        put(frame, f"{args.speedup}x  |  correction t = {t-clip_start:04.1f} s",
            (1450, 45), .55, (210, 220, 230), 2)

        if metrics is None:
            residual_text = "tracked key pose unavailable"
            current_tip = None
        else:
            tip_socket, tilt = metrics
            current_tip = tip_socket
            residual_text = (
                f"LIVE RESIDUAL  dX {1000*tip_socket[0]:+.2f} mm  |  "
                f"dY {1000*tip_socket[1]:+.2f} mm  |  "
                f"rho {1000*np.linalg.norm(tip_socket[:2]):.2f} mm  |  "
                f"tilt {tilt:.2f} deg")
        put(frame, residual_text, (24, height - 190), .68,
            (255, 255, 255), 2)
        score = "unavailable" if tracked is None else f"{float(tracked['score']):.3f}"
        force_text = "unavailable" if not np.isfinite(force) else f"{force:.1f} N"
        state_label = (f"Robotiq FK {state_source}" if args.show_gripper else
                       f"FR3 state {state_source}")
        put(frame, f"MV-GoTrack {score}  |  {state_label}  |  FR3 |F| {force_text}",
            (24, height - 156), .55, (215, 225, 235), 2)

        if active_report["_kind"] == "xy":
            cmd = 1000. * np.asarray(
                active_report["increment_socket_m"], float)
            measured = 1000. * np.asarray(
                active_report["measured_increment_socket_m"], float)
            detail = (f"XY command ({cmd[0]:+.2f}, {cmd[1]:+.2f}) mm  ->  "
                      f"measured FK ({measured[0]:+.2f}, {measured[1]:+.2f}) mm")
        else:
            cmd = np.degrees(np.asarray(
                active_report["tilt_rotvec_socket_rad"][:2], float))
            measured = np.degrees(np.asarray(
                active_report["measured_rotvec_socket_rad"][:2], float))
            detail = (f"axis command ({cmd[0]:+.2f}, {cmd[1]:+.2f}) deg  ->  "
                      f"measured FK ({measured[0]:+.2f}, {measured[1]:+.2f}) deg")
        put(frame, detail, (24, height - 122), .56, (80, 220, 255), 2)
        put(frame, (f"SAVED OBS 1  rho {initial_r:.2f} mm / tilt {initial_tilt:.2f} deg"
                    f"    ->    OBS {len(observations)}  rho {final_r:.2f} mm / tilt {final_tilt:.2f} deg"),
            (24, height - 88), .55, (120, 255, 160), 2)
        draw_xy_inset(frame, current_tip, tip_history, saved_tips)

        live.draw_pipeline_stage_bar(
            frame, live.pipeline_stage_index(t, args.attempt_root),
            height - 52, height, durations_s=episode_stage_durations,
            progress=((t - episode_start_s) /
                      max(episode_end_s - episode_start_s, 1e-9)))
        writer.write(frame)
        written += 1

    cap.release()
    writer.release()
    print(json.dumps({"output": str(args.output), "frames": written,
                      "fps": fps, "duration_s": written / fps,
                      "source_frames_read": source_frame_i,
                      "speedup": args.speedup,
                      "clip_start_unix_s": clip_start,
                      "clip_end_unix_s": clip_end,
                      "crops": crops}, indent=2))


if __name__ == "__main__":
    main()
