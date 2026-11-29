#!/usr/bin/env python3
"""Render synchronized robot, tracker, socket, force and phase diagnostics.

The input is the natural-speed 2x2 capture4 recording.  Camera frame indices
provide its wall-clock time; MV-GoTrack and FR3 controller records are then
joined on that clock.  The renderer is read-only and never opens a camera or
robot connection.
"""

from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import cv2
import numpy as np
from yourdfpy import URDF


CAMERAS = ("26053248", "25322639", "25305462", "25322642")
PANEL_ORIGINS = ((0, 0), (960, 0), (0, 540), (960, 540))
PANEL_SCALE = 540.0 / 1536.0
PANEL_X_PAD = 120

# One shared execution timeline is used by both the full-episode and focused
# correction renderers.  The colors are BGR because OpenCV writes directly to
# the video frame.
PIPELINE_STAGES = (
    ("GRASP", (70, 205, 255)),
    ("LIFT", (95, 220, 145)),
    ("TRANSFER", (255, 170, 70)),
    ("PRE-INSERT", (205, 120, 235)),
    ("CORRECTION", (55, 220, 255)),
    ("INSERTION", (70, 115, 255)),
    ("RELEASE / RETURN", (220, 105, 190)),
)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_optional_json(path: Path) -> dict | None:
    return read_json(path) if path.is_file() else None


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(
        encoding="utf-8").splitlines() if line.strip()]


def frame_index_path(root: Path, camera: str) -> Path:
    flat = root / f"{camera}.frames.jsonl"
    nested = root / camera / f"{camera}.frames.jsonl"
    if flat.is_file():
        return flat
    if nested.is_file():
        return nested
    raise FileNotFoundError(f"frame index is absent for camera {camera}: {root}")


def transform(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return (T[:3, :3] @ np.asarray(points, float).T).T + T[:3, 3]


def cylinder(radius: float, z0: float, z1: float, n: int = 40):
    theta = np.linspace(0., 2. * np.pi, n, endpoint=False)
    xy = np.c_[radius * np.cos(theta), radius * np.sin(theta)]
    return (np.c_[xy, np.full(n, z0)], np.c_[xy, np.full(n, z1)])


def project(points_world: np.ndarray, camera: str, calibration: dict):
    intr = calibration["camera_calibration"]["intrinsics_full"][camera]
    K = np.asarray(intr["K_orig"], np.float64)
    dist = np.asarray(intr["dist_params"], np.float64)
    E = np.asarray(
        calibration["camera_calibration"]["extrinsics_full"][camera],
        np.float64)
    rvec, _ = cv2.Rodrigues(E[:3, :3])
    uv, _ = cv2.projectPoints(np.asarray(points_world, np.float64), rvec,
                              E[:3, 3], K, dist)
    return uv.reshape(-1, 2)


def panel_uv(uv: np.ndarray, panel: int) -> np.ndarray:
    x0, y0 = PANEL_ORIGINS[panel]
    out = np.asarray(uv, float) * PANEL_SCALE
    out[:, 0] += x0 + PANEL_X_PAD
    out[:, 1] += y0
    return out


def line(image, uv, color, width=3, closed=False):
    uv = np.asarray(uv, float)
    if len(uv) < 2 or not np.isfinite(uv).all():
        return
    cv2.polylines(image, [np.rint(uv).astype(np.int32).reshape(-1, 1, 2)],
                  closed, color, width, cv2.LINE_AA)


def point(image, uv, color, radius=6, width=-1):
    if np.isfinite(uv).all():
        cv2.circle(image, tuple(np.rint(uv).astype(int)), radius, color,
                   width, cv2.LINE_AA)


def nearest(rows, times, t, max_gap=.35):
    if not rows:
        return None
    i = bisect.bisect_left(times, t)
    options = []
    if i < len(rows):
        options.append(rows[i])
    if i:
        options.append(rows[i - 1])
    row = min(options, key=lambda r: abs(r[0] - t))
    return None if abs(row[0] - t) > max_gap else row[1]


def load_robot_samples(run_root: Path):
    rows = []
    for path in sorted((run_root / "controller_traces").glob(
            "*/controller_trace.json")):
        trace = read_json(path)
        for sample in trace.get("samples", []):
            q = np.r_[sample["arm_q"], sample["hand_raw_measured"][:1]]
            rows.append((float(sample["receipt_time_s"]), {
                "q": q, "force": float(sample.get("force_norm_n", np.nan)),
                "source": "measured"}))
    rows.sort(key=lambda row: row[0])
    return rows


def add_planned_segment(rows, path: Path, key: str, start: float, end: float,
                        source: str):
    q = np.asarray(np.load(path)[key], float)
    for i, config in enumerate(q):
        alpha = i / max(1, len(q) - 1)
        rows.append((start + alpha * (end - start), {
            "q": config[:8], "force": np.nan, "source": source}))


def _first_number(record: dict | None, *paths: tuple[str, ...]) -> float | None:
    """Return the first available nested numeric field from ``record``."""
    for path in paths:
        value = record
        for key in path:
            if not isinstance(value, dict) or key not in value:
                value = None
                break
            value = value[key]
        if isinstance(value, (int, float)):
            return float(value)
    return None


def pipeline_stage_starts(attempt: Path) -> list[float | None]:
    """Recover stage boundaries from saved execution evidence.

    The records are written by the motion callbacks themselves, so the stage
    bar follows controller wall-clock time rather than visual guesswork.  A
    failed/partial episode may omit later records; missing boundaries simply
    stay absent and do not prevent rendering the part that did execute.
    """
    pickup = read_optional_json(attempt / "pickup_execution.json")
    pickup_requested = read_optional_json(attempt / "pickup_started.json")
    lift = read_optional_json(attempt / "lift_execution.json")
    lift_requested = read_optional_json(attempt / "lift_started.json")
    transfer = read_optional_json(attempt / "transfer_execution.json")
    transfer_requested = read_optional_json(attempt / "transfer_started.json")
    guarded = read_optional_json(attempt / "guarded_insertion_execution.json")
    guarded_requested = read_optional_json(attempt / "guarded_insertion_started.json")
    release = read_optional_json(attempt / "socket_release_execution.json")
    failed_return = read_optional_json(attempt / "failed_return_stock_started.json")

    shift_reports = [read_json(path) for path in sorted(
        (attempt / "same_trial_xy/shifts").glob("*/report.json"))]
    shift_starts = [float(row["started_at_s"]) for row in shift_reports
                    if isinstance(row.get("started_at_s"), (int, float))]

    grasp_start = _first_number(
        pickup, ("pre_state", "sample_timestamp_s"), ("started_at_s",))
    if grasp_start is None:
        grasp_start = _first_number(pickup_requested, ("requested_at_s",))
    lift_start = _first_number(lift, ("started_at_s",),
                               ("controller_result", "started_at_s"))
    if lift_start is None:
        lift_start = _first_number(lift_requested, ("requested_at_s",))
    transfer_start = _first_number(
        transfer, ("started_at_s",), ("controller_result", "started_at_s"))
    if transfer_start is None:
        transfer_start = _first_number(transfer_requested, ("requested_at_s",))
    preinsert_start = _first_number(transfer, ("completed_at_s",),
                                    ("controller_result", "completed_at_s"))
    correction_start = min(shift_starts) if shift_starts else None
    insertion_start = _first_number(guarded, ("started_at_s",),
                                     ("stock_result", "started_at_s"))
    if insertion_start is None:
        insertion_start = _first_number(guarded_requested, ("requested_at_s",))

    recovery_candidates = [
        _first_number(release, ("started_at_s",)),
        _first_number(failed_return, ("requested_at_s",)),
        _first_number(guarded, ("completed_at_s",),
                      ("stock_result", "completed_at_s")),
    ]
    recovery_candidates = [value for value in recovery_candidates
                           if value is not None]
    recovery_start = min(recovery_candidates) if recovery_candidates else None
    return [grasp_start, lift_start, transfer_start, preinsert_start,
            correction_start, insertion_start, recovery_start]


def pipeline_stage_index(t: float, attempt: Path) -> int:
    starts = pipeline_stage_starts(attempt)
    active = 0
    for index, start in enumerate(starts):
        if start is not None and t >= start:
            active = index
    return active


def pipeline_stage_durations(attempt: Path, episode_end_s: float) -> list[float]:
    """Return observed wall-clock duration for every pipeline stage.

    Boundaries come from :func:`pipeline_stage_starts`; the final segment ends
    at the last recorded camera frame.  A stage that did not execute has zero
    duration instead of receiving an arbitrary equal-width placeholder.
    """
    starts = pipeline_stage_starts(attempt)
    finite = [value for value in starts if value is not None]
    if not finite or not np.isfinite(episode_end_s):
        return [0.0] * len(PIPELINE_STAGES)
    if episode_end_s < finite[-1]:
        raise ValueError("episode end precedes the final executed stage")
    durations = []
    for index, start in enumerate(starts):
        if start is None:
            durations.append(0.0)
            continue
        following = next((value for value in starts[index + 1:]
                          if value is not None), episode_end_s)
        durations.append(max(0.0, float(following) - float(start)))
    return durations


def phase_at(t: float, attempt: Path) -> str:
    return PIPELINE_STAGES[pipeline_stage_index(t, attempt)][0]


def draw_pipeline_stage_bar(image: np.ndarray, active: int,
                            y0: int | None = None,
                            y1: int | None = None, *,
                            durations_s: list[float] | None = None,
                            progress: float | None = None) -> None:
    """Draw a labeled, colored pipeline bar with past/current/future state."""
    height, width = image.shape[:2]
    y0 = height - 48 if y0 is None else int(y0)
    y1 = height if y1 is None else int(y1)
    y0 = max(0, y0)
    y1 = min(height, y1)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, y0), (width, y1), (7, 10, 15), -1)
    cv2.addWeighted(overlay, .88, image, .12, 0., image)
    gap = 4
    if durations_s is None:
        weights = np.ones(len(PIPELINE_STAGES), dtype=float)
    else:
        weights = np.asarray(durations_s, dtype=float)
        if (weights.shape != (len(PIPELINE_STAGES),) or
                not np.isfinite(weights).all() or np.any(weights < 0) or
                float(weights.sum()) <= 0):
            raise ValueError("stage durations must be finite nonnegative values")
    edges = np.rint(np.r_[0.0, np.cumsum(weights) / weights.sum() * width]
                    ).astype(int)
    for index, (label, color) in enumerate(PIPELINE_STAGES):
        left = int(edges[index]) + gap // 2
        right = int(edges[index + 1]) - gap // 2
        if right <= left:
            continue
        if index < active:
            fill = tuple(int(.52 * channel) for channel in color)
        elif index == active:
            fill = color
        else:
            fill = tuple(int(.20 * channel + 24) for channel in color)
        cv2.rectangle(image, (left, y0 + 4), (right, y1 - 4), fill, -1)
        if index == active:
            cv2.rectangle(image, (left, y0 + 3), (right, y1 - 3),
                          (245, 248, 250), 2, cv2.LINE_AA)
        font_scale = .39 if len(label) < 14 else .34
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        if text_width + 8 > right - left:
            continue
        text_x = left + max(4, (right - left - text_width) // 2)
        text_y = y0 + (y1 - y0 + text_height) // 2
        cv2.putText(image, label, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (250, 250, 250) if index <= active else (155, 160, 168),
                    1, cv2.LINE_AA)
    if progress is not None:
        if not np.isfinite(progress):
            raise ValueError("pipeline progress must be finite")
        marker_x = int(np.clip(progress, 0.0, 1.0) * (width - 1))
        cv2.line(image, (marker_x, y0), (marker_x, y1 - 1),
                 (255, 255, 255), 2, cv2.LINE_AA)


def draw_socket(image, camera, panel, T_world_socket, calibration):
    outer0, outer1 = cylinder(.025, .005, .055)
    bore0, bore1 = cylinder(.020, .005, .055)
    flange0, _ = cylinder(.060, .005, .005)
    for circle, color, width in (
            (outer1, (255, 0, 255), 3), (bore1, (0, 0, 255), 4),
            (flange0, (255, 180, 0), 2)):
        line(image, panel_uv(project(transform(T_world_socket, circle), camera,
                                     calibration), panel),
             color, width, True)
    axis = np.array([[0., 0., .005], [0., 0., .135]])
    line(image, panel_uv(project(transform(T_world_socket, axis), camera,
                                 calibration), panel), (0, 0, 255), 3)
    center = panel_uv(project(transform(T_world_socket,
                                        np.array([[0., 0., .055]])),
                              camera, calibration), panel)[0]
    point(image, center, (0, 0, 255), 7)


def key_metrics(T_world_key, T_world_socket):
    T_socket_key = np.linalg.inv(T_world_socket) @ T_world_key
    ends = transform(T_socket_key, np.array([[0., 0., 0.], [0., 0., .08]]))
    tip = ends[np.argmin(ends[:, 2])]
    axis = T_socket_key[:3, 2]
    if axis[2] > 0.:
        axis = -axis
    tilt = np.degrees(np.arccos(np.clip(-axis[2], -1., 1.)))
    depth = max(0., .055 - tip[2])
    return tip, float(tilt), float(depth)


def draw_key(image, camera, panel, T, calibration):
    c0, c1 = cylinder(.015, 0., .08)
    cyan = (255, 255, 0)
    for circle in (c0, c1):
        line(image, panel_uv(project(transform(T, circle), camera,
                                     calibration), panel), cyan, 3, True)
    for i in (0, 10, 20, 30):
        edge = np.vstack([c0[i], c1[i]])
        line(image, panel_uv(project(transform(T, edge), camera,
                                     calibration), panel), cyan, 2)
    axis = np.array([[0., 0., 0.], [0., 0., .08]])
    line(image, panel_uv(project(transform(T, axis), camera, calibration),
                         panel), (0, 255, 255), 3)


ROBOTIQ_VISUAL_TOKENS = (
    "robotiq", "knuckle", "finger", "finger_tip")


def gripper_mesh_local_hulls(robot: URDF) -> dict[str, np.ndarray]:
    """Cache the actual Robotiq visual-mesh hulls in geometry coordinates."""
    hulls = {}
    for node in robot.scene.graph.nodes_geometry:
        if not any(token in node.lower() for token in ROBOTIQ_VISUAL_TOKENS):
            continue
        _, geometry_name = robot.scene.graph[node]
        mesh = robot.scene.geometry[geometry_name]
        # One projected contour per visual submesh preserves the base, outer
        # knuckles, inner links and fingertips instead of reducing the hand to
        # a seven-joint stick figure.  A 3-D convex hull is sufficient for its
        # 2-D outer border and removes duplicated DAE vertices up front.
        hulls[node] = np.asarray(mesh.convex_hull.vertices, float)
    if not hulls:
        raise ValueError("Robotiq URDF exposes no visual gripper meshes")
    return hulls


def gripper_meshes_world(robot: URDF, q: np.ndarray,
                         T_world_robot: np.ndarray,
                         local_hulls: dict[str, np.ndarray]):
    robot.update_cfg(np.asarray(q[:8], float))
    meshes = []
    for node, vertices in local_hulls.items():
        T_robot_geometry, _ = robot.scene.graph[node]
        meshes.append(transform(T_world_robot @ T_robot_geometry, vertices))
    return meshes


def draw_gripper(image, camera, panel, meshes_world, calibration):
    for vertices in meshes_world:
        uv = panel_uv(project(vertices, camera, calibration), panel)
        if len(uv) < 3 or not np.isfinite(uv).all():
            continue
        hull = cv2.convexHull(np.rint(uv).astype(np.int32))
        cv2.polylines(image, [hull], True, (0, 165, 255), 3, cv2.LINE_AA)


def translucent_bar(image, y0, y1, alpha=.72):
    overlay = image.copy()
    cv2.rectangle(overlay, (0, y0), (image.shape[1], y1), (8, 12, 17), -1)
    cv2.addWeighted(overlay, alpha, image, 1. - alpha, 0, image)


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
        "--speedup", type=int, default=8,
        help=("render every Nth source frame while retaining the source FPS "
              "(default: 8 for an 8x full-episode video)"))
    args = parser.parse_args()
    if args.speedup < 1:
        parser.error("--speedup must be at least 1")

    calibration = read_json(args.run_root / "frozen_session_calibration.json")
    T_world_robot = np.asarray(calibration["c2r"], float)
    T_world_socket = T_world_robot @ np.asarray(
        calibration["socket_pose_robot"], float)
    tracker = [row for row in read_jsonl(
        args.run_root / "mvgotrack/mvgotrack_pose_stream.jsonl")
               if row.get("valid") and row.get("status") == "ok"]
    tracker_rows = sorted((float(row["received_unix_ns"]) * 1e-9, row)
                          for row in tracker)
    tracker_times = [row[0] for row in tracker_rows]

    indices = {camera: read_jsonl(frame_index_path(
        args.frame_index_root, camera)) for camera in CAMERAS}
    episode_stage_starts = pipeline_stage_starts(args.attempt_root)
    episode_start_s = next(
        value for value in episode_stage_starts if value is not None)
    episode_end_s = float(np.median([
        float(indices[camera][-1]["read_unix_ns"]) * 1e-9
        for camera in CAMERAS]))
    episode_stage_durations = pipeline_stage_durations(
        args.attempt_root, episode_end_s)
    robot_rows = load_robot_samples(args.run_root)
    pickup = read_optional_json(args.attempt_root / "pickup_execution.json")
    trial_npz = args.run_root / "trial_preflights/0000/planned_trajectories.npz"
    pickup_start = _first_number(
        pickup, ("pre_state", "sample_timestamp_s"), ("started_at_s",))
    pickup_end = _first_number(pickup, ("completed_at_s",))
    if (trial_npz.is_file() and pickup_start is not None and
            pickup_end is not None):
        add_planned_segment(robot_rows, trial_npz, "pickup_approach",
                            pickup_start, pickup_end, "planned grasp")
    guarded = read_optional_json(
        args.attempt_root / "guarded_insertion_execution.json")
    guarded_npz = (args.attempt_root /
                   "guarded_axial_handoffs/000/planned_trajectories.npz")
    guarded_start = _first_number(guarded, ("started_at_s",),
                                  ("stock_result", "started_at_s"))
    guarded_end = _first_number(guarded, ("completed_at_s",),
                                ("stock_result", "completed_at_s"))
    if (guarded_npz.is_file() and guarded_start is not None and
            guarded_end is not None):
        add_planned_segment(robot_rows, guarded_npz, "axial",
                            guarded_start, guarded_end, "planned insertion")

    release = read_optional_json(
        args.attempt_root / "socket_release_execution.json")
    release_npz = args.attempt_root / "socket_release_plan/paths.npz"
    release_start = _first_number(release, ("started_at_s",))
    release_open = _first_number(release, ("release_completed_at_s",))
    release_end = _first_number(release, ("clear_view_completed_at_s",))
    if (release_npz.is_file() and release_start is not None and
            release_open is not None and release_end is not None):
        add_planned_segment(robot_rows, release_npz, "opening", release_start,
                            release_open, "planned release")
        split = release_open + .41 * (release_end - release_open)
        add_planned_segment(robot_rows, release_npz, "axial_exit", release_open,
                            split, "planned axial exit")
        add_planned_segment(robot_rows, release_npz, "retract", split,
                            release_end, "planned retract")
    robot_rows.sort(key=lambda row: row[0])
    robot_times = [row[0] for row in robot_rows]

    xy_shift = read_optional_json(
        args.attempt_root / "same_trial_xy/shifts/000/report.json")
    tilt_shift = read_optional_json(
        args.attempt_root /
        "same_trial_xy/shifts/001_axis_alignment/report.json")
    correction_text = None
    if xy_shift is not None:
        correction_text = (
            "XY cmd ({:+.2f}, {:+.2f}) mm  |  FK ({:+.2f}, {:+.2f}) mm".format(
                *(1000. * np.asarray(xy_shift["increment_socket_m"])),
                *(1000. * np.asarray(
                    xy_shift["measured_increment_socket_m"]))))
    tilt_text = None
    if tilt_shift is not None:
        tilt_text = (
            "tilt cmd ({:+.2f}, {:+.2f}) deg  |  FK ({:+.2f}, {:+.2f}) deg".format(
                *(np.degrees(np.asarray(
                    tilt_shift["tilt_rotvec_socket_rad"][:2]))),
                *(np.degrees(np.asarray(
                    tilt_shift["measured_rotvec_socket_rad"][:2])))))

    cap = cv2.VideoCapture(str(args.input))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    robot = None
    gripper_hulls = {}
    if args.show_gripper:
        if args.robot_urdf is None:
            parser.error("--show-gripper requires --robot-urdf")
        robot = URDF.load(str(args.robot_urdf), build_scene_graph=True,
                          load_meshes=True)
        gripper_hulls = gripper_mesh_local_hulls(robot)
    source_frame_i = 0
    written = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        selected_frame_i = source_frame_i
        source_frame_i += 1
        if selected_frame_i % args.speedup:
            continue
        frame_times = []
        for camera in CAMERAS:
            rows = indices[camera]
            j = min(selected_frame_i, len(rows) - 1)
            frame_times.append(float(rows[j]["read_unix_ns"]) * 1e-9)
        t = float(np.median(frame_times))
        tracked = nearest(tracker_rows, tracker_times, t, max_gap=.5)
        state = nearest(robot_rows, robot_times, t, max_gap=10.)
        T_key = None if tracked is None else np.asarray(tracked["T"], float)
        grip = None
        force = np.nan
        state_source = "unavailable"
        if state is not None:
            force = state["force"]
            state_source = state["source"]
            if robot is not None:
                grip = gripper_meshes_world(
                    robot, state["q"], T_world_robot, gripper_hulls)

        for panel, camera in enumerate(CAMERAS):
            draw_socket(frame, camera, panel, T_world_socket, calibration)
            if T_key is not None:
                draw_key(frame, camera, panel, T_key, calibration)
            if grip is not None:
                draw_gripper(frame, camera, panel, grip, calibration)
        translucent_bar(frame, 0, 64)
        translucent_bar(frame, height - 184, height)
        for panel, camera in enumerate(CAMERAS):
            x0, y0 = PANEL_ORIGINS[panel]
            cv2.putText(frame, camera, (x0 + 132, y0 + 92),
                        cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 2,
                        cv2.LINE_AA)
        phase = phase_at(t, args.attempt_root)
        cv2.putText(frame, phase, (24, 42), cv2.FONT_HERSHEY_DUPLEX, .92,
                    (255, 255, 255), 2, cv2.LINE_AA)
        elapsed = t - min(frame_times[0], float(indices[CAMERAS[0]][0][
            "read_unix_ns"]) * 1e-9)
        cv2.putText(frame, f"t = {elapsed:05.1f} s  |  {args.speedup}x",
                    (1500, 42), cv2.FONT_HERSHEY_SIMPLEX, .64,
                    (210, 220, 230), 2, cv2.LINE_AA)

        score_text = "key tracker: unavailable"
        metric_text = "tip residual / tilt / modeled depth: unavailable"
        if tracked is not None:
            tip, tilt, depth = key_metrics(T_key, T_world_socket)
            score_text = f"MV-GoTrack score {float(tracked['score']):.3f}"
            metric_text = (f"key tip in socket frame: XY {1000*tip[0]:+.2f}, "
                           f"{1000*tip[1]:+.2f} mm  |  tilt {tilt:.2f} deg  |  "
                           f"modeled depth {1000*depth:.1f} mm")
        force_text = ("F/T unavailable" if not np.isfinite(force) else
                      f"FR3 |F| {force:.1f} N")
        cv2.putText(frame, metric_text, (24, height - 148),
                    cv2.FONT_HERSHEY_SIMPLEX, .63, (255, 255, 255), 2,
                    cv2.LINE_AA)
        state_label = (f"gripper FK: {state_source}" if args.show_gripper else
                       f"FR3 state: {state_source}")
        cv2.putText(frame, f"{score_text}  |  {state_label}  |  {force_text}",
                    (24, height - 116), cv2.FONT_HERSHEY_SIMPLEX, .58,
                    (210, 220, 230), 2, cv2.LINE_AA)
        if (xy_shift is not None and correction_text is not None and
                t >= float(xy_shift["started_at_s"])):
            cv2.putText(frame, correction_text, (24, height - 84),
                        cv2.FONT_HERSHEY_SIMPLEX, .58, (80, 220, 255), 2,
                        cv2.LINE_AA)
        if (tilt_shift is not None and tilt_text is not None and
                t >= float(tilt_shift["started_at_s"])):
            cv2.putText(frame, tilt_text, (24, height - 56),
                        cv2.FONT_HERSHEY_SIMPLEX, .58, (120, 255, 160), 2,
                        cv2.LINE_AA)
        draw_pipeline_stage_bar(
            frame, pipeline_stage_index(t, args.attempt_root),
            height - 48, height, durations_s=episode_stage_durations,
            progress=((t - episode_start_s) /
                      max(episode_end_s - episode_start_s, 1e-9)))
        writer.write(frame)
        written += 1

    cap.release()
    writer.release()
    print(json.dumps({"output": str(args.output),
                      "source_frames": source_frame_i,
                      "written_frames": written,
                      "fps": fps,
                      "speedup": args.speedup,
                      "output_duration_s": written / fps}, indent=2))


if __name__ == "__main__":
    main()
