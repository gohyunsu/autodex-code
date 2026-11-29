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


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(
        encoding="utf-8").splitlines() if line.strip()]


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


def phase_at(t: float, attempt: Path) -> str:
    spans = []

    def add(label, path, start_key="started_at_s", end_key="completed_at_s"):
        if path.is_file():
            record = read_json(path)
            if start_key in record and end_key in record:
                spans.append((float(record[start_key]), float(record[end_key]), label))

    pickup = read_json(attempt / "pickup_execution.json")
    spans.append((float(pickup["pre_state"]["sample_timestamp_s"]),
                  float(pickup["completed_at_s"]), "GRASP / SQUEEZE"))
    add("LIFT", attempt / "lift_execution.json")
    add("TRANSFER TO PRE-INSERT", attempt / "transfer_execution.json")
    add("XY CORRECTION", attempt / "same_trial_xy/shifts/000/report.json")
    add("AXIS CORRECTION", attempt /
        "same_trial_xy/shifts/001_axis_alignment/report.json")
    add("AXIAL RETURN", attempt / "same_trial_xy/shifts/003/report.json")
    add("GUARDED INSERTION", attempt / "guarded_insertion_execution.json")
    release = read_json(attempt / "socket_release_execution.json")
    spans.append((float(release["started_at_s"]),
                  float(release["release_completed_at_s"]), "RELEASE"))
    spans.append((float(release["release_completed_at_s"]),
                  float(release["clear_view_completed_at_s"]),
                  "RETRACT TO CLEAR VIEW"))
    active = [row for row in spans if row[0] <= t <= row[1]]
    return active[-1][2] if active else "OBSERVE / PLAN"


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
    parser.add_argument("--robot-urdf", type=Path, required=True)
    args = parser.parse_args()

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

    indices = {camera: read_jsonl(
        args.frame_index_root / f"{camera}.frames.jsonl") for camera in CAMERAS}
    robot_rows = load_robot_samples(args.run_root)
    guarded = read_json(args.attempt_root / "guarded_insertion_execution.json")
    add_planned_segment(
        robot_rows, args.attempt_root /
        "guarded_axial_handoffs/000/planned_trajectories.npz", "axial",
        float(guarded["started_at_s"]), float(guarded["completed_at_s"]),
        "planned insertion")
    release = read_json(args.attempt_root / "socket_release_execution.json")
    release_start = float(release["started_at_s"])
    release_open = float(release["release_completed_at_s"])
    release_end = float(release["clear_view_completed_at_s"])
    release_npz = args.attempt_root / "socket_release_plan/paths.npz"
    add_planned_segment(robot_rows, release_npz, "opening", release_start,
                        release_open, "planned release")
    split = release_open + .41 * (release_end - release_open)
    add_planned_segment(robot_rows, release_npz, "axial_exit", release_open,
                        split, "planned axial exit")
    add_planned_segment(robot_rows, release_npz, "retract", split, release_end,
                        "planned retract")
    robot_rows.sort(key=lambda row: row[0])
    robot_times = [row[0] for row in robot_rows]

    observations = [read_json(args.attempt_root /
        f"same_trial_xy/observations/{i:03d}.json") for i in range(3)]
    xy_shift = read_json(args.attempt_root /
                         "same_trial_xy/shifts/000/report.json")
    tilt_shift = read_json(args.attempt_root /
        "same_trial_xy/shifts/001_axis_alignment/report.json")
    correction_text = (
        "XY cmd ({:+.2f}, {:+.2f}) mm  |  FK ({:+.2f}, {:+.2f}) mm".format(
            *(1000. * np.asarray(xy_shift["increment_socket_m"])),
            *(1000. * np.asarray(xy_shift["measured_increment_socket_m"]))))
    tilt_text = (
        "tilt cmd ({:+.2f}, {:+.2f}) deg  |  FK ({:+.2f}, {:+.2f}) deg".format(
            *(np.degrees(np.asarray(tilt_shift["tilt_rotvec_socket_rad"][:2]))),
            *(np.degrees(np.asarray(tilt_shift["measured_rotvec_socket_rad"][:2])))))

    cap = cv2.VideoCapture(str(args.input))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    robot = URDF.load(str(args.robot_urdf), build_scene_graph=True,
                      load_meshes=True)
    gripper_hulls = gripper_mesh_local_hulls(robot)
    frame_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_times = []
        for camera in CAMERAS:
            rows = indices[camera]
            j = min(frame_i, len(rows) - 1)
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
            grip = gripper_meshes_world(
                robot, state["q"], T_world_robot, gripper_hulls)

        for panel, camera in enumerate(CAMERAS):
            draw_socket(frame, camera, panel, T_world_socket, calibration)
            if T_key is not None:
                draw_key(frame, camera, panel, T_key, calibration)
            if grip is not None:
                draw_gripper(frame, camera, panel, grip, calibration)
        translucent_bar(frame, 0, 64)
        translucent_bar(frame, height - 148, height)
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
        cv2.putText(frame, f"t = {elapsed:05.1f} s  |  natural speed",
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
        cv2.putText(frame, metric_text, (24, height - 112),
                    cv2.FONT_HERSHEY_SIMPLEX, .63, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(frame, f"{score_text}  |  gripper FK: {state_source}  |  {force_text}",
                    (24, height - 80), cv2.FONT_HERSHEY_SIMPLEX, .58,
                    (210, 220, 230), 2, cv2.LINE_AA)
        if t >= float(xy_shift["started_at_s"]):
            cv2.putText(frame, correction_text, (24, height - 48),
                        cv2.FONT_HERSHEY_SIMPLEX, .58, (80, 220, 255), 2,
                        cv2.LINE_AA)
        if t >= float(tilt_shift["started_at_s"]):
            cv2.putText(frame, tilt_text, (24, height - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, .58, (120, 255, 160), 2,
                        cv2.LINE_AA)
        writer.write(frame)
        frame_i += 1

    cap.release()
    writer.release()
    print(json.dumps({"output": str(args.output), "frames": frame_i,
                      "fps": fps}, indent=2))


if __name__ == "__main__":
    main()
