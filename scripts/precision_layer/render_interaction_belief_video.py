#!/usr/bin/env python3
"""Render one compositional MuJoCo episode with GT/model-belief overlays.

The renderer replays the stored procedural scene using the same MuJoCo model
and waypoint stepping contract used to generate the privileged labels.  It
does not synthesize a replacement motion.  Point-state, causal-history and
structured-belief rows are read from already-materialized prediction JSONs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import Mapping, Sequence

import cv2
import numpy as np


REPOSITORY = Path(__file__).resolve().parents[2]
import sys

if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from precision_layer.compositional_interaction_modes import (  # noqa: E402
    CONTACT_PHASES,
    COUNTERPART_RESPONSES,
    RELATIVE_MOTION_MODES,
)
from precision_layer.compositional_mujoco import (  # noqa: E402
    build_compositional_model,
    compositional_scene_from_mapping,
)
from precision_layer.procedural_mujoco import set_payload_pose  # noqa: E402


FACTOR_KEYS = ("contact", "phase", "relative", "response")
FACTOR_LABELS = {
    "contact": "CONTACT",
    "phase": "PHASE",
    "relative": "RELATIVE MOTION",
    "response": "COUNTERPART RESPONSE",
}
VOCABULARIES = {
    "phase": CONTACT_PHASES,
    "relative": RELATIVE_MOTION_MODES,
    "response": COUNTERPART_RESPONSES,
}

# OpenCV uses BGR.
BG = (17, 22, 30)
PANEL = (26, 33, 44)
PANEL_ALT = (34, 42, 54)
TEXT = (235, 240, 246)
MUTED = (156, 166, 180)
GRID = (61, 72, 87)
GOOD = (92, 201, 126)
BAD = (98, 108, 239)
GT_COLOR = (81, 180, 246)
PAYLOAD_COLOR = np.asarray((0.10, 0.55, 0.95, 1.0), dtype=float)
GOAL_COLOR = np.asarray((0.18, 0.82, 0.42, 0.75), dtype=float)
FIXED_COLOR = np.asarray((0.63, 0.68, 0.76, 1.0), dtype=float)
MOVABLE_COLOR = np.asarray((0.95, 0.55, 0.18, 1.0), dtype=float)
CORRECT_COLOR = np.asarray((0.20, 0.92, 0.48, 1.0), dtype=float)
TRUTH_COLOR = np.asarray((1.00, 0.72, 0.16, 1.0), dtype=float)
PREDICTED_COLOR = np.asarray((0.86, 0.28, 0.94, 1.0), dtype=float)


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _case_rows(path: Path, case_id: str) -> list[dict]:
    prefix = f"{case_id}:"
    rows = [row for row in _json(path) if str(row["sample_id"]).startswith(prefix)]
    rows.sort(key=lambda row: int(str(row["sample_id"]).rsplit("_", 1)[1]))
    if not rows:
        raise ValueError(f"no prediction rows for {case_id}: {path}")
    return rows


def _prediction_label(row: Mapping, factor: str) -> tuple[str, float, int]:
    probabilities = np.asarray(row["prediction"][factor], dtype=float)
    index = int(np.argmax(probabilities))
    vocabulary: Sequence[str] = (
        row["contact_candidates"] if factor == "contact" else
        VOCABULARIES[factor]
    )
    return str(vocabulary[index]), float(probabilities[index]), index


def _truth_label(row: Mapping, factor: str) -> tuple[str, int]:
    index = int(row["truth"][factor])
    vocabulary: Sequence[str] = (
        row["contact_candidates"] if factor == "contact" else
        VOCABULARIES[factor]
    )
    return str(vocabulary[index]), index


def _put(
    image: np.ndarray,
    text: str,
    position: tuple[int, int],
    *,
    scale: float = 0.58,
    color: tuple[int, int, int] = TEXT,
    thickness: int = 1,
) -> None:
    cv2.putText(
        image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
        thickness, cv2.LINE_AA)


def _ellipsize(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(1, limit - 1)] + "~"


def _base_geometry_colors(model, entity_geoms: Mapping[str, Sequence[str]]) -> None:
    for entity_id, names in entity_geoms.items():
        if entity_id == "goal":
            color = GOAL_COLOR
        elif entity_id.startswith("movable_"):
            color = MOVABLE_COLOR
        else:
            color = FIXED_COLOR
        for name in names:
            model.geom_rgba[model.geom(name).id] = color
    payload_index = 0
    while True:
        name = f"payload_geom_{payload_index:02d}"
        try:
            geom_id = model.geom(name).id
        except KeyError:
            break
        model.geom_rgba[geom_id] = PAYLOAD_COLOR
        payload_index += 1


def _highlight_contacts(
    model,
    entity_geoms: Mapping[str, Sequence[str]],
    *,
    truth: str,
    predicted: str,
) -> None:
    _base_geometry_colors(model, entity_geoms)
    if truth == "none" and predicted == "none":
        return
    if truth == predicted:
        targets = () if truth == "none" else entity_geoms.get(truth, ())
        for name in targets:
            model.geom_rgba[model.geom(name).id] = CORRECT_COLOR
        return
    if truth != "none":
        for name in entity_geoms.get(truth, ()):
            model.geom_rgba[model.geom(name).id] = TRUTH_COLOR
    if predicted != "none":
        for name in entity_geoms.get(predicted, ()):
            model.geom_rgba[model.geom(name).id] = PREDICTED_COLOR


def _prepare_render(model, *, width: int, height: int) -> None:
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    model.vis.headlight.active = 1
    model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
    model.vis.headlight.diffuse[:] = (0.82, 0.82, 0.82)
    model.vis.headlight.specular[:] = (0.15, 0.15, 0.15)


def _composite_scene(canvas: np.ndarray, rgb: np.ndarray) -> None:
    scene_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # MuJoCo has no skybox in this evidence model.  Replace only the exact
    # black framebuffer background; rendered geometry remains untouched.
    background = np.all(scene_bgr <= 1, axis=2)
    scene_bgr[background] = (12, 16, 22)
    canvas[100:880, 35:1245] = scene_bgr
    cv2.rectangle(canvas, (35, 100), (1244, 879), GRID, 1, cv2.LINE_AA)


def _draw_header(
    canvas: np.ndarray,
    *,
    case_id: str,
    waypoint: int,
    total: int,
    sim_time_s: float,
    sample_period_s: float,
) -> None:
    _put(canvas, "STRUCTURED INTERACTION BELIEF - MUJOCO REPLAY", (38, 44),
         scale=0.88, thickness=2)
    slow = (1.0 / 12.0 * 2.0) / sample_period_s
    _put(canvas, f"{case_id}  |  waypoint {waypoint:02d}/{total - 1:02d}  |  "
         f"sim {sim_time_s:.3f} s  |  {slow:.1f}x inspection slow-motion",
         (40, 77), scale=0.54, color=MUTED)


def _draw_table(
    canvas: np.ndarray,
    *,
    rows_by_model: Mapping[str, Sequence[dict]],
    index: int,
) -> None:
    x0, y0, width = 1275, 100, 610
    cv2.rectangle(canvas, (x0, y0), (x0 + width, 879), PANEL, -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + width, 879), GRID, 1)
    truth_row = rows_by_model["structured"][index]
    truth_labels = {factor: _truth_label(truth_row, factor) for factor in FACTOR_KEYS}
    _put(canvas, "GROUND TRUTH vs MODEL BELIEF", (x0 + 22, y0 + 38),
         scale=0.68, thickness=2)
    _put(canvas, "Green = correct   Red = wrong   value in parentheses = confidence",
         (x0 + 22, y0 + 66), scale=0.42, color=MUTED)

    column_x = {
        "model": x0 + 18,
        "contact": x0 + 118,
        "phase": x0 + 270,
        "relative": x0 + 378,
        "response": x0 + 492,
    }
    header_y = y0 + 111
    for key, label in (
        ("model", "SOURCE"), ("contact", "CONTACT"), ("phase", "PHASE"),
        ("relative", "MOTION"), ("response", "RESPONSE"),
    ):
        _put(canvas, label, (column_x[key], header_y), scale=0.41, color=MUTED)
    cv2.line(canvas, (x0 + 18, header_y + 10), (x0 + width - 18, header_y + 10), GRID, 1)

    model_order = ("truth", "point", "history", "structured")
    model_names = {
        "truth": "GT", "point": "Point", "history": "History",
        "structured": "Structured",
    }
    row_y = header_y + 53
    row_height = 80
    for model_name in model_order:
        if model_name == "truth":
            row = truth_row
            values = {
                factor: (truth_labels[factor][0], 1.0, truth_labels[factor][1])
                for factor in FACTOR_KEYS
            }
        else:
            row = rows_by_model[model_name][index]
            values = {
                factor: _prediction_label(row, factor) for factor in FACTOR_KEYS
            }
        if model_name == "structured":
            cv2.rectangle(
                canvas, (x0 + 10, row_y - 31),
                (x0 + width - 10, row_y + 39), PANEL_ALT, -1)
        _put(canvas, model_names[model_name], (column_x["model"], row_y),
             scale=0.52, color=(GT_COLOR if model_name == "truth" else TEXT),
             thickness=(2 if model_name in {"truth", "structured"} else 1))
        for factor in FACTOR_KEYS:
            label, confidence, predicted_index = values[factor]
            truth_index = truth_labels[factor][1]
            color = GT_COLOR if model_name == "truth" else (
                GOOD if predicted_index == truth_index else BAD)
            limit = 16 if factor == "contact" else 12
            _put(canvas, _ellipsize(label, limit),
                 (column_x[factor], row_y - 8), scale=0.43, color=color,
                 thickness=1)
            if model_name != "truth":
                _put(canvas, f"({confidence:.2f})",
                     (column_x[factor], row_y + 17), scale=0.38, color=MUTED)
        row_y += row_height

    gt_contact = truth_labels["contact"][0]
    structured_contact, structured_conf, _ = _prediction_label(
        rows_by_model["structured"][index], "contact")
    info_y = y0 + 475
    cv2.line(canvas, (x0 + 18, info_y - 20), (x0 + width - 18, info_y - 20), GRID, 1)
    _put(canvas, "SCENE COLOR", (x0 + 22, info_y), scale=0.48, color=MUTED)
    if gt_contact == structured_contact:
        cv2.circle(canvas, (x0 + 33, info_y + 36), 7, GOOD, -1)
        _put(canvas, f"GT and structured agree: {gt_contact}",
             (x0 + 52, info_y + 42), scale=0.48)
    else:
        cv2.circle(canvas, (x0 + 33, info_y + 35), 7, (41, 183, 255), -1)
        _put(canvas, f"yellow = GT: {gt_contact}",
             (x0 + 52, info_y + 41), scale=0.46)
        cv2.circle(canvas, (x0 + 33, info_y + 69), 7, (240, 74, 219), -1)
        _put(canvas, f"magenta = prediction: {structured_contact}",
             (x0 + 52, info_y + 75), scale=0.46)

    explanation_y = y0 + 600
    _put(canvas, "CURRENT PHYSICAL INTERPRETATION", (x0 + 22, explanation_y),
         scale=0.48, color=MUTED)
    phase = truth_labels["phase"][0]
    motion = truth_labels["relative"][0]
    response = truth_labels["response"][0]
    lines = [
        f"contact: {gt_contact}",
        f"phase: {phase}",
        f"relative motion: {motion}",
        f"counterpart response: {response}",
        f"structured contact confidence: {structured_conf:.2f}",
    ]
    for line_index, line in enumerate(lines):
        _put(canvas, line, (x0 + 24, explanation_y + 34 + line_index * 27),
             scale=0.48, color=(TEXT if line_index < 4 else MUTED))


def _draw_timeline(
    canvas: np.ndarray,
    *,
    rows: Sequence[dict],
    index: int,
) -> None:
    x0, x1, y = 55, 1865, 967
    _put(canvas, "GT CONTACT PHASE", (55, 925), scale=0.49, color=MUTED)
    colors = {
        0: (96, 105, 119),
        1: (41, 183, 255),
        2: (92, 201, 126),
    }
    count = len(rows)
    segment_width = (x1 - x0) / count
    for waypoint, row in enumerate(rows):
        phase = int(row["truth"]["phase"])
        start = int(round(x0 + waypoint * segment_width))
        end = int(round(x0 + (waypoint + 1) * segment_width))
        cv2.rectangle(canvas, (start, y), (max(start + 1, end), y + 28), colors[phase], -1)
    cursor_x = int(round(x0 + (index + 0.5) * segment_width))
    cv2.line(canvas, (cursor_x, y - 18), (cursor_x, y + 45), TEXT, 3, cv2.LINE_AA)
    _put(canvas, "separation", (55, 1031), scale=0.43, color=colors[0])
    _put(canvas, "onset", (190, 1031), scale=0.43, color=colors[1])
    _put(canvas, "sustained", (280, 1031), scale=0.43, color=colors[2])
    _put(canvas, "Playback uses the exact 61-waypoint MuJoCo evidence trajectory.",
         (1280, 1031), scale=0.43, color=MUTED)


def render_video(arguments: argparse.Namespace) -> Path:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    physics_root = arguments.physics_root.resolve()
    scene_mapping = _json(physics_root / "scenes" / f"{arguments.case_id}.json")
    program = _json(physics_root / "programs" / f"{arguments.case_id}.json")
    scene = compositional_scene_from_mapping(scene_mapping, program)
    model, _, entity_geoms, _ = build_compositional_model(scene)
    _prepare_render(model, width=1210, height=780)
    data = mujoco.MjData(model)
    geom_to_entity = {
        model.geom(name).id: entity_id
        for entity_id, names in entity_geoms.items() for name in names
    }
    del geom_to_entity  # Rendering uses the already-materialized GT labels.

    rows_by_model = {
        "point": _case_rows(arguments.point_samples, arguments.case_id),
        "history": _case_rows(arguments.history_samples, arguments.case_id),
        "structured": _case_rows(arguments.structured_samples, arguments.case_id),
    }
    sample_count = len(rows_by_model["structured"])
    if any(len(rows) != sample_count for rows in rows_by_model.values()):
        raise ValueError("model prediction sequences have different lengths")
    if sample_count != len(scene.trajectory_positions):
        raise ValueError("prediction and physics trajectory lengths differ")

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0.18, 0.0, 0.10)
    camera.distance = 0.55
    camera.azimuth = -102.0
    camera.elevation = -28.0
    renderer = mujoco.Renderer(model, height=780, width=1210)

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "bgr24",
        "-video_size", "1920x1080", "-framerate", str(arguments.fps),
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(arguments.output),
    ], stdin=subprocess.PIPE)
    assert ffmpeg.stdin is not None
    preview = None
    sample_period_s = 0.01
    for index, (position, quaternion) in enumerate(zip(
            scene.trajectory_positions, scene.trajectory_quaternions_wxyz)):
        set_payload_pose(model, data, position, quaternion)
        mujoco.mj_forward(model, data)
        for _ in range(arguments.physics_steps_per_waypoint):
            mujoco.mj_step(model, data)

        truth_contact, _ = _truth_label(rows_by_model["structured"][index], "contact")
        predicted_contact, _, _ = _prediction_label(
            rows_by_model["structured"][index], "contact")
        _highlight_contacts(
            model, entity_geoms, truth=truth_contact,
            predicted=predicted_contact)
        renderer.update_scene(data, camera=camera)
        rgb = renderer.render()

        canvas = np.full((1080, 1920, 3), BG, dtype=np.uint8)
        _draw_header(
            canvas, case_id=arguments.case_id, waypoint=index,
            total=sample_count, sim_time_s=float(data.time),
            sample_period_s=sample_period_s)
        _composite_scene(canvas, rgb)
        _draw_table(canvas, rows_by_model=rows_by_model, index=index)
        _draw_timeline(canvas, rows=rows_by_model["structured"], index=index)
        # Prefer a frame that exposes the current known response failure:
        # no-transfer is repeatedly predicted as transfer on the held-out case.
        truth_response = int(rows_by_model["structured"][index]["truth"]["response"])
        if preview is None and truth_response == 2:
            preview = canvas.copy()
        repeats = arguments.hold_frames if index in {0, sample_count - 1} else arguments.frames_per_waypoint
        for _ in range(repeats):
            ffmpeg.stdin.write(canvas.tobytes())

    ffmpeg.stdin.close()
    return_code = ffmpeg.wait()
    renderer.close()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {return_code}")
    if preview is None:
        raise RuntimeError("preview frame was not materialized")
    preview_path = arguments.output.with_suffix(".preview.png")
    if not cv2.imwrite(str(preview_path), preview):
        raise RuntimeError(f"failed to write {preview_path}")
    return arguments.output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("physics_root", type=Path)
    parser.add_argument("point_samples", type=Path)
    parser.add_argument("history_samples", type=Path)
    parser.add_argument("structured_samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case-id", default="test_0022")
    parser.add_argument("--physics-steps-per-waypoint", type=int, default=5)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--frames-per-waypoint", type=int, default=2)
    parser.add_argument("--hold-frames", type=int, default=18)
    arguments = parser.parse_args()
    if arguments.physics_steps_per_waypoint < 1:
        parser.error("--physics-steps-per-waypoint must be positive")
    if arguments.fps < 1 or arguments.frames_per_waypoint < 1 or arguments.hold_frames < 1:
        parser.error("frame settings must be positive")
    result = render_video(arguments)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
