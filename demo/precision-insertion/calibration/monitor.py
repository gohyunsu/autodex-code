"""Reusable four-view calibration monitor independent of OpenCV HighGUI."""

from __future__ import annotations

import cv2
import math
import numpy as np

from .charuco import detect, draw_detection


_HISTORY_COLOURS = (
    (255, 128, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0),
    (180, 80, 255), (80, 220, 120), (255, 80, 80), (80, 180, 255),
)


def load_capture_points(session_dir, camera_ids) -> dict[str, list[tuple[int, np.ndarray]]]:
    """Load prior full-resolution ChArUco points for monitor history."""
    history = {str(camera): [] for camera in camera_ids}
    if not session_dir.exists():
        return history
    for capture_dir in sorted(
            path for path in session_dir.iterdir()
            if path.is_dir() and path.name.isdigit()):
        index = int(capture_dir.name)
        for camera in history:
            path = capture_dir / "markers_2d" / f"{camera}_corner.npy"
            if not path.is_file():
                continue
            corners = np.load(path).reshape(-1, 2)
            if len(corners):
                history[camera].append((index, corners.astype(np.float32)))
    return history


def append_capture_points(history, index: int, snapshot, detector) -> None:
    """Append a just-saved observation without re-reading the session."""
    for camera, image in snapshot.images_bgr.items():
        corners, ids = detect(detector, image)
        if len(ids):
            history.setdefault(camera, []).append(
                (index, corners.astype(np.float32)))


def _draw_points(image, current_corners, prior) -> np.ndarray:
    overlay = image.copy()
    for index, corners in prior:
        colour = _HISTORY_COLOURS[index % len(_HISTORY_COLOURS)]
        for x, y in np.asarray(corners).reshape(-1, 2):
            cv2.circle(overlay, (int(round(x)), int(round(y))),
                       4, colour, -1, cv2.LINE_AA)
        x, y = np.mean(corners, axis=0)
        point = (int(round(x)), int(round(y)))
        cv2.circle(overlay, point, 10, colour, 3, cv2.LINE_AA)
        cv2.putText(overlay, str(index), (point[0] + 12, point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, 2, cv2.LINE_AA)
    if len(current_corners):
        centre = np.mean(current_corners, axis=0)
        point = (int(round(centre[0])), int(round(centre[1])))
        cv2.drawMarker(overlay, point, (255, 255, 255),
                       cv2.MARKER_CROSS, 38, 8, cv2.LINE_AA)
        cv2.circle(overlay, point, 18, (255, 0, 255), 5, cv2.LINE_AA)
    return overlay


_CAPTURE4_ORDER = ("26053248", "25322639", "25305462", "25322642")


def _preview_order(images, camera_ids=None) -> tuple[str, ...]:
    requested = set(images if camera_ids is None else map(str, camera_ids))
    missing = requested - set(images)
    if missing:
        raise KeyError(f"snapshot is missing cameras: {sorted(missing)}")
    preferred = [serial for serial in _CAPTURE4_ORDER if serial in requested]
    return tuple(preferred + sorted(requested - set(preferred)))


def preview_grid(snapshot, detector, *, tile_width: int,
                 history=None, camera_ids=None) -> tuple[np.ndarray, dict]:
    """Build a display-only responsive grid; saved images stay full size."""
    order = _preview_order(snapshot.images_bgr, camera_ids)
    if not order:
        raise ValueError("calibration preview needs at least one camera")
    tiles = []
    counts = {}
    for serial in order:
        image = snapshot.images_bgr[serial]
        corners, ids = detect(detector, image)
        counts[serial] = int(len(ids))
        overlay = draw_detection(image, corners, ids)
        overlay = _draw_points(
            overlay, corners, [] if history is None else history.get(serial, []))
        tile_height = int(round(tile_width * image.shape[0] / image.shape[1]))
        tile = cv2.resize(
            overlay, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        label = f"{serial} | {len(ids)} corners"
        cv2.putText(tile, label, (18, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(tile, label, (18, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    columns = int(math.ceil(math.sqrt(len(tiles))))
    rows = int(math.ceil(len(tiles) / columns))
    blank = np.zeros_like(tiles[0])
    padded = tiles + [blank] * (rows * columns - len(tiles))
    grid = np.vstack([
        np.hstack(padded[row * columns:(row + 1) * columns])
        for row in range(rows)
    ])
    return grid, counts


class TkMonitor:
    """Small GUI independent of the headless OpenCV wheel used for planning."""

    def __init__(self, title: str) -> None:
        import tkinter as tk

        self._tk = tk
        self._root = tk.Tk()
        self._root.title(title)
        self._label = tk.Label(self._root, background="black")
        self._label.pack(fill=tk.BOTH, expand=True)
        self._command: str | None = None
        self._root.bind_all("<KeyPress-c>", lambda _event: self._set("capture"))
        self._root.bind_all("<KeyPress-q>", lambda _event: self._set("quit"))
        self._root.protocol("WM_DELETE_WINDOW", lambda: self._set("quit"))
        self._label.bind("<Configure>", self._schedule_resize)
        self._source_image = None
        self._photo = None
        self._resize_job = None
        self._button_bar = None

    def add_button(self, label: str, command: str, *, key: str | None = None):
        """Add a bottom control button and an optional one-character shortcut."""
        if not label or not command or (key is not None and len(key) != 1):
            raise ValueError("monitor button needs a label, command and optional key")
        if self._button_bar is None:
            self._button_bar = self._tk.Frame(self._root)
            self._button_bar.pack(
                side=self._tk.BOTTOM, fill=self._tk.X, before=self._label)
        button = self._tk.Button(
            self._button_bar, text=label,
            command=lambda: self._set(command), padx=16, pady=6)
        button.pack(side=self._tk.LEFT, padx=6, pady=5)
        if key is not None:
            self._root.bind_all(
                f"<KeyPress-{key.lower()}>",
                lambda _event: self._set(command))
        return button

    def _set(self, command: str) -> None:
        self._command = command

    def _schedule_resize(self, event) -> None:
        """Debounce window-resize events so scaling stays responsive."""
        if self._resize_job is not None:
            self._root.after_cancel(self._resize_job)
        self._resize_job = self._root.after(
            30, lambda: self._render(event.width, event.height))

    def _render(self, width: int | None = None,
                height: int | None = None) -> None:
        """Fit the latest frame inside the window without distorting it."""
        if self._source_image is None:
            return
        width = self._label.winfo_width() if width is None else width
        height = self._label.winfo_height() if height is None else height
        if width <= 1 or height <= 1:
            display = self._source_image
        else:
            source_width, source_height = self._source_image.size
            scale = min(width / source_width, height / source_height)
            target = (max(1, int(round(source_width * scale))),
                      max(1, int(round(source_height * scale))))
            if target == self._source_image.size:
                display = self._source_image
            else:
                from PIL import Image

                display = self._source_image.resize(
                    target, resample=Image.Resampling.LANCZOS)
        from PIL import ImageTk

        self._photo = ImageTk.PhotoImage(display)
        self._label.configure(image=self._photo)
        self._resize_job = None

    def show(self, image_bgr: np.ndarray) -> str | None:
        from PIL import Image

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self._source_image = Image.fromarray(image_rgb)
        self._render()
        self._root.update_idletasks()
        self._root.update()
        command, self._command = self._command, None
        return command

    def close(self) -> None:
        try:
            if self._resize_job is not None:
                self._root.after_cancel(self._resize_job)
            self._root.destroy()
        except self._tk.TclError:
            pass
