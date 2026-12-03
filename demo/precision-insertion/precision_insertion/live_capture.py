"""Demo-local AutoDex camera adapters for precision session evidence.

The stock snapshot and FoundPose daemons perform actual capture, but their
orchestrators do not expose enough same-frame provenance for precision work.
A demo-local adapter must retain frame IDs and a camera-side provider must
bind each frame's decoded pixels to a commissioned acquisition timestamp.
Daemon publication ``ts`` and command-dispatch time are never substituted.
No robot commands are sent here.
"""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import math
from pathlib import Path
import re
import secrets
import time
from typing import Callable, Mapping

import cv2
import numpy as np

from .frame_provenance import (
    image_sha256, verify_frame_metadata, verify_frame_provenance,
)
from .prompt_contract import reject_incorrect_object_color
from .session_bootstrap import SocketCaptureInput
from .timing_profile import timed


AcquisitionProvider = Callable[[int], Mapping]
RequestIdFactory = Callable[[], int]
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class IncompleteBoardSnapshotError(ValueError):
    """A same-request board snapshot did not contain every required camera."""


@dataclass(frozen=True)
class BoardSnapshotInput:
    request_id: int
    images_bgr: dict[str, np.ndarray]
    frame_timestamps_s: dict[str, float]
    frame_timestamp_source: str
    frame_evidence: dict[str, dict]


@dataclass(frozen=True)
class KeyCaptureInput:
    """One per-trial key FoundPose request with bound source frames."""

    capture_id: str
    request_id: int
    prompt: str
    images_bgr: dict[str, np.ndarray]
    masks: dict[str, dict]
    poses: dict[str, dict]
    frame_timestamps_s: dict[str, float]
    frame_timestamp_source: str
    frame_evidence: dict[str, dict]
    capture_dir: Path


def _request_id(factory: RequestIdFactory) -> int:
    value = factory()
    if type(value) is not int or not 0 < value < 2**31:
        raise ValueError("capture request ID must be a positive int31")
    return value


def collect_board_snapshot(
    *, snapshot_orchestrator, calibrated_camera_ids: set[str],
    acquisition_metadata_for_request: AcquisitionProvider,
    timeout_s: float, request_id_factory: RequestIdFactory | None = None,
    verify_pixels: bool = True,
) -> BoardSnapshotInput:
    """Get the original/distorted ChArUco frames from stock AutoDex.

    The adapter must expose each JPEG's sensor frame ID. Camera-side evidence
    binds that ID and exposure time to the request. Board calibration uses the
    default decoded-pixel check; an independent VLM-only snapshot may skip
    that extra original-pixel hash because its saved undistorted pixels are
    verified by the raw capture writer. The stock orchestrator discards frame
    IDs; the demo adapter retains them.
    """
    if not calibrated_camera_ids or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("commissioned cameras and positive timeout required")
    if any(not isinstance(serial, str) or
           not _SAFE_ID.fullmatch(serial) for serial in calibrated_camera_ids):
        raise ValueError("unsafe calibrated camera ID")
    request_id = _request_id(request_id_factory or (
        lambda: secrets.randbelow(2**31 - 1) + 1))
    with timed("camera.board_snapshot_request", phase="camera", kind="network",
               camera_count=len(calibrated_camera_ids)):
        payload, timing = snapshot_orchestrator.snap(
            n_expected=len(calibrated_camera_ids), timeout_s=timeout_s,
            request_id=request_id, decode=True)
    if (not isinstance(timing, Mapping) or
            timing.get("request_id") != request_id):
        raise ValueError("board snapshot request ID mismatch")
    if not isinstance(payload, Mapping) or set(payload) != calibrated_camera_ids:
        raise IncompleteBoardSnapshotError(
            "board snapshot has missing or uncalibrated cameras")
    images = {}
    frame_ids = {}
    for serial, entry in payload.items():
        image = entry.get("image") if isinstance(entry, Mapping) else None
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
                image.ndim != 3 or image.shape[2] != 3):
            raise ValueError(f"board snapshot camera {serial} has no BGR frame")
        images[serial] = image
        frame_ids[serial] = entry.get("frame_id")
    with timed("camera.board_frame_provenance", phase="camera", kind="io",
               camera_count=len(images)):
        metadata = acquisition_metadata_for_request(request_id)
        if verify_pixels:
            evidence = verify_frame_provenance(
                metadata, request_id=request_id,
                images_bgr=images, frame_ids=frame_ids)
        else:
            evidence = verify_frame_metadata(
                metadata, request_id=request_id, frame_ids=frame_ids)
    times = {serial: row["timestamp_s"] for serial, row in evidence.items()}
    return BoardSnapshotInput(
        request_id, images, times, "camera_acquisition", evidence)


def _load_saved_frames(
    capture_dir: Path, camera_ids: set[str], timeout_s: float,
) -> dict[str, np.ndarray]:
    """Wait for the stock init daemon's asynchronous same-request PNG writes."""
    if not camera_ids:
        raise ValueError("FoundPose returned no camera payloads")
    from .raw_camera_capture import configured_capture_io_workers

    deadline = time.monotonic() + timeout_s
    def read_one(serial: str) -> np.ndarray:
        with timed("camera.saved_frame_read", phase="camera", kind="io",
                   camera_id=serial):
            image_file = capture_dir / "images" / f"{serial}.png"
            # A worker can start after the shared deadline if earlier NAS
            # reads stalled. Inspect its file once before declaring it absent.
            while True:
                try:
                    with image_file.open("rb") as stream:
                        stream.seek(-12, 2)
                        complete = (stream.read(12) ==
                                    b"\x00\x00\x00\x00IEND\xaeB`\x82")
                except (FileNotFoundError, OSError):
                    complete = False
                if complete:
                    image = cv2.imread(str(image_file), cv2.IMREAD_COLOR)
                    if image is not None and image.size:
                        return image
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.02)
        raise TimeoutError(
            "the original init daemon did not save all same-request socket frames: "
            + repr(serial))

    serials = sorted(camera_ids)
    workers = min(configured_capture_io_workers(), len(serials))
    if workers == 1:
        return {serial: read_one(serial) for serial in serials}
    with ThreadPoolExecutor(max_workers=workers,
                            thread_name_prefix="precision-frame") as pool:
        futures = [(serial, pool.submit(copy_context().run, read_one, serial))
                   for serial in serials]
        return {serial: future.result() for serial, future in futures}


def collect_socket_capture(
    *, init_orchestrator, socket_object: str, capture_id: str,
    socket_prompt: str, capture_root: Path,
    calibrated_camera_ids: set[str],
    acquisition_metadata_for_request: AcquisitionProvider,
    timeout_s: float, image_write_timeout_s: float = 5.0,
    request_id_factory: RequestIdFactory | None = None,
    pose_only: bool = False,
    mask_only: bool = False,
) -> SocketCaptureInput:
    """Collect same-request undistorted frames, SAM masks and FoundPose poses.

    The stock-compatible path reads the init daemon's same-request PNGs from
    shared storage. The ZeroDex adapter instead piggybacks lossless PNGs on
    each mask message and persists them locally; neither path combines a
    later snapshot with an earlier pose.
    """
    if pose_only and mask_only:
        raise ValueError("mask-only socket capture still needs its saved images")
    if getattr(init_orchestrator, "obj_name", None) != socket_object:
        raise ValueError("FoundPose is not initialized for the selected socket")
    if (not isinstance(socket_prompt, str) or not socket_prompt.strip() or
            socket_prompt == "object"):
        raise ValueError("a socket-specific SAM prompt is required")
    reject_incorrect_object_color(socket_prompt)
    if (not isinstance(capture_id, str) or
            not _SAFE_ID.fullmatch(capture_id)):
        raise ValueError("capture ID must be a simple path-safe identifier")
    if (not math.isfinite(timeout_s) or timeout_s <= 0 or
            not math.isfinite(image_write_timeout_s) or
            image_write_timeout_s <= 0):
        raise ValueError("positive capture and image-write timeouts required")
    if not calibrated_camera_ids:
        raise ValueError("commissioned cameras are required")
    if (set(getattr(init_orchestrator, "intrinsics_undist", {})) !=
            calibrated_camera_ids or
            set(getattr(init_orchestrator, "extrinsics", {})) !=
            calibrated_camera_ids):
        raise ValueError("FoundPose camera IDs differ from calibrated cameras")
    if any(not isinstance(serial, str) or
           not _SAFE_ID.fullmatch(serial) for serial in calibrated_camera_ids):
        raise ValueError("unsafe calibrated camera ID")
    root = Path(capture_root).expanduser()
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("capture root must be an existing absolute shared directory")
    request_id = _request_id(request_id_factory or (
        lambda: secrets.randbelow(2**31 - 1) + 1))
    capture_dir = root.resolve() / (
        f"{capture_id}_request_{request_id}")
    if capture_dir.exists():
        raise FileExistsError(f"socket capture path already exists: {capture_dir}")
    inline_frames = getattr(init_orchestrator, "inline_frames", False)
    run_info_extra = {}
    if mask_only:
        run_info_extra["skip_foundpose"] = True
    if inline_frames and not pose_only:
        run_info_extra["return_source_frames"] = True
    with timed(("camera.socket_mask_request" if mask_only else
                "camera.foundpose_request"), phase="camera", kind="network",
               capture_id=capture_id, object_name=socket_object,
               camera_count=len(calibrated_camera_ids)):
        masks, poses, timing = init_orchestrator.collect_payloads(
            prompt=socket_prompt, request_id=request_id,
            n_expected_serials=len(calibrated_camera_ids), timeout_s=timeout_s,
            save_capture_dir=(None if pose_only or inline_frames else str(capture_dir)),
            **({"run_info_extra": run_info_extra} if run_info_extra else {}))
    if (not isinstance(timing, Mapping) or
            timing.get("request_id") != request_id):
        raise ValueError("FoundPose request ID mismatch")
    if not isinstance(masks, Mapping) or not isinstance(poses, Mapping):
        raise ValueError("FoundPose did not return per-camera payloads")
    payload_ids = set(masks) | set(poses)
    if not payload_ids or payload_ids - calibrated_camera_ids:
        raise ValueError("FoundPose has no calibrated camera payloads")
    images = {}
    if not pose_only:
        if inline_frames:
            with timed("camera.inline_frame_receive", phase="camera", kind="network",
                       capture_id=capture_id, camera_count=len(payload_ids)):
                source_frames = init_orchestrator.take_source_frames(
                    request_id, payload_ids, image_write_timeout_s)
            image_dir = capture_dir / "images"
            image_dir.mkdir(parents=True)
            with timed("camera.inline_frame_local_write", phase="camera", kind="io",
                       capture_id=capture_id, camera_count=len(payload_ids)):
                for serial, source in source_frames.items():
                    (image_dir / f"{serial}.png").write_bytes(source["png"])
                    images[serial] = source["image"]
        else:
            with timed("camera.saved_frame_wait", phase="camera", kind="io",
                       capture_id=capture_id, camera_count=len(payload_ids)):
                images = _load_saved_frames(
                    capture_dir, payload_ids, image_write_timeout_s)
    frame_ids = {}
    with timed("camera.frame_binding_verify", phase="camera", kind="io",
               capture_id=capture_id, camera_count=len(payload_ids)):
        for serial in payload_ids:
            mask = masks.get(serial, {})
            pose = poses.get(serial, {})
            mask_fid = mask.get("frame_id")
            pose_fid = pose.get("frame_id")
            if mask_fid != pose_fid:
                raise ValueError(f"SAM/FoundPose frame ID mismatch for {serial}")
            if any(row.get("image_space") !=
                   "autodex_undistorted_full_frame" for row in (mask, pose)):
                raise ValueError(f"unexpected FoundPose image space: {serial}")
            if not pose_only:
                digest = image_sha256(images[serial])
                if any(row.get("image_sha256") != digest
                       for row in (mask, pose)):
                    raise ValueError(
                        f"SAM/FoundPose source pixels differ from saved frame: {serial}")
            frame_ids[serial] = mask_fid
        metadata = acquisition_metadata_for_request(request_id)
        if pose_only:
            evidence = verify_frame_metadata(
                metadata, request_id=request_id, frame_ids=frame_ids)
        else:
            evidence = verify_frame_provenance(
                metadata, request_id=request_id,
                images_bgr=images, frame_ids=frame_ids)
    times = {serial: row["timestamp_s"] for serial, row in evidence.items()}
    return SocketCaptureInput(
        capture_id, request_id, socket_prompt, images, dict(masks),
        dict(poses), times, "camera_acquisition", evidence)


def collect_key_capture(
    *, init_orchestrator, key_object: str, capture_id: str,
    key_prompt: str, capture_root: Path,
    calibrated_camera_ids: set[str],
    acquisition_metadata_for_request: AcquisitionProvider,
    timeout_s: float, image_write_timeout_s: float = 5.0,
    request_id_factory: RequestIdFactory | None = None,
    pose_only: bool = False,
) -> KeyCaptureInput:
    """Reuse the strict FoundPose capture boundary for a fresh trial key.

    The orchestrator must have been explicitly re-initialized for this key
    and its current v8 representation. This does not select or validate a
    multiview key pose; see ``key_perception.admit_key_capture``.
    """
    if getattr(init_orchestrator, "obj_name", None) != key_object:
        raise ValueError("FoundPose is not initialized for the selected key")
    if (not isinstance(key_prompt, str) or not key_prompt.strip() or
            key_prompt == "object"):
        raise ValueError("a key-specific SAM prompt is required")
    reject_incorrect_object_color(key_prompt)
    capture = collect_socket_capture(
        init_orchestrator=init_orchestrator, socket_object=key_object,
        capture_id=capture_id, socket_prompt=key_prompt,
        capture_root=capture_root,
        calibrated_camera_ids=calibrated_camera_ids,
        acquisition_metadata_for_request=acquisition_metadata_for_request,
        timeout_s=timeout_s, image_write_timeout_s=image_write_timeout_s,
        request_id_factory=request_id_factory, pose_only=pose_only)
    return KeyCaptureInput(
        capture.capture_id, capture.request_id, capture.prompt,
        dict(capture.images_bgr), dict(capture.masks), dict(capture.poses),
        dict(capture.frame_timestamps_s), capture.frame_timestamp_source,
        dict(capture.frame_evidence or {}),
        Path(capture_root).expanduser().resolve() /
        f"{capture_id}_request_{capture.request_id}")
