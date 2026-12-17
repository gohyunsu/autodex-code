"""Explicit, non-motion AutoDex camera-session startup from commissioned files.

Preflight loads every timing and CAD input before opening any network socket.
The capture path then reuses stock orchestrators plus demo-only provenance
adapters; it never connects to or commands Franka/Inspire.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import importlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Callable, Iterator

import numpy as np

from .assets import AssetPaths
from .camera_time import (
    AcquisitionTimeProvider, BoundedRequestTimeProvider,
    CameraTimeCalibration, RequestWindowRegistry,
)
from .camera_transport import (
    FrameIdentityRegistry, PrecisionInitOrchestrator,
    ProvenanceSnapshotAdapter, SnapshotMetadataTap,
)
from .config import TaskMode, select_mode
from .fixture_contract import validate_cylinder_socket_fixture
from .geometry import validate_se3
from .live_session_start import StartedPrecisionSession, start_precision_session
from .perception_evidence import SocketViewLimits
from .prompt_contract import reject_incorrect_object_color


_SCHEMA = "precision_insertion_live_session_launch_v1"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class SessionLaunch:
    mode: TaskMode
    shared_root: Path
    capture_root: Path
    evidence_dir: Path
    pc_list: tuple[str, ...]
    capture_ips: tuple[str, ...]
    camera_ids: set[str]
    intrinsics_full: dict
    extrinsics_full: dict
    image_hw: tuple[int, int]
    c2r: np.ndarray
    base_scene: dict
    camera_times: dict[str, CameraTimeCalibration]
    view_limits: SocketViewLimits
    socket_prompt: str
    socket_capture_count: int
    board_timeout_s: float
    socket_timeout_s: float
    image_write_timeout_s: float
    max_socket_translation_mm: float
    max_socket_angle_deg: float
    minimum_socket_refined_iou: float
    socket_perception_mode: str = "iou"
    board_id: str | None = "11"
    minimum_board_corners: int | None = 54
    board_capture_phase: str | None = "empty_before_socket"
    board_fit_camera_ids: tuple[str, ...] | None = None
    camera_time_mode: str = "calibrated_frame_id"
    camera_acquisition_mode: str = "acquire"
    init_frame_transport: str = "shared_png"
    execution_scope: str = "live"
    fixture_contract_validated: bool = False
    scene_mode: str = "charuco_board"
    table_surface_z_m: float | None = None
    table_surface_point_robot_m: np.ndarray | None = None
    table_surface_normal_robot: np.ndarray | None = None
    upright_cylinder_only: bool = True

    def readiness(self) -> dict:
        result = {
            "schema": "precision_insertion_live_session_readiness_v1",
            "mode": {"family": self.mode.family, "gap_mm": self.mode.gap_mm},
            "camera_ids": sorted(self.camera_ids),
            "camera_count": len(self.camera_ids),
            "camera_image_hw": list(self.image_hw),
            "capture_pcs": list(self.pc_list),
            "camera_time_calibration_ids": {
                serial: row.calibration_id
                for serial, row in sorted(self.camera_times.items())},
            "camera_time_mode": self.camera_time_mode,
            "camera_acquisition_mode": self.camera_acquisition_mode,
            "init_frame_transport": self.init_frame_transport,
            "execution_scope": self.execution_scope,
            "scene_mode": self.scene_mode,
            "table_surface_z_m": self.table_surface_z_m,
            "table_surface_point_robot_m": (
                self.table_surface_point_robot_m.tolist()
                if self.table_surface_point_robot_m is not None else None),
            "table_surface_normal_robot": (
                self.table_surface_normal_robot.tolist()
                if self.table_surface_normal_robot is not None else None),
            "minimum_socket_refined_iou": self.minimum_socket_refined_iou,
            "socket_perception_mode": self.socket_perception_mode,
            "socket_capture_count": self.socket_capture_count,
            "upright_cylinder_only": self.upright_cylinder_only,
            "scope": "file_preflight_not_live_camera_or_pose_accuracy",
            "robot_ready": False,
        }
        if self.scene_mode == "charuco_board":
            result.update(board_id=self.board_id,
                          minimum_board_corners=self.minimum_board_corners,
                          board_capture_phase=self.board_capture_phase,
                          board_fit_camera_ids=(list(self.board_fit_camera_ids)
                                                if self.board_fit_camera_ids else
                                                sorted(self.camera_ids)))
        return result


@dataclass(frozen=True)
class OpenSessionCameras:
    """Keep one provenance-bound camera transport alive across trial captures.

    The owner must hold ``open_session_cameras``' context open while using the
    init orchestrator or acquisition provider. Neither object commands a
    robot, and a returned ``StartedPrecisionSession`` is not motion approval.
    """

    launch: SessionLaunch
    snapshot_orchestrator: object
    init_orchestrator: object
    acquisition_metadata_for_request: Callable[[int], dict]

    def start(self, *, confirm_socket_placement: Callable[[], bool] | None = None,
              ) -> StartedPrecisionSession:
        """Capture ChArUco then the configured socket observations."""
        launch = self.launch
        return start_precision_session(
            mode=launch.mode, shared_root=launch.shared_root,
            snapshot_orchestrator=self.snapshot_orchestrator,
            init_orchestrator=self.init_orchestrator,
            acquisition_metadata_for_request=self.acquisition_metadata_for_request,
            capture_root=launch.capture_root, evidence_dir=launch.evidence_dir,
            calibrated_camera_ids=launch.camera_ids,
            intrinsics_full=launch.intrinsics_full,
            extrinsics_full=launch.extrinsics_full,
            image_hw=launch.image_hw, c2r=launch.c2r,
            base_scene=launch.base_scene, view_limits=launch.view_limits,
            socket_prompt=launch.socket_prompt,
            socket_capture_count=launch.socket_capture_count,
            board_timeout_s=launch.board_timeout_s,
            socket_timeout_s=launch.socket_timeout_s,
            image_write_timeout_s=launch.image_write_timeout_s,
            max_socket_translation_mm=launch.max_socket_translation_mm,
            max_socket_angle_deg=launch.max_socket_angle_deg,
            minimum_socket_refined_iou=launch.minimum_socket_refined_iou,
            socket_perception_mode=launch.socket_perception_mode,
            board_id=launch.board_id,
            minimum_board_corners=launch.minimum_board_corners,
            board_capture_phase=launch.board_capture_phase,
            board_fit_camera_ids=launch.board_fit_camera_ids,
            scene_mode=launch.scene_mode,
            table_surface_z_m=launch.table_surface_z_m,
            table_surface_point_robot_m=launch.table_surface_point_robot_m,
            table_surface_normal_robot=launch.table_surface_normal_robot,
            fixture_contract_validated=launch.fixture_contract_validated,
            confirm_socket_placement=confirm_socket_placement)

    def refresh_socket(
        self, *, capture_root: Path, evidence_dir: Path,
    ) -> StartedPrecisionSession:
        """Measure the fixed socket again on the already-open camera session.

        This reuses the exact launch calibration, camera transports and socket
        estimator.  The caller supplies new append-only directories so the
        previous attempt's calibration evidence is never overwritten.
        """
        capture = Path(capture_root).expanduser().resolve()
        evidence = Path(evidence_dir).expanduser().resolve()
        capture.mkdir(parents=True, exist_ok=False)
        refreshed = replace(
            self.launch, capture_root=capture, evidence_dir=evidence)
        return OpenSessionCameras(
            launch=refreshed,
            snapshot_orchestrator=self.snapshot_orchestrator,
            init_orchestrator=self.init_orchestrator,
            acquisition_metadata_for_request=(
                self.acquisition_metadata_for_request),
        ).start()


def _path(value, *, name: str, kind: str) -> Path:
    if not isinstance(value, str):
        raise ValueError(f"{name} needs an absolute {kind} path")
    source = Path(value).expanduser()
    if not source.is_absolute():
        raise ValueError(f"{name} needs an absolute {kind} path")
    path = source.resolve()
    if kind == "file" and not path.is_file():
        raise FileNotFoundError(f"{name} is missing: {path}")
    if kind == "directory" and not path.is_dir():
        raise FileNotFoundError(f"{name} is missing: {path}")
    return path


def _positive(value, *, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} needs a commissioned positive value")
    return float(value)


def _load_stock_camera_calibration(directory: Path, camera_ids: set[str]):
    """Load the same JSON fields and array shapes as stock run_auto._load_calib."""
    intr_raw = json.loads((directory / "intrinsics.json").read_text(
        encoding="utf-8"))
    extr_raw = json.loads((directory / "extrinsics.json").read_text(
        encoding="utf-8"))
    if (not isinstance(intr_raw, dict) or not isinstance(extr_raw, dict) or
            not camera_ids <= set(intr_raw) or not camera_ids <= set(extr_raw)):
        raise ValueError("active cameras are absent from stock camera calibration")
    intrinsics, extrinsics = {}, {}
    image_hw = None
    for serial in sorted(camera_ids):
        row = intr_raw[serial]
        shape = (row["height"], row["width"])
        if (any(type(value) is not int or value <= 0 for value in shape) or
                (image_hw is not None and image_hw != shape)):
            raise ValueError("active AutoDex cameras need one positive image shape")
        image_hw = shape
        original = np.asarray(row["original_intrinsics"], dtype=float).reshape(3, 3)
        undistorted = np.asarray(row["intrinsics_undistort"], dtype=float).reshape(3, 3)
        distortion = np.asarray(row["dist_params"], dtype=float).reshape(-1)
        if (not np.all(np.isfinite(original)) or
                not np.all(np.isfinite(undistorted)) or
                not np.all(np.isfinite(distortion))):
            raise ValueError("camera intrinsics contain nonfinite values")
        intrinsics[serial] = {
            "K_orig": original, "K_undist": undistorted,
            "dist_params": distortion, "height": shape[0], "width": shape[1],
        }
        flat = np.asarray(extr_raw[serial], dtype=float).reshape(-1)
        if flat.size == 12:
            extrinsic = np.vstack((flat.reshape(3, 4), [0, 0, 0, 1]))
        elif flat.size == 16:
            extrinsic = flat.reshape(4, 4)
        else:
            raise ValueError("camera extrinsic needs a 3x4 or 4x4 matrix")
        extrinsics[serial] = validate_se3(
            extrinsic, name=f"{serial} world-to-camera extrinsic")
    return intrinsics, extrinsics, image_hw


def load_session_launch(
    path: Path, *, evidence_dir_override: Path | None = None,
    allow_existing_evidence: bool = False,
) -> SessionLaunch:
    """Validate all static inputs without creating outputs or contacting cameras."""
    config_path = _path(str(path), name="launch config", kind="file")
    record = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("schema") != _SCHEMA:
        raise ValueError("unknown live session launch schema")
    mode_record = record.get("mode")
    if not isinstance(mode_record, dict):
        raise ValueError("launch config needs an explicit socket/key mode")
    mode = select_mode(mode_record["family"], mode_record["gap_mm"])
    scene_mode = record.get("scene_mode", "charuco_board")
    if scene_mode not in ("charuco_board", "board_free"):
        raise ValueError("unknown scene mode")
    table_surface_z_m = record.get("table_surface_z_m")
    table_surface_point_robot_m = None
    table_surface_normal_robot = None
    if scene_mode == "board_free":
        if (type(table_surface_z_m) not in (int, float) or
                not math.isfinite(table_surface_z_m)):
            raise ValueError("board-free scene needs an explicit table_surface_z_m")
        table_surface_z_m = float(table_surface_z_m)
        table_surface_point_robot_m = np.asarray(record.get(
            "table_surface_point_robot_m",
            [0.0, 0.0, table_surface_z_m]), dtype=float)
        table_surface_normal_robot = np.asarray(record.get(
            "table_surface_normal_robot", [0.0, 0.0, 1.0]), dtype=float)
        if (table_surface_point_robot_m.shape != (3,) or
                table_surface_normal_robot.shape != (3,) or
                not np.all(np.isfinite(table_surface_point_robot_m)) or
                not np.all(np.isfinite(table_surface_normal_robot)) or
                np.linalg.norm(table_surface_normal_robot) < 1e-9):
            raise ValueError("board-free scene needs a finite measured table plane")
        table_surface_normal_robot /= np.linalg.norm(
            table_surface_normal_robot)
        if table_surface_normal_robot[2] < 0:
            table_surface_normal_robot = -table_surface_normal_robot
    elif table_surface_z_m is not None:
        raise ValueError("ChArUco mode measures its own table surface")
    board_id = (record.get("board_id", "11") if scene_mode == "charuco_board"
                else None)
    if scene_mode == "charuco_board" and board_id not in ("9", "11"):
        raise ValueError("launch board_id must be 9 or 11")
    minimum_board_corners = (record.get("minimum_board_corners", 54)
                             if scene_mode == "charuco_board" else None)
    if (scene_mode == "charuco_board" and (type(minimum_board_corners) is not int or
            not 36 <= minimum_board_corners <= 54 or
            (board_id == "11" and minimum_board_corners != 54))):
        raise ValueError("launch minimum_board_corners is invalid")
    board_capture_phase = (record.get("board_capture_phase", "empty_before_socket")
                           if scene_mode == "charuco_board" else None)
    execution_scope = record.get("execution_scope", "live")
    if execution_scope not in ("live", "static_preflight_only"):
        raise ValueError("unknown launch execution_scope")
    if scene_mode == "charuco_board" and (board_capture_phase == "empty_before_socket" and
            minimum_board_corners != 54 or
            board_capture_phase == "socket_present_partial" and
            (board_id != "9" or minimum_board_corners == 54) or
            board_capture_phase not in
            ("empty_before_socket", "socket_present_partial")):
        raise ValueError("launch board_capture_phase conflicts with board/corner contract")
    root = _path(record.get("shared_root"), name="shared_root", kind="directory")
    capture_root = _path(record.get("capture_root"), name="capture_root",
                         kind="directory")
    evidence = _path((str(evidence_dir_override)
                      if evidence_dir_override is not None else
                      record.get("evidence_dir")), name="evidence_dir",
                     kind="new directory")
    if evidence.exists() and not allow_existing_evidence:
        raise FileExistsError(f"session evidence already exists: {evidence}")
    if not evidence.parent.is_dir():
        raise FileNotFoundError("session evidence parent directory is missing")
    pcs = record.get("pc_list")
    ips = record.get("capture_ips")
    cameras = record.get("camera_ids")
    if (not isinstance(pcs, list) or not isinstance(ips, list) or
            not isinstance(cameras, list) or not pcs or len(pcs) != len(ips) or
            len(set(pcs)) != len(pcs) or len(set(ips)) != len(ips) or
            len(set(cameras)) != len(cameras) or len(cameras) < 2 or
            not all(isinstance(v, str) and v.strip()
                    for v in pcs + ips + cameras)):
        raise ValueError("launch needs unique capture PCs/IPs and camera IDs")
    if any(_SAFE_ID.fullmatch(value) is None for value in pcs + cameras):
        raise ValueError("capture PC and camera IDs must be path-safe")
    try:
        for address in ips:
            ipaddress.ip_address(address)
    except ValueError as exc:
        raise ValueError("capture PCs need literal IP addresses") from exc
    camera_ids = set(cameras)
    board_fit_ids = record.get("board_fit_camera_ids")
    if board_fit_ids is not None:
        if (not isinstance(board_fit_ids, list) or len(board_fit_ids) < 2 or
                len(set(board_fit_ids)) != len(board_fit_ids) or
                not set(board_fit_ids) <= camera_ids):
            raise ValueError("board_fit_camera_ids must name active cameras")
        board_fit_ids = tuple(board_fit_ids)
    calib_dir = _path(record.get("calib_dir"), name="calib_dir",
                      kind="directory")
    intrinsics, extrinsics, image_hw = _load_stock_camera_calibration(
        calib_dir, camera_ids)
    time_mode = record.get("camera_time_mode", "calibrated_frame_id")
    acquisition_mode = record.get("camera_acquisition_mode", "acquire")
    if acquisition_mode not in ("acquire", "stream"):
        raise ValueError("unknown camera acquisition mode")
    init_frame_transport = record.get("init_frame_transport", "shared_png")
    if init_frame_transport not in ("shared_png", "inline_png"):
        raise ValueError("unknown init frame transport")
    timing_paths = record.get("camera_time_calibrations")
    if time_mode == "calibrated_frame_id":
        if not isinstance(timing_paths, dict) or set(timing_paths) != camera_ids:
            raise ValueError("every active camera needs its own time calibration")
        camera_times = {serial: CameraTimeCalibration.load(
            _path(timing_paths[serial], name=f"{serial} time calibration", kind="file"))
            for serial in camera_ids}
        if (any(row.camera_serial != serial or row.valid_until_utc_s <= time.time()
                for serial, row in camera_times.items()) or
                len({row.calibration_id for row in camera_times.values()}) !=
                len(camera_times)):
            raise ValueError("camera-time calibration IDs, serials or expiry are invalid")
    elif time_mode == "bounded_request_interval":
        if timing_paths is not None:
            raise ValueError("bounded request timing must not claim camera calibration")
        camera_times = {}
    else:
        raise ValueError("unknown camera-time mode")
    c2r = validate_se3(np.load(_path(record.get("c2r_npy"), name="C2R",
                                     kind="file"), allow_pickle=False),
                       name="saved Franka C2R")
    base_scene = json.loads(_path(record.get("base_scene_json"),
                                  name="base scene", kind="file").read_text(
                                      encoding="utf-8"))
    if (not isinstance(base_scene, dict) or
            not isinstance(base_scene.get("mesh"), dict) or
            not isinstance(base_scene.get("cuboid"), dict) or
            "target" in base_scene["mesh"]):
        raise ValueError("base scene must be a fixed cuRobo world without a key target")
    view_data = record.get("view_limits")
    if not isinstance(view_data, dict):
        raise ValueError("socket view limits are required")
    limits = SocketViewLimits(**view_data)
    limits.validate()
    if len(camera_ids) < limits.minimum_accepted_views:
        raise ValueError("too few active cameras for the view gate")
    paths = AssetPaths(root, mode)
    socket_perception_mode = record.get("socket_perception_mode", "iou")
    required = [("socket raw mesh", paths.raw_mesh(mode.socket_object)),
                ("socket collision mesh", paths.socket_collision_mesh)]
    body_modes = {"board_constrained_body", "table_constrained_body"}
    if socket_perception_mode not in body_modes:
        required.append(("socket FoundPose representation",
                         paths.foundpose_repre(mode.socket_object)))
    for name, asset in required:
        if not asset.is_file():
            raise FileNotFoundError(f"{name} is missing: {asset}")
    if mode.family == "cylinder":
        validate_cylinder_socket_fixture(shared_root=root, mode=mode)
    count = record.get("socket_capture_count")
    prompt = record.get("socket_prompt")
    if (type(count) is not int or count < 1 or
            not isinstance(prompt, str) or not prompt.strip() or
            prompt.strip() == "object"):
        raise ValueError("socket needs a capture and a specific SAM prompt")
    reject_incorrect_object_color(prompt)
    if socket_perception_mode not in ("iou", "ignore_sil_loss",
                                      "board_constrained_body",
                                      "table_constrained_body"):
        raise ValueError("unknown socket perception mode")
    if scene_mode == "board_free" and socket_perception_mode == "board_constrained_body":
        raise ValueError("board-free scene needs table-constrained or FoundPose socket perception")
    if scene_mode == "charuco_board" and socket_perception_mode == "table_constrained_body":
        raise ValueError("ChArUco scene needs board-constrained or FoundPose socket perception")
    if socket_perception_mode in body_modes and mode.family != "cylinder":
        raise ValueError(
            "support-constrained body fit is only for the fixed cylinder socket")
    values = {name: _positive(record.get(name), name=name) for name in (
        "board_timeout_s", "socket_timeout_s", "image_write_timeout_s",
        "max_socket_translation_mm", "max_socket_angle_deg")}
    score_limit = record.get("minimum_socket_refined_iou")
    if (type(score_limit) not in (int, float) or
            not math.isfinite(score_limit) or
            not 0 <= score_limit <= 1 or
            (score_limit == 0 and socket_perception_mode == "iou")):
        raise ValueError(
            "socket IoU limit must be in (0,1] when the IoU gate is active")
    values["minimum_socket_refined_iou"] = float(score_limit)
    upright_cylinder_only = record.get("upright_cylinder_only", True)
    if type(upright_cylinder_only) is not bool:
        raise ValueError("upright_cylinder_only must be a boolean")
    return SessionLaunch(
        mode, root, capture_root, evidence, tuple(pcs), tuple(ips), camera_ids,
        intrinsics, extrinsics, image_hw, c2r, base_scene, camera_times,
        limits, prompt, count, **values, board_id=board_id,
        socket_perception_mode=socket_perception_mode,
        minimum_board_corners=minimum_board_corners,
        board_capture_phase=board_capture_phase,
        board_fit_camera_ids=board_fit_ids,
        scene_mode=scene_mode, table_surface_z_m=table_surface_z_m,
        table_surface_point_robot_m=table_surface_point_robot_m,
        table_surface_normal_robot=table_surface_normal_robot,
        camera_time_mode=time_mode, execution_scope=execution_scope,
        camera_acquisition_mode=acquisition_mode,
        init_frame_transport=init_frame_transport,
        upright_cylinder_only=upright_cylinder_only,
        fixture_contract_validated=mode.family == "cylinder")


def register_profile_charuco_board(launch: SessionLaunch) -> None:
    """Register this profile's board in-process for live or saved images."""
    if launch.board_id != "9":
        return
    board_config = launch.capture_root / "charuco_board9.json"
    if not board_config.is_file():
        return
    # The local ParaDex system/current may describe the old 20-camera rig.
    # Never change shared ParaDex configuration for this capture4 board.
    from paradex.image import aruco as paradex_aruco

    info = json.loads(board_config.read_text(encoding="utf-8"))
    paradex_aruco.check_boardinfo_valid({"9": info})
    paradex_aruco.boardinfo_dict["9"] = info
    paradex_aruco._charuco_board_cache.pop("9", None)
    paradex_aruco._charuco_detector_cache.pop("9", None)
    paradex_aruco.get_charuco_detector()


@contextmanager
def open_session_cameras(
    launch: SessionLaunch,
    *, init_ports: tuple[int, int, int] | None = None,
    init_daemon_ips: tuple[str, ...] | None = None,
    init_command_timeout_ms: int = 5000,
    init_command_retries: int = 2,
) -> Iterator[OpenSessionCameras]:
    """Own AutoDex camera connections until the caller leaves the context.

    A long-running trial process can call ``cameras.start()`` and then reuse
    ``cameras.init_orchestrator`` and
    ``cameras.acquisition_metadata_for_request`` for each fresh key capture.
    All connections close on normal exit or any exception.
    """
    if not isinstance(launch, SessionLaunch):
        raise TypeError("camera session needs a validated launch")
    if launch.execution_scope not in {"live", "camera_only_diagnostic"}:
        raise PermissionError("static preflight launch cannot open cameras")
    register_profile_charuco_board(launch)
    if init_ports is not None and (
            not isinstance(init_ports, tuple) or len(init_ports) != 3 or
            any(type(port) is not int or not 0 < port < 65536
                for port in init_ports) or len(set(init_ports)) != 3):
        raise ValueError("init ports need three distinct TCP port numbers")
    if type(init_command_timeout_ms) is not int or init_command_timeout_ms < 1:
        raise ValueError("init command timeout must be a positive integer")
    if type(init_command_retries) is not int or init_command_retries < 1:
        raise ValueError("init command retries must be a positive integer")
    from autodex.perception.init_orchestrator import InitOrchestrator
    from autodex.perception.snapshot_orchestrator import SnapshotOrchestrator

    registry = FrameIdentityRegistry()
    # Even calibrated frame-ID times must agree with the live request that
    # produced their pixels. ParaDex may reuse frame IDs after stream restart.
    windows = RequestWindowRegistry()
    with ExitStack() as stack:
        # Stock orchestrators accept capture IPs for their PUB subscribers,
        # but their CommandSender independently reads ParaDex system/current.
        # The ZeroDex profile must route the REQ side to the same capture PC.
        sender_module = importlib.import_module(
            "paradex.io.capture_pc.command_sender")
        original_get_pc_ip = sender_module.get_pc_ip
        capture_addresses = dict(zip(launch.pc_list, launch.capture_ips))
        sender_module.get_pc_ip = lambda pc: (
            capture_addresses[pc] if pc in capture_addresses
            else original_get_pc_ip(pc))
        try:
            stock_snapshot = SnapshotOrchestrator(
                list(launch.pc_list), list(launch.capture_ips))
            stack.callback(stock_snapshot.close)
            tap = SnapshotMetadataTap(list(launch.capture_ips))
            stack.callback(tap.close)
            board = ProvenanceSnapshotAdapter(
                stock_snapshot, tap.buffer, registry, request_windows=windows)
        finally:
            sender_module.get_pc_ip = original_get_pc_ip
        init_ips_raw = os.environ.get("PRECISION_INIT_DAEMON_IPS")
        init_ips = (
            tuple(init_daemon_ips) if init_daemon_ips is not None else
            tuple(part.strip() for part in init_ips_raw.split(","))
            if init_ips_raw else launch.capture_ips)
        if len(init_ips) != len(launch.pc_list):
            raise ValueError(
                "PRECISION_INIT_DAEMON_IPS must have one IP per capture PC")
        for address in init_ips:
            ipaddress.ip_address(address)
        init_addresses = dict(zip(launch.pc_list, init_ips))
        sender_module.get_pc_ip = lambda pc: (
            init_addresses[pc] if pc in init_addresses
            else original_get_pc_ip(pc))
        try:
            init_kwargs = ({} if init_ports is None else dict(
                zip(("port_mask", "port_pose", "port_cmd"), init_ports)))
            # A healthy receiver acknowledges before FoundPose work. Do not
            # wait for stock CommandSender's 60 s x 3 retry default.
            stock_init = InitOrchestrator(
                list(launch.pc_list), list(init_ips),
                command_timeout_ms=init_command_timeout_ms,
                command_retries=init_command_retries, **init_kwargs)
        finally:
            sender_module.get_pc_ip = original_get_pc_ip
        stack.callback(stock_init.close)
        init = PrecisionInitOrchestrator(
            stock_init, registry, request_windows=windows,
            inline_frames=launch.init_frame_transport == "inline_png")
        provider = (BoundedRequestTimeProvider(registry, windows)
                    if launch.camera_time_mode == "bounded_request_interval" else
                    AcquisitionTimeProvider(
                        registry, launch.camera_times, request_windows=windows))
        yield OpenSessionCameras(launch, board, init, provider)


def capture_session(
    launch: SessionLaunch, *, init_ports: tuple[int, int, int] | None = None,
) -> StartedPrecisionSession:
    """One-shot board/socket CLI capture; explicitly no robot connection."""
    if launch.execution_scope != "live":
        raise PermissionError("static preflight launch cannot capture cameras")
    def confirm_socket_placement() -> bool:
        try:
            response = input(
                "Empty board accepted. Place the fixed white socket on the board, "
                "then press Enter (q to cancel): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return response == ""

    from .camera_stream import open_autodex_camera_stream

    with open_autodex_camera_stream(
            launch.pc_list, capture_ips=launch.capture_ips,
            name="precision_insertion_camera_only",
            acquisition_mode=launch.camera_acquisition_mode):
        with open_session_cameras(launch, init_ports=init_ports) as cameras:
            return cameras.start(confirm_socket_placement=confirm_socket_placement)
