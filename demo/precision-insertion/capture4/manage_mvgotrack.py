#!/usr/bin/env python3
"""Manage an isolated capture4 MV-GoTrack process for precision insertion."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


ROOT = Path(os.environ.get(
    "PRECISION_MVGOTRACK_ROOT",
    "/home/capture4/precision_insertion_mvgotrack"))
PYTHON = Path(os.environ.get(
    "PRECISION_MVGOTRACK_PYTHON",
    "/home/capture4/anaconda3/envs/gotrack_cu128/bin/python"))
SOURCE = ROOT / "MV-GoTrack"
STATE = ROOT / "state"
CAMERAS = ("26053248", "25322639", "25305462", "25322642")
ACTIVE_TRACKER = "tracker.active.json"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_cameras(values) -> tuple[str, ...]:
    cameras = tuple(values or CAMERAS)
    if not cameras or len(set(cameras)) != len(cameras):
        raise ValueError("tracker cameras must be a nonempty unique list")
    unknown = sorted(set(cameras) - set(CAMERAS))
    if unknown:
        raise ValueError(f"uncommissioned tracker cameras: {unknown}")
    return cameras


def _argument_cameras(args) -> tuple[str, ...]:
    return _normalize_cameras(getattr(args, "cameras", CAMERAS))


def _camera_subset_sha256(path: Path, camera_ids=CAMERAS) -> str:
    camera_ids = _normalize_cameras(camera_ids)
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"camera calibration is not a mapping: {path}")
    missing = [camera for camera in camera_ids if camera not in values]
    if missing:
        raise ValueError(f"camera calibration lacks {missing}: {path}")
    payload = json.dumps(
        {camera: values[camera] for camera in camera_ids},
        sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def calibration_identity(cam_param: Path | None = None,
                         camera_ids=CAMERAS) -> str:
    """Identify the exact camera world used by tracker input and output."""
    camera_ids = _normalize_cameras(camera_ids)
    root = ROOT / "cam_param" if cam_param is None else Path(cam_param)
    intrinsic = _camera_subset_sha256(root / "intrinsics.json", camera_ids)
    extrinsic = _camera_subset_sha256(root / "extrinsics.json", camera_ids)
    cameras = ",".join(camera_ids)
    return f"precision_calib_v1:{cameras}:{intrinsic}:{extrinsic}"


def _pid(name: str) -> int | None:
    path = STATE / f"{name}.pid"
    if not path.is_file():
        return None
    value = int(path.read_text().strip())
    try:
        os.kill(value, 0)
    except ProcessLookupError:
        path.unlink(missing_ok=True)
        return None
    return value


def _spawn(name: str, command: list[str]) -> int:
    STATE.mkdir(parents=True, exist_ok=True)
    log = (STATE / f"{name}.log").open("ab", buffering=0)
    environment = dict(os.environ)
    environment["MVGOTRACK_ANY_GPU"] = "1"
    # The isolated capture4 deployment owns its only physical CUDA device.
    # Expose that GPU as logical cuda:0 instead of inheriting MV-GoTrack's
    # original two-GPU workstation assignment (physical GPU 1).
    environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    environment["CUDA_VISIBLE_DEVICES"] = "0"
    environment["EGL_DEVICE_ID"] = "0"
    # Match MV-GoTrack's commissioned launch wrappers.  These vendored
    # modules are part of the checkout, not pip packages, and must remain on
    # PYTHONPATH when the experiment manager starts live_tracker.py directly.
    import_roots = (
        SOURCE,
        SOURCE / "external" / "bop_toolkit",
        SOURCE / "external" / "dinov2",
    )
    inherited = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(
        [*(str(path) for path in import_roots),
         *([inherited] if inherited else [])])
    process = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=log,
        stderr=subprocess.STDOUT, start_new_session=True, env=environment)
    (STATE / f"{name}.pid").write_text(f"{process.pid}\n")
    return process.pid


def _stop(name: str) -> None:
    pid = _pid(name)
    if pid is None:
        if name == "tracker":
            (STATE / ACTIVE_TRACKER).unlink(missing_ok=True)
        return
    os.killpg(pid, signal.SIGTERM)
    for _ in range(50):
        if _pid(name) is None:
            break
        time.sleep(.1)
    else:
        os.killpg(pid, signal.SIGKILL)
    (STATE / f"{name}.pid").unlink(missing_ok=True)
    if name == "tracker":
        (STATE / ACTIVE_TRACKER).unlink(missing_ok=True)


def _active_tracker() -> dict | None:
    path = STATE / ACTIVE_TRACKER
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(row, dict):
        return None
    if row.get("mode", "single") == "single":
        required = {"object", "mesh", "mesh_sha256"}
        return row if required <= row.keys() else None
    return row if row.get("mode") == "multi" and isinstance(
        row.get("objects"), list) else None


def _write_active_tracker(args) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    record = {
        "mode": "single",
        "object": args.object,
        "mesh": str(Path(args.mesh).resolve()),
        "mesh_sha256": _file_sha256(args.mesh),
        "session": str(Path(args.session).resolve()),
        "camera_ids": list(_argument_cameras(args)),
        "started_at_s": time.time(),
    }
    path = STATE / ACTIVE_TRACKER
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    temporary.replace(path)


def _multi_specs(objects_path: Path) -> list[dict]:
    value = json.loads(Path(objects_path).resolve().read_text(encoding="utf-8"))
    objects = value.get("objects") if isinstance(value, dict) else None
    if not isinstance(objects, list) or not objects:
        raise ValueError("multi-object spec has no objects")
    result = []
    for item in objects:
        if (not isinstance(item, dict) or
                not isinstance(item.get("name"), str) or
                not item["name"]):
            raise ValueError("multi-object entry lacks a name")
        mesh = Path(item.get("mesh", "")).resolve()
        pose = Path(item.get("init_pose", "")).resolve()
        if not mesh.is_file() or not pose.is_file():
            raise FileNotFoundError(
                f"multi-object files missing for {item['name']}")
        result.append({
            "name": item["name"],
            "mesh": str(mesh),
            "mesh_sha256": _file_sha256(mesh),
            "init_pose": str(pose),
        })
    if len({item["name"] for item in result}) != len(result):
        raise ValueError("multi-object names must be unique")
    return result


def _write_active_multi(args, objects: list[dict]) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    record = {
        "mode": "multi",
        "objects": objects,
        "session": str(Path(args.session).resolve()),
        "camera_ids": list(_argument_cameras(args)),
        "started_at_s": time.time(),
    }
    path = STATE / ACTIVE_TRACKER
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    temporary.replace(path)


def _same_multi_geometry(active: dict | None, objects: list[dict],
                         camera_ids) -> bool:
    if active is None or active.get("mode") != "multi":
        return False
    if tuple(active.get("camera_ids", CAMERAS)) != _normalize_cameras(camera_ids):
        return False
    prior = active.get("objects")
    if not isinstance(prior, list) or len(prior) != len(objects):
        return False
    return all(
        before.get("name") == after["name"] and
        before.get("mesh_sha256") == after["mesh_sha256"]
        for before, after in zip(prior, objects))


def _reinitialize_multi(objects: list[dict]) -> None:
    for item in objects:
        result = subprocess.run([
            str(PYTHON), str(SOURCE / "deploy/live_tracker.py"),
            "--reinit", item["init_pose"],
            "--control-file", str(STATE / "tracker.control.json"),
            "--object", item["name"],
        ], check=True, text=True, capture_output=True)
        print(result.stdout.strip(), flush=True)



def _reinit_mesh(args) -> Path | None:
    """Return the active mesh when a new session carries identical geometry."""
    active = _active_tracker()
    if (active is None or active.get("mode", "single") != "single" or
            active["object"] != args.object or
            active["mesh_sha256"] != _file_sha256(args.mesh) or
            tuple(active.get("camera_ids", CAMERAS)) !=
            _argument_cameras(args)):
        return None
    path = Path(active["mesh"])
    return path if path.is_file() else None


def _ensure_stream() -> None:
    if os.environ.get("PRECISION_MVGOTRACK_MANAGE_STREAM", "1") != "1":
        return
    if _pid("stream") is None:
        _spawn("stream", [
            str(PYTHON), str(ROOT / "mvgotrack_stream.py"),
            "--cameras", *CAMERAS, "--port", "5484",
            "--bind", os.environ.get(
                "PRECISION_MVGOTRACK_STREAM_BIND", "127.0.0.1")])


def _tracker_command(args) -> list[str]:
    cameras = _argument_cameras(args)
    endpoint = args.endpoint.replace("147.46.219.136", "0.0.0.0")
    command = [
        str(PYTHON), str(SOURCE / "deploy/live_tracker.py"),
        "--source", "stream", "--endpoint", endpoint,
        "--mesh", str(args.mesh), "--object", args.object,
        "--init-pose", str(args.init_pose),
        "--cameras", *cameras,
        "--cam-param", str(ROOT / "cam_param"),
        "--calib-session", calibration_identity(camera_ids=cameras),
        "--pc-json", str(ROOT / "pc.json"),
        "--control-file", str(STATE / "tracker.control.json"),
        "--output", str(Path(args.session) / "tracker_output"),
        "--engine", "auto", "--min-score", "0",
        "--max-workspace-m", "0", "--max-jump-m", "0",
    ]
    if os.environ.get("PRECISION_MVGOTRACK_NO_PREFETCH", "0") == "1":
        command.append("--no-prefetch")
    return command


def _multi_tracker_command(args) -> list[str]:
    cameras = _argument_cameras(args)
    endpoint = args.endpoint.replace("147.46.219.136", "0.0.0.0")
    command = [
        str(PYTHON), str(SOURCE / "deploy/live_tracker.py"),
        "--source", "stream", "--endpoint", endpoint,
        "--objects", str(args.objects),
        "--cameras", *cameras,
        "--cam-param", str(ROOT / "cam_param"),
        "--calib-session", calibration_identity(camera_ids=cameras),
        "--pc-json", str(ROOT / "pc.json"),
        "--control-file", str(STATE / "tracker.control.json"),
        "--output", str(Path(args.session) / "tracker_output"),
        "--engine", "off", "--min-score", "0",
        "--max-workspace-m", "0", "--max-jump-m", "0",
    ]
    if os.environ.get("PRECISION_MVGOTRACK_NO_PREFETCH", "0") == "1":
        command.append("--no-prefetch")
    return command


def start_multi(args) -> None:
    _ensure_stream()
    objects = _multi_specs(args.objects)
    active = _active_tracker()
    if (_pid("tracker") is not None and
            _same_multi_geometry(active, objects, _argument_cameras(args))):
        _reinitialize_multi(objects)
        _write_active_multi(args, objects)
        return
    if _pid("tracker") is not None:
        _stop("tracker")
    _spawn("tracker", _multi_tracker_command(args))
    _write_active_multi(args, objects)


def start_or_reinit(args) -> None:
    _ensure_stream()
    if _pid("tracker") is not None:
        mesh = _reinit_mesh(args)
        if mesh is not None:
            subprocess.run([
                str(PYTHON), str(SOURCE / "deploy/live_tracker.py"),
                "--reinit", str(args.init_pose),
                "--control-file", str(STATE / "tracker.control.json"),
                "--object", args.object, "--mesh", str(mesh),
            ], check=True)
            return
        # A different object/geometry (or a legacy tracker without provenance)
        # cannot be reinitialized in place. Restart this experiment-owned
        # process; shared capture4 camera services remain untouched.
        _stop("tracker")
    _spawn("tracker", _tracker_command(args))
    _write_active_tracker(args)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("start-or-reinit")
    start.add_argument("--session", type=Path, required=True)
    start.add_argument("--object", required=True)
    start.add_argument("--mesh", type=Path, required=True)
    start.add_argument("--init-pose", type=Path, required=True)
    start.add_argument("--endpoint", required=True)
    start.add_argument("--cameras", nargs="+", default=CAMERAS)
    multi = sub.add_parser("start-multi")
    multi.add_argument("--session", type=Path, required=True)
    multi.add_argument("--objects", type=Path, required=True)
    multi.add_argument("--endpoint", required=True)
    multi.add_argument("--cameras", nargs="+", default=CAMERAS)
    sub.add_parser("start-stream")
    sub.add_parser("stop")
    sub.add_parser("status")
    args = parser.parse_args()
    if args.action == "start-or-reinit":
        start_or_reinit(args)
    elif args.action == "start-multi":
        start_multi(args)
    elif args.action == "start-stream":
        _ensure_stream()
    elif args.action == "stop":
        _stop("tracker")
        _stop("stream")
    else:
        print(json.dumps({"tracker_pid": _pid("tracker"),
                          "stream_pid": _pid("stream")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
