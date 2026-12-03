#!/usr/bin/env python3
"""Deploy and manage the calibration-only camera stack on ``capturenew``.

The service exposes camera ``25305465`` through the same stock ParaDex camera
and snapshot ports used by the capture4 rig.  It deliberately does not start
SAM, FoundPose, or any robot process.  The normal four-camera runtime remains
owned by :mod:`manage_zerodex_capture4_services`.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import time


HOST = os.environ.get(
    "PRECISION_CAPTURENEW_SSH_HOST", "capturenew@147.46.15.147")
SSH_PORT = os.environ.get("PRECISION_CAPTURENEW_SSH_PORT", "77")
REMOTE_HOME = Path(os.environ.get(
    "PRECISION_CAPTURENEW_HOME", "/home/capturenew"))
REMOTE = Path(os.environ.get(
    "PRECISION_CAPTURENEW_ADAPTER_DIR",
    str(REMOTE_HOME / "precision_insertion_calibration_20261103")))
PARADEX_ROOT = Path(os.environ.get(
    "PRECISION_CAPTURENEW_PARADEX_ROOT", str(REMOTE_HOME / "paradex")))
PYTHON = Path(os.environ.get(
    "PRECISION_CAPTURENEW_PYTHON",
    str(REMOTE_HOME / "miniconda3/envs/flir_env/bin/python")))
ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "src/execution/__init__.py",
    "src/execution/daemon/__init__.py",
    "src/execution/daemon/snapshot_daemon.py",
    "demo/precision-insertion/capture4_exposure_daemon.py",
)
PORTS = {"camera": 5480, "snapshot": 6894}
READY_PORTS = frozenset((5009, 5480, 5481, 5482, 6894))
TUNNEL_IP = os.environ.get(
    "PRECISION_CAPTURENEW_TUNNEL_IP", "127.30.1.2")
TUNNEL_PID = Path(os.environ.get(
    "PRECISION_CAPTURENEW_TUNNEL_PID",
    "/tmp/precision_capturenew_calibration_tunnel.pid"))
_PORT_RE = re.compile(r":(\d+)$")


def _ssh(script: str) -> None:
    subprocess.run(
        ["ssh", "-p", SSH_PORT, "-o", "BatchMode=yes", HOST,
         "bash -lc " + shlex.quote(script)],
        check=True,
    )


def _listening_ports() -> set[int]:
    result = subprocess.run(
        ["ssh", "-p", SSH_PORT, "-o", "BatchMode=yes", HOST,
         "bash -lc " + shlex.quote("ss -lntH")],
        check=True, capture_output=True, text=True,
    )
    ports = set()
    for line in result.stdout.splitlines():
        columns = line.split()
        if len(columns) < 4:
            continue
        match = _PORT_RE.search(columns[3])
        if match:
            ports.add(int(match.group(1)))
    return ports


def deploy() -> None:
    _ssh(f"mkdir -p {shlex.quote(str(REMOTE))}")
    subprocess.run(
        ["rsync", "-a", "--checksum", "-e",
         f"ssh -p {SSH_PORT} -o BatchMode=yes", "--relative",
         *("./" + item for item in FILES), f"{HOST}:{REMOTE}/"],
        cwd=ROOT, check=True,
    )


def _command(kind: str, *, exposure_us: float | None = None) -> str:
    pythonpath = ":".join((
        str(REMOTE / "demo/precision-insertion"),
        str(REMOTE), str(PARADEX_ROOT)))
    if kind == "camera":
        setting = ("" if exposure_us is None else
                   f"PRECISION_CAPTURE_EXPOSURE_US={exposure_us:g} ")
        return (
            f"cd {PARADEX_ROOT} && exec env PYTHONPATH={PARADEX_ROOT} "
            f"PRECISION_CAPTURE4_VISIBLE_CAMERA_STATE="
            f"/tmp/precision_capturenew_visible_cameras {setting}"
            f"{PYTHON} {REMOTE}/demo/precision-insertion/"
            "capture4_exposure_daemon.py")
    if kind == "snapshot":
        return (
            f"exec env PYTHONPATH={pythonpath} {PYTHON} "
            f"{REMOTE}/src/execution/daemon/snapshot_daemon.py")
    raise ValueError(f"unknown service kind: {kind}")


def start(*, exposure_us: float | None = None) -> None:
    if exposure_us is not None and (
            not math.isfinite(exposure_us) or exposure_us <= 0):
        raise ValueError("exposure override must be finite positive microseconds")
    listening = _listening_ports()
    if READY_PORTS <= listening:
        start_tunnel()
        print("capturenew calibration services ready: " +
              ", ".join(map(str, sorted(READY_PORTS))))
        return
    deploy()
    for kind, port in PORTS.items():
        log = REMOTE / f"{kind}.log"
        pid = REMOTE / f"{kind}.pid"
        command = _command(
            kind, exposure_us=exposure_us if kind == "camera" else None)
        _ssh(
            f"if ss -lnt | grep -q ':{port} '; then "
            f"echo '{kind}: already listening on {port}'; "
            "else "
            f"nohup bash -lc {shlex.quote(command)} > "
            f"{shlex.quote(str(log))} 2>&1 < /dev/null & "
            f"echo $! > {shlex.quote(str(pid))}; "
            f"echo '{kind}: started'; fi")
    deadline = time.monotonic() + 45.0
    while True:
        missing = READY_PORTS - _listening_ports()
        if not missing:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"capturenew services did not bind ports: {sorted(missing)}")
        time.sleep(0.25)
    check()
    start_tunnel()


def check() -> None:
    missing = READY_PORTS - _listening_ports()
    if missing:
        raise RuntimeError(
            f"capturenew calibration services are not ready: {sorted(missing)}")
    print("capturenew calibration services ready: " +
          ", ".join(map(str, sorted(READY_PORTS))))


def _tunnel_command() -> list[str]:
    command = [
        "ssh", "-N", "-T", "-p", SSH_PORT,
        "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
    ]
    for port in sorted(READY_PORTS):
        command.extend((
            "-L", f"{TUNNEL_IP}:{port}:127.0.0.1:{port}"))
    command.append(HOST)
    return command


def _tunnel_process() -> int | None:
    try:
        pid = int(TUNNEL_PID.read_text(encoding="utf-8").strip())
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(
            b"\0", b" ").decode("utf-8", errors="replace")
    except (FileNotFoundError, ValueError, ProcessLookupError):
        return None
    if ("ssh " not in command or "ExitOnForwardFailure=yes" not in command or
            TUNNEL_IP not in command or HOST not in command):
        return None
    return pid


def _local_tunnel_ports() -> set[int]:
    ready = set()
    for port in READY_PORTS:
        try:
            with socket.create_connection((TUNNEL_IP, port), timeout=0.2):
                ready.add(port)
        except OSError:
            pass
    return ready


def start_tunnel() -> None:
    if _tunnel_process() is not None and READY_PORTS <= _local_tunnel_ports():
        print(f"capturenew tunnel ready at {TUNNEL_IP}")
        return
    TUNNEL_PID.unlink(missing_ok=True)
    process = subprocess.Popen(
        _tunnel_command(), stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    TUNNEL_PID.write_text(f"{process.pid}\n", encoding="utf-8")
    deadline = time.monotonic() + 10.0
    while True:
        missing = READY_PORTS - _local_tunnel_ports()
        if not missing:
            print(f"capturenew tunnel ready at {TUNNEL_IP}")
            return
        if process.poll() is not None:
            TUNNEL_PID.unlink(missing_ok=True)
            raise RuntimeError(
                f"capturenew SSH tunnel exited with {process.returncode}")
        if time.monotonic() >= deadline:
            process.terminate()
            TUNNEL_PID.unlink(missing_ok=True)
            raise TimeoutError(
                f"capturenew tunnel did not open ports: {sorted(missing)}")
        time.sleep(0.1)


def check_tunnel() -> None:
    missing = READY_PORTS - _local_tunnel_ports()
    if _tunnel_process() is None or missing:
        raise RuntimeError(
            f"capturenew tunnel is not ready: missing {sorted(missing)}")
    print(f"capturenew tunnel ready at {TUNNEL_IP}")


def stop_tunnel() -> None:
    pid = _tunnel_process()
    if pid is not None:
        os.kill(pid, 15)
    TUNNEL_PID.unlink(missing_ok=True)
    print("capturenew tunnel stopped")


def stop() -> None:
    stop_tunnel()
    expected = {
        "camera": "capture4_exposure_daemon.py",
        "snapshot": "src/execution/daemon/snapshot_daemon.py",
    }
    for kind in reversed(tuple(PORTS)):
        pid = REMOTE / f"{kind}.pid"
        _ssh(
            f"if test -f {shlex.quote(str(pid))}; then "
            f"p=$(cat {shlex.quote(str(pid))}); "
            "case $p in ''|*[!0-9]*) exit 1;; esac; "
            "if test -r /proc/$p/cmdline; then "
            "cmd=$(tr '\\000' ' ' < /proc/$p/cmdline); "
            f"case \"$cmd\" in *{expected[kind]}*) kill -TERM \"$p\";; "
            "*) echo 'PID no longer belongs to our service' >&2; exit 1;; "
            "esac; fi; "
            f"rm {shlex.quote(str(pid))}; echo '{kind}: stopped'; fi")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=(
            "deploy", "start", "check", "stop",
            "tunnel-start", "tunnel-check", "tunnel-stop"))
    parser.add_argument("--exposure-us", type=float,
                        help="process-local camera exposure override")
    args = parser.parse_args()
    if args.exposure_us is not None and args.action != "start":
        parser.error("--exposure-us is valid only with start")
    if args.action == "start":
        start(exposure_us=args.exposure_us)
    else:
        {"deploy": deploy, "check": check, "stop": stop,
         "tunnel-start": start_tunnel, "tunnel-check": check_tunnel,
         "tunnel-stop": stop_tunnel}[args.action]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
