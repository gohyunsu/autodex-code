#!/usr/bin/env python3
"""Deploy and manage one capture4 camera/SAM3/FoundPose stack.

Only this namespaced adapter is copied. The capture PC's AutoDex checkout and
camera calibration remain untouched. Start is camera-only; no robot process is
opened. A persistent perception process avoids cold SAM3 load on every trial.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

from precision_insertion.project_layout import (
    capture4_project_root, nas_project_root,
)


HOST = os.environ.get("PRECISION_CAPTURE4_SSH_HOST", "capture4@147.46.219.136")
SSH_PORT = os.environ.get("PRECISION_CAPTURE4_SSH_PORT", "77")
REMOTE_HOME = Path(os.environ.get("PRECISION_CAPTURE4_HOME", "/home/capture4"))
REMOTE = Path(os.environ.get(
    "PRECISION_CAPTURE4_ADAPTER_DIR",
    str(REMOTE_HOME / "precision_insertion_capture4_20261027")))
ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "src/execution/__init__.py",
    "src/execution/daemon/__init__.py",
    "src/execution/daemon/init_daemon.py",
    "demo/precision-insertion/patches/capture4_init_hooks.patch",
    "src/execution/daemon/snapshot_daemon.py",
    "demo/precision-insertion/precision_init_daemon.py",
    "demo/precision-insertion/capture4_exposure_daemon.py",
    "demo/precision-insertion/record_selected_capture_view.py",
    "demo/precision-insertion/precision_insertion/__init__.py",
    "demo/precision-insertion/precision_insertion/camera_transport.py",
    "demo/precision-insertion/precision_insertion/sam3_batch.py",
    "demo/precision-insertion/precision_insertion/frame_provenance.py",
    "demo/precision-insertion/precision_insertion/project_layout.py",
    "demo/precision-insertion/precision_insertion/remote_camera_reader.py",
)
PORTS = {"camera": 5480, "snapshot": 6894, "precision": 16893}
READY_PORTS = frozenset((5480, 5481, 5482, 5009, 6894, 15006, 15007, 16893))
_PORT_RE = re.compile(r":(\d+)$")
PROJECT = nas_project_root()
VENDOR = REMOTE / "vendor"
CACHE = REMOTE / "cache"
PERCEPTION_ASSETS = (
    "AutoDex/foundpose_assets/precision_key_cylinder_r15_h80",
    "object_processing/precision_key_cylinder_r15_h80",
    "object_processing/precision_key_cylinder_r15_h80_grip_proxy",
    *(f"object_processing/precision_socket_cylinder_gap_{gap:02d}mm"
      for gap in (1, 3, 5, 10, 15, 20)),
)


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
        ["rsync", "-a", "--checksum", "-e", f"ssh -p {SSH_PORT} -o BatchMode=yes", "--relative",
         *("./" + item for item in FILES), f"{HOST}:{REMOTE}/"],
        cwd=ROOT, check=True,
    )
    # Keep the fork's stock daemon unmodified. Apply the precision-specific
    # batching/provenance hooks only to our namespaced capture4 copy.
    _ssh(f"cd {shlex.quote(str(REMOTE))} && "
         "patch --batch --forward -p1 -i "
         "demo/precision-insertion/patches/capture4_init_hooks.patch")


def prepare_assets() -> None:
    """Copy project-owned capture sources/models once to capture4 local storage."""
    archive = PROJECT / "rigs/zerodex_capture4/capture4_source_20261028.tar.gz"
    if not archive.is_file():
        raise FileNotFoundError(archive)
    digest_hash = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest_hash.update(block)
    digest = digest_hash.hexdigest()
    manifest = json.loads((PROJECT / "PROJECT_MANIFEST.json").read_text(
        encoding="utf-8"))
    cache_rows = [row for row in manifest["assets"]
                  if row["path"].startswith("assets/capture4_cache/")]
    cache_digest = hashlib.sha256(json.dumps(
        cache_rows, sort_keys=True).encode("utf-8")).hexdigest()
    source = capture4_project_root()
    remote_archive = source / "rigs/zerodex_capture4" / archive.name
    _ssh(f"mkdir -p {shlex.quote(str(VENDOR))} {shlex.quote(str(CACHE))}; "
         f"if test \"$(cat {shlex.quote(str(VENDOR / '.source_sha256'))} 2>/dev/null)\" != {shlex.quote(digest)}; then "
         f"tar -xzf {shlex.quote(str(remote_archive))} -C {shlex.quote(str(VENDOR))} && "
         f"printf '%s' {shlex.quote(digest)} > {shlex.quote(str(VENDOR / '.source_sha256'))}; fi")
    # The source snapshot contains an old absolute FoundationPose weights
    # symlink. Supply those weights from this project, then make it relative.
    fp_source = source / "assets/capture4_foundationpose"
    fp_target = VENDOR / "AutoDex/autodex/perception/thirdparty/weights/foundationpose"
    fp_link = VENDOR / "AutoDex/autodex/perception/thirdparty/FoundationPose/weights"
    _ssh(f"mkdir -p {shlex.quote(str(fp_target))} && "
         f"rsync -a {shlex.quote(str(fp_source))}/ {shlex.quote(str(fp_target))}/ && "
         f"if test -L {shlex.quote(str(fp_link))}; then "
         f"rm {shlex.quote(str(fp_link))}; fi && "
         f"ln -sfn ../weights/foundationpose {shlex.quote(str(fp_link))}")
    for name in ("huggingface", "torch"):
        marker = CACHE / f".{name}_sha256"
        _ssh(f"if test \"$(cat {shlex.quote(str(marker))} 2>/dev/null)\" != {shlex.quote(cache_digest)}; then "
             f"mkdir -p {shlex.quote(str(CACHE / name))} && "
             f"rsync -a {shlex.quote(str(source / 'assets/capture4_cache' / name))}/ "
             f"{shlex.quote(str(CACHE / name))}/ && "
             f"printf '%s' {shlex.quote(cache_digest)} > {shlex.quote(str(marker))}; fi")
    asset_prefixes = tuple(f"assets/shared_data/{relative}/"
                           for relative in PERCEPTION_ASSETS)
    perception_rows = [row for row in manifest["assets"]
                       if row["path"].startswith(asset_prefixes)]
    perception_digest = hashlib.sha256(json.dumps(
        perception_rows, sort_keys=True).encode("utf-8")).hexdigest()
    marker = CACHE / ".perception_assets_sha256"
    copy_commands = []
    for relative in PERCEPTION_ASSETS:
        origin = source / "assets/shared_data" / relative
        destination = CACHE / "shared_data" / relative
        copy_commands.append(
            f"mkdir -p {shlex.quote(str(destination))} && "
            f"rsync -a {shlex.quote(str(origin))}/ {shlex.quote(str(destination))}/")
    _ssh(f"if test \"$(cat {shlex.quote(str(marker))} 2>/dev/null)\" != "
         f"{shlex.quote(perception_digest)}; then "
         + " && ".join(copy_commands) + " && "
         f"printf '%s' {shlex.quote(perception_digest)} > "
         f"{shlex.quote(str(marker))}; fi")


def _command(kind: str, *, exposure_us: float | None = None) -> str:
    if kind == "camera":
        # Camera acquisition keeps capture4's shared ParaDex installation.
        root = REMOTE_HOME / "paradex"
        python = REMOTE_HOME / "anaconda3/envs/flir_env/bin/python"
        setting = ("" if exposure_us is None else
                   f"PRECISION_CAPTURE_EXPOSURE_US={exposure_us:g} ")
        return (f"cd {root} && exec env PYTHONPATH={root} {setting}"
                f"{python} {REMOTE}/demo/precision-insertion/capture4_exposure_daemon.py")
    python = REMOTE_HOME / "anaconda3/envs/gotrack_cu128/bin/python"
    module_root = REMOTE / "demo/precision-insertion"
    pythonpath = ":".join((str(module_root), str(REMOTE),
                           str(VENDOR / "AutoDex"),
                           str(REMOTE_HOME / "paradex")))
    if kind == "snapshot":
        return (f"exec env PYTHONPATH={pythonpath} {python} "
                f"{REMOTE}/src/execution/daemon/snapshot_daemon.py")
    stage = Path(os.environ.get(
        "PRECISION_CAPTURE4_ASSET_ROOT",
        str(CACHE / "shared_data")))
    # `capture4_project_root()` is the NAS view used only while explicitly
    # materializing immutable assets.  Live fallback captures must never map
    # into that NFS tree: the normal inline-frame path already writes on the
    # main PC, and this local root covers the fallback path as well.
    capture_runtime = Path(os.environ.get(
        "PRECISION_CAPTURE4_RUNTIME_ROOT",
        str(REMOTE / "local_runtime/main_mirror")))
    sam3_batch = os.environ.get("PRECISION_SAM3_BATCH", "auto")
    if sam3_batch not in ("auto", "0", "1"):
        raise ValueError("PRECISION_SAM3_BATCH must be auto, 0, or 1")
    # This capture4 GPU cannot execute FoundPose's DINOv2 float32 xFormers
    # attention kernel. The vendored DINOv2 uses PyTorch SDPA when disabled;
    # keep this setting local to the ZeroDex precision service, not stock.
    return (f"mkdir -p {shlex.quote(str(capture_runtime))} && "
            f"exec env HF_HUB_OFFLINE=1 XFORMERS_DISABLED=1 "
            f"HF_HOME={CACHE / 'huggingface'} TORCH_HOME={CACHE / 'torch'} "
            f"PRECISION_SAM3_BATCH={sam3_batch} AUTODEX_STOCK_ROOT={REMOTE} "
            f"PRECISION_CAPTURE_ASSET_ROOT={stage} "
            f"PRECISION_MAIN_PROJECT_ROOT={PROJECT} "
            f"PRECISION_CAPTURE4_PROJECT_ROOT={capture_runtime} "
            f"PYTHONPATH={pythonpath} "
            f"{python} {module_root}/precision_init_daemon.py "
            "--port-mask 15006 --port-pose 15007 --port-cmd 16893")


def start(*, exposure_us: float | None = None) -> None:
    if exposure_us is not None and (not math.isfinite(exposure_us) or
                                    exposure_us <= 0):
        raise ValueError("exposure override must be finite positive microseconds")
    # A warm session needs the running services, not another rsync into their
    # namespaced checkout. Reuse them without touching shared capture4 files.
    listening = _listening_ports()
    if READY_PORTS <= listening:
        if exposure_us is not None:
            raise RuntimeError("camera services are already running; stop our stack before changing exposure")
        print("capture4 services ready: " + ", ".join(map(str, sorted(READY_PORTS))))
        return
    if exposure_us is not None and PORTS["camera"] in listening:
        raise RuntimeError("camera daemon is already running; exposure override cannot be applied")
    deploy()
    prepare_assets()
    for kind, port in PORTS.items():
        log = REMOTE / f"{kind}.log"
        pid = REMOTE / f"{kind}.pid"
        command = _command(kind, exposure_us=exposure_us if kind == "camera" else None)
        # Reuse an already listening service; never replace another owner.
        _ssh(
            f"if ss -lnt | grep -q ':{port} '; then "
            f"echo '{kind}: already listening on {port}'; "
            "else "
            f"nohup bash -lc {shlex.quote(command)} > {shlex.quote(str(log))} "
            f"2>&1 < /dev/null & echo $! > {shlex.quote(str(pid))}; "
            f"echo '{kind}: started'; fi"
        )
    # The camera and perception processes bind their sockets after Python and
    # model startup. Return only once the immediate caller can connect; polling
    # avoids a fixed sleep on warm starts.
    deadline = time.monotonic() + 120.0
    while True:
        missing = READY_PORTS - _listening_ports()
        if not missing:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f"capture4 services did not bind ports: {sorted(missing)}")
        time.sleep(0.25)
    check()


def check() -> None:
    missing = READY_PORTS - _listening_ports()
    if missing:
        raise RuntimeError(f"capture4 services are not ready: {sorted(missing)}")
    print("capture4 services ready: " + ", ".join(map(str, sorted(READY_PORTS))))


def stop() -> None:
    for kind in reversed(tuple(PORTS)):
        pid = REMOTE / f"{kind}.pid"
        expected = {
            "camera": str(REMOTE / "demo/precision-insertion/capture4_exposure_daemon.py"),
            "snapshot": str(REMOTE / "src/execution/daemon/snapshot_daemon.py"),
            "precision": str(REMOTE / "demo/precision-insertion/precision_init_daemon.py"),
        }[kind]
        # Older namespaced runs started the stock camera script directly.
        # Their PID file remains ours; accept that one previous command too.
        command_pattern = ("*capture4_exposure_daemon.py*|*src/camera/server_daemon.py*"
                           if kind == "camera" else
                           f"*{shlex.quote(expected)}*")
        _ssh(
            f"if test -f {shlex.quote(str(pid))}; then "
            f"p=$(cat {shlex.quote(str(pid))}); "
            "case $p in ''|*[!0-9]*) exit 1;; esac; "
            "if test ! -r /proc/$p/cmdline; then "
            f"echo '{kind}: already stopped'; "
            "else "
            "cmd=$(tr '\\000' ' ' < /proc/$p/cmdline); "
            f"case \"$cmd\" in {command_pattern}) kill -TERM \"$p\";; "
            "*) echo 'PID no longer belongs to our service' >&2; exit 1;; "
            "esac; fi; "
            f"rm {shlex.quote(str(pid))}; echo '{kind}: stopped'; fi"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("deploy", "prepare-assets", "start", "check", "stop"))
    parser.add_argument("--exposure-us", type=float,
                        help="capture4-only process-local exposure override; start action only")
    args = parser.parse_args()
    if args.exposure_us is not None and args.action != "start":
        parser.error("--exposure-us is valid only with start")
    if args.action == "start":
        start(exposure_us=args.exposure_us)
    else:
        {"deploy": deploy, "prepare-assets": prepare_assets,
         "check": check, "stop": stop}[args.action]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
