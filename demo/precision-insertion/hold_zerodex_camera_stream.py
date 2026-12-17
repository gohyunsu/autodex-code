#!/usr/bin/env python3
"""Keep the configured ZeroDex camera stream armed until signalled.

The Capture4 camera server exposes shared-memory frames only while one
ParaDex controller owns its acquisition stream. Precision perception jobs
attach to that already-running stream; this small process supplies the owner
without modifying or installing anything on the shared Capture4 PC.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import threading

from precision_insertion.camera_stream import open_autodex_camera_stream


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-config", type=Path, required=True)
    parser.add_argument("--name", default="precision_bread_camera_owner")
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args(argv)

    launch = json.loads(
        args.launch_config.expanduser().resolve().read_text(encoding="utf-8"))
    pcs = tuple(str(value) for value in launch["pc_list"])
    ips = tuple(str(value) for value in launch["capture_ips"])
    mode = str(launch.get("camera_acquisition_mode", "stream"))

    stopped = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_args: stopped.set())

    with open_autodex_camera_stream(
            pcs, name=args.name, capture_ips=ips, fps=args.fps,
            warmup_s=3.0, acquisition_mode=mode):
        print(json.dumps({
            "camera_stream_owner": args.name,
            "capture_pcs": pcs,
            "capture_ips": ips,
            "fps": args.fps,
            "state": "ready",
        }), flush=True)
        stopped.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
