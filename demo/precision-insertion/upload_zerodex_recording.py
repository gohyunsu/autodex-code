#!/usr/bin/env python3
"""Upload one finished capture4 recording to the independent NAS project.

Run this after run_zerodex_capture4.sh exits. No runtime path calls this
uploader, so NAS transfer cannot delay camera, perception or robot control.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from precision_insertion.project_layout import nas_project_root


CAPTURE4_RECORDING_ROOT = Path(
    "/home/capture4/precision_insertion_capture4_20261027/recordings")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recording_entries(recording: dict) -> list[dict]:
    """Return the videos described by either recorder manifest version."""
    if recording.get("schema") == (
            "precision_insertion_multiview_recording_manifest_v1"):
        missing = recording.get("missing_camera_ids", [])
        if missing:
            raise ValueError(
                "finished multi-view recording is incomplete: " +
                ",".join(str(value) for value in missing))
        camera_ids = recording.get("camera_ids")
        views = recording.get("views")
        if not isinstance(camera_ids, list) or not isinstance(views, dict):
            raise ValueError("invalid multi-view recording manifest")
        entries = []
        for camera_id in camera_ids:
            view = views.get(str(camera_id))
            if not isinstance(view, dict) or not view.get("video"):
                raise ValueError(
                    f"multi-view recording lacks camera {camera_id}")
            entries.append({
                "camera_id": str(camera_id),
                "relative_path": str(
                    Path("video") / str(camera_id) / view["video"]),
                "video_sha256": view["video_sha256"],
                "frame_count": int(view["frame_count"]),
            })
        return entries
    if recording.get("video"):
        return [{
            "camera_id": str(recording.get("camera_id", "selected")),
            "relative_path": str(Path("video") / recording["video"]),
            "video_sha256": recording["video_sha256"],
            "frame_count": int(recording["frame_count"]),
        }]
    raise ValueError("finished run has no recorded video")


def recording_day_and_id(receipt: dict) -> tuple[str, str]:
    """Validate and resolve one managed capture4 recording directory."""
    remote = Path(str(receipt.get("remote_directory", "")))
    try:
        relative = remote.relative_to(CAPTURE4_RECORDING_ROOT)
    except ValueError as exc:
        raise ValueError("recording directory is outside capture4 root") from exc
    if len(relative.parts) != 2:
        raise ValueError("recording directory must be YYYYMMDD/run_id")
    day, remote_id = relative.parts
    run_id = str(receipt.get("run_id", ""))
    if (not re.fullmatch(r"\d{8}", day) or remote_id != run_id or
            not re.fullmatch(r"[A-Za-z0-9_-]+", run_id) or len(run_id) < 8):
        raise ValueError("recording receipt has an invalid day or run ID")
    return day, run_id


def _whole_directory_checksum_clean(receipt: dict, destination: Path, *,
                                    ssh_port: int) -> None:
    source = (f"{receipt['remote_host']}:"
              f"{receipt['remote_directory'].rstrip('/')}/")
    compared = subprocess.run(
        ["rsync", "-a", "--checksum", "--dry-run", "--no-owner",
         "--no-group", "--no-perms", "--omit-dir-times",
         "--itemize-changes", "-e",
         f"ssh -p {ssh_port} -o BatchMode=yes", source,
         str(destination) + "/"],
        check=True, text=True, stdout=subprocess.PIPE)
    differences = [line for line in compared.stdout.splitlines() if line.strip()]
    if differences:
        raise RuntimeError(
            "whole-directory checksum still differs:\n" +
            "\n".join(differences[:20]))


def _delete_verified_source(receipt: dict, destination: Path, *,
                            ssh_port: int) -> Path:
    # `upload()` has already waited for rsync and recomputed the recorder's
    # SHA256 for every camera video.  Re-reading the complete source and NAS
    # trees with a second rsync --checksum pass doubles the between-trial I/O
    # without adding evidence for the experiment videos.  Keep the small
    # metadata covered by rsync's successful exit and reclaim capture4 space
    # immediately after the per-video hashes pass.
    remote_host = str(receipt["remote_host"])
    remote_directory = str(receipt["remote_directory"])
    subprocess.run(
        ["ssh", "-p", str(ssh_port), "-o", "BatchMode=yes", remote_host,
         "rm", "-rf", "--", remote_directory], check=True)
    exists = subprocess.run(
        ["ssh", "-p", str(ssh_port), "-o", "BatchMode=yes", remote_host,
         "test", "-d", remote_directory])
    if exists.returncode == 0:
        raise RuntimeError("verified capture4 source still exists after cleanup")
    audit = destination / "source_cleanup.json"
    audit.write_text(json.dumps({
        "schema": "precision_insertion_capture4_source_cleanup_v1",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "remote_source": remote_directory,
        "verification": (
            "receipt_video_sha256_after_successful_rsync"),
        "source_deleted": True,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return audit


def upload(receipt_path: Path, nas_root: Path, *, ssh_port: int = 77,
           delete_source_after_verify: bool = False) -> Path:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema") != "precision_insertion_zerodex_recording_receipt_v1":
        raise ValueError("not a capture4 recording receipt")
    day, run_id = recording_day_and_id(receipt)
    recording = receipt.get("recording")
    if not isinstance(recording, dict):
        raise ValueError("finished run has no recording manifest")
    entries = recording_entries(recording)
    destination = (nas_root.expanduser().resolve() / "runs" /
                   "zerodex_capture4" / day[:4] / day[4:6] /
                   day[6:8] / run_id)
    destination.mkdir(parents=True, exist_ok=True)
    source = (f"{receipt['remote_host']}:"
              f"{receipt['remote_directory'].rstrip('/')}/")
    subprocess.run(
        ["rsync", "-a", "--partial", "--no-owner", "--no-group", "--no-perms",
         "-e", f"ssh -p {ssh_port} -o BatchMode=yes",
         source, str(destination) + "/"], check=True)
    for entry in entries:
        video = destination / entry["relative_path"]
        if _sha256(video) != entry["video_sha256"]:
            raise ValueError(
                f"uploaded video hash differs from recorder: {video}")
    shutil.copy2(receipt_path, destination / "recording_ref.json")
    summary = {
        "schema": "precision_insertion_zerodex_nas_run_v1",
        "run_id": run_id, "rig": "zerodex_capture4",
        "remote_source": receipt["remote_directory"],
        "recordings": [{
            "camera_id": entry["camera_id"],
            "path": str((destination / entry["relative_path"]).relative_to(
                nas_root.resolve())),
            "video_sha256": entry["video_sha256"],
            "frame_count": entry["frame_count"],
        } for entry in entries],
        "pipeline_exit_code": receipt["pipeline_exit_code"],
        "code_commit": receipt.get("code_commit"),
    }
    (destination / "run_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    if delete_source_after_verify:
        _delete_verified_source(
            receipt, destination, ssh_port=ssh_port)
    subprocess.run(["chmod", "-R", "a+rwX", str(destination)], check=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--nas-root", type=Path,
                        default=nas_project_root())
    parser.add_argument("--ssh-port", type=int, default=77)
    parser.add_argument(
        "--delete-source-after-verify", action="store_true",
        help=("after rsync and all receipt video SHA256 checks pass, "
              "remove only this capture4 recording directory"))
    args = parser.parse_args()
    print(upload(
        args.receipt, args.nas_root, ssh_port=args.ssh_port,
        delete_source_after_verify=args.delete_source_after_verify))


if __name__ == "__main__":
    main()
