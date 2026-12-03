"""Calibration-only extension of a commissioned camera launch.

An uncommissioned camera cannot appear in the normal runtime launch until its
new extrinsic and matching hand-eye solution exist.  Calibration capture is
the one place where it must be observable before those files can exist, so
this module adds transport endpoints and serials without modifying the active
runtime profile.
"""

from __future__ import annotations

from dataclasses import replace
import ipaddress


def parse_capture_endpoint(value: str) -> tuple[str, str]:
    try:
        name, address = value.split("=", 1)
    except ValueError as exc:
        raise ValueError("extra capture endpoint must be NAME=IP") from exc
    name, address = name.strip(), address.strip()
    if not name or not address:
        raise ValueError("extra capture endpoint must be NAME=IP")
    ipaddress.ip_address(address)
    return name, address


def add_multihost_arguments(parser) -> None:
    parser.add_argument(
        "--extra-capture", action="append", default=[], metavar="NAME=IP",
        help=("calibration-only capture PC; repeat for multiple hosts "
              "(capturenew uses its managed tunnel at 127.30.1.2)"))
    parser.add_argument(
        "--extra-camera-id", action="append", default=[], metavar="SERIAL",
        help="calibration-only camera serial; repeat for multiple cameras")


def extend_calibration_launch(launch, *, endpoints=(), camera_ids=()):
    parsed = [parse_capture_endpoint(value) for value in endpoints]
    names = [name for name, _ in parsed]
    addresses = [address for _, address in parsed]
    serials = [str(value).strip() for value in camera_ids]
    if any(not value or not value.isdigit() for value in serials):
        raise ValueError("extra camera IDs must be non-empty numeric serials")
    if (len(set(names)) != len(names) or
            len(set(addresses)) != len(addresses) or
            len(set(serials)) != len(serials)):
        raise ValueError("extra calibration endpoints and serials must be unique")
    if set(names) & set(launch.pc_list):
        raise ValueError("extra capture PC is already present in the launch")
    if set(addresses) & set(launch.capture_ips):
        raise ValueError("extra capture IP is already present in the launch")
    if set(serials) & set(launch.camera_ids):
        raise ValueError("extra camera is already present in the launch")
    if bool(parsed) != bool(serials):
        raise ValueError(
            "extra calibration capture endpoints and camera IDs are both required")
    if not parsed:
        return launch
    board_fit = tuple(launch.board_fit_camera_ids or sorted(launch.camera_ids))
    return replace(
        launch,
        pc_list=tuple(launch.pc_list) + tuple(names),
        capture_ips=tuple(launch.capture_ips) + tuple(addresses),
        camera_ids=set(launch.camera_ids) | set(serials),
        board_fit_camera_ids=board_fit + tuple(serials),
    )


def extend_launch_from_args(launch, args):
    return extend_calibration_launch(
        launch, endpoints=args.extra_capture,
        camera_ids=args.extra_camera_id)
