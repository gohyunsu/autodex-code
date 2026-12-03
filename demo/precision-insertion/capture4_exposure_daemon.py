#!/usr/bin/env python3
"""Run capture4's stock camera daemon with an optional process-local exposure.

No ParaDex source or shared camera.json is edited. The stock daemon retains
its single-instance lock and owns the cameras for this process's lifetime.
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import runpy
import socket
import threading
import time
import traceback


_CAMERA_INIT_LOCK = threading.Lock()

DEFAULT_VISIBLE_CAMERA_STATE = "/tmp/precision_capture4_visible_cameras"


def stock_camera_daemon_path(paradex_package_file: str) -> Path:
    return Path(paradex_package_file).resolve().parents[1] / "src/camera/server_daemon.py"


def apply_exposure_override(cam_info: dict, value: str | None) -> dict:
    """Return a copy of camera metadata; never mutate the stock config dict."""
    if value is None:
        return cam_info
    exposure_us = float(value)
    if not math.isfinite(exposure_us) or exposure_us <= 0:
        raise ValueError("capture4 exposure must be finite positive microseconds")
    return {
        serial: {**settings, "exposure": exposure_us}
        for serial, settings in cam_info.items()
    }


def _ip_integer(value: str) -> int:
    return int.from_bytes(socket.inet_aton(value), "big")


def _ip_text(value: int) -> str:
    return socket.inet_ntoa(int(value).to_bytes(4, "big"))


def _interface_camera_ip(subnet: int, mask: int, index: int = 0) -> int:
    """Choose .1, .2, ... inside one physical GigE interface subnet."""
    network = int(subnet) & int(mask)
    broadcast = network | (~int(mask) & 0xFFFFFFFF)
    address = network + 1 + int(index)
    if index < 0 or address >= broadcast:
        raise ValueError("interface subnet has no usable camera address")
    return address


def force_camera_ips_by_interface(pyspin_module) -> list[tuple[str, str, str]]:
    """Assign each camera an address from the NIC it is physically attached to."""
    ps = pyspin_module.ps

    def configure(camera, expected_ip: int, mask: int):
        nodemap = camera.GetTLDeviceNodeMap()
        serial = ps.CStringPtr(
            nodemap.GetNode("DeviceSerialNumber")).GetValue()
        current = ps.CIntegerPtr(nodemap.GetNode("GevDeviceIPAddress"))
        before_int = current.GetValue()
        if before_int == expected_ip:
            return None

        force_ip = ps.CIntegerPtr(
            nodemap.GetNode("GevDeviceForceIPAddress"))
        force_mask = ps.CIntegerPtr(
            nodemap.GetNode("GevDeviceForceSubnetMask"))
        force_gateway = ps.CIntegerPtr(
            nodemap.GetNode("GevDeviceForceGateway"))
        execute = ps.CCommandPtr(nodemap.GetNode("GevDeviceForceIP"))
        if not all(ps.IsAvailable(node) and ps.IsWritable(node)
                   for node in (force_ip, force_mask,
                                force_gateway, execute)):
            raise RuntimeError(f"ForceIP nodes are not writable for {serial}")
        force_ip.SetValue(expected_ip)
        force_mask.SetValue(mask)
        force_gateway.SetValue(_ip_integer("0.0.0.0"))
        execute.Execute()
        before = _ip_text(before_int)
        after = _ip_text(expected_ip)
        print(f"[precision] ForceIP {serial}: {before} -> {after}",
              flush=True)
        return serial, before, after

    def scan_interface(interface):
        interface_map = interface.GetTLNodeMap()
        subnet_node = ps.CIntegerPtr(
            interface_map.GetNode("GevInterfaceSubnetIPAddress"))
        mask_node = ps.CIntegerPtr(
            interface_map.GetNode("GevInterfaceSubnetMask"))
        if not (ps.IsAvailable(subnet_node) and ps.IsReadable(subnet_node)
                and ps.IsAvailable(mask_node) and ps.IsReadable(mask_node)):
            return []
        subnet = subnet_node.GetValue()
        mask = mask_node.GetValue()
        cameras = interface.GetCameras()
        found = []
        try:
            for index in range(cameras.GetSize()):
                camera = cameras.GetByIndex(index)
                try:
                    change = configure(
                        camera, _interface_camera_ip(subnet, mask, index), mask)
                    if change is not None:
                        found.append(change)
                finally:
                    del camera
        finally:
            cameras.Clear()
        return found

    interfaces = pyspin_module.system.GetInterfaces()
    changes = []
    try:
        for interface in interfaces:
            changes.extend(scan_interface(interface))
            del interface
    finally:
        interfaces.Clear()
    return changes


def serialize_camera_initialization(pyspin_module) -> None:
    """Force rig IPs and serialize Spinnaker Init across capture4's NICs."""
    original = pyspin_module.load_camera

    def load_camera(serialnum):
        with _CAMERA_INIT_LOCK:
            last_error = None
            for attempt in range(1, 6):
                try:
                    changes = force_camera_ips_by_interface(pyspin_module)
                    if changes:
                        # Let NIC/camera ARP state converge before Init().
                        time.sleep(2.0)
                    return original(serialnum)
                except Exception as exc:
                    last_error = exc
                    print(
                        f"[precision] camera {serialnum} init attempt "
                        f"{attempt}/5 failed: {exc}", flush=True)
                    gc.collect()
                    if attempt < 5:
                        time.sleep(2.0)
            raise last_error

    pyspin_module.load_camera = load_camera


def make_camera_connection_fail_safe(camera_module) -> None:
    """Never let one failed Camera thread block CameraLoader construction."""
    Camera = camera_module.Camera

    def connect_camera(self):
        try:
            if self.type != "pyspin":
                raise NotImplementedError(
                    f"Camera type {self.type} is not implemented.")
            from paradex.io.camera_system.pyspin import load_camera
            self.camera = load_camera(self.name)
        except Exception as exc:
            self.last_error = str(exc)
            self.last_traceback = traceback.format_exc()
            self.event["error"].set()
            self.event["error_reset"].clear()
            print(
                f"[precision] camera {self.name} connection failed; "
                "continuing with remaining cameras\n"
                f"{self.last_traceback}", flush=True)
        finally:
            self.event["connection"].set()

    def release(self):
        camera = getattr(self, "camera", None)
        if camera is not None:
            try:
                camera.release()
            except Exception as exc:
                print(f"[precision] camera {self.name} release failed: {exc}",
                      flush=True)
        try:
            self.release_shared_memory()
        finally:
            self.event["release"].set()

    Camera.connect_camera = connect_camera
    Camera.release = release


def start_camera_visibility_watcher(pyspin_module, state_path: Path,
                                    interval_s: float = 1.0) -> threading.Thread:
    """Publish enumerated serials without starting a competing PySpin process."""
    if interval_s <= 0:
        raise ValueError("camera visibility interval must be positive")

    def watch() -> None:
        last = None
        while True:
            try:
                with _CAMERA_INIT_LOCK:
                    serials = list(dict.fromkeys(
                        map(str, pyspin_module.get_serial_list())))
                payload = ",".join(serials) + "\n"
                if payload != last:
                    temporary = state_path.with_name(
                        f".{state_path.name}.{os.getpid()}.tmp")
                    temporary.write_text(payload, encoding="utf-8")
                    os.replace(temporary, state_path)
                    last = payload
            except Exception as exc:
                print(f"[precision] camera visibility scan failed: {exc}",
                      flush=True)
            time.sleep(interval_s)

    thread = threading.Thread(
        target=watch, daemon=True, name="precision-camera-visibility")
    thread.start()
    return thread


def main() -> None:
    import paradex
    from paradex.io.camera_system import camera as camera_module
    from paradex.io.camera_system import pyspin

    value = os.environ.get("PRECISION_CAPTURE_EXPOSURE_US")
    visible_state = Path(os.environ.get(
        "PRECISION_CAPTURE4_VISIBLE_CAMERA_STATE",
        DEFAULT_VISIBLE_CAMERA_STATE))
    pyspin.cam_info = apply_exposure_override(pyspin.cam_info, value)
    serialize_camera_initialization(pyspin)
    make_camera_connection_fail_safe(camera_module)
    start_camera_visibility_watcher(pyspin, visible_state)
    if value is not None:
        print(f"[precision] per-session exposure: {float(value):g} us", flush=True)
    runpy.run_path(str(stock_camera_daemon_path(paradex.__file__)),
                   run_name="__main__")


if __name__ == "__main__":
    main()
