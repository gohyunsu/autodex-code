from types import SimpleNamespace

import pytest

import manage_zerodex_capturenew_calibration_services as services


def test_listening_ports_reads_remote_ss(monkeypatch):
    output = ("LISTEN 0 100 0.0.0.0:5480 0.0.0.0:*\n"
              "LISTEN 0 100 [::]:6894 [::]:*\n")
    monkeypatch.setattr(
        services.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=output))
    assert services._listening_ports() == {5480, 6894}


def test_service_commands_use_capturenew_environment():
    camera = services._command("camera")
    snapshot = services._command("snapshot")
    assert "/home/capturenew/miniconda3/envs/flir_env/bin/python" in camera
    assert "/home/capturenew/paradex" in camera
    assert "precision_capturenew_visible_cameras" in camera
    assert "snapshot_daemon.py" in snapshot


def test_start_launches_only_camera_and_snapshot(monkeypatch):
    commands = []
    observations = iter((set(), services.READY_PORTS, services.READY_PORTS))
    monkeypatch.setattr(services, "deploy", lambda: None)
    monkeypatch.setattr(services, "_ssh", commands.append)
    monkeypatch.setattr(services, "start_tunnel", lambda: None)
    monkeypatch.setattr(
        services, "_listening_ports", lambda: next(observations))
    monkeypatch.setattr(services.time, "sleep", lambda *_: None)
    services.start()
    assert len(commands) == 2
    assert "capture4_exposure_daemon.py" in commands[0]
    assert "snapshot_daemon.py" in commands[1]
    assert all("precision_init_daemon" not in command for command in commands)


def test_tunnel_forwards_every_service_port_on_separate_loopback():
    command = services._tunnel_command()
    for port in services.READY_PORTS:
        assert f"{services.TUNNEL_IP}:{port}:127.0.0.1:{port}" in command


def test_check_reports_missing_port(monkeypatch):
    monkeypatch.setattr(
        services, "_listening_ports", lambda: services.READY_PORTS - {5009})
    with pytest.raises(RuntimeError, match="5009"):
        services.check()


def test_invalid_exposure_is_rejected_before_remote_access():
    with pytest.raises(ValueError, match="finite positive"):
        services.start(exposure_us=float("nan"))
