"""The runnable entry point composes one complete camera-session pipeline."""

from concurrent.futures import Future
import os
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from precision_insertion import live_runtime  # noqa: E402
from precision_insertion.live_orchestration import _LIVE_ACTIONS  # noqa: E402
from precision_insertion.config import select_mode  # noqa: E402
import run_live  # noqa: E402


def test_fixed_world_warmup_is_joined_before_fresh_key_capture():
    future = Future()
    calls = []
    handlers = {
        "capture_fresh_key": lambda *_: calls.append("fresh"),
        "reobserve_key_and_preflight": lambda *_: calls.append("reobserve"),
        "continue_candidate_preflight": lambda *_: calls.append("continue"),
    }
    wrapped = live_runtime._wait_for_fixed_world_warmup(handlers, future)
    future.set_exception(RuntimeError("warmup failed"))
    with pytest.raises(RuntimeError, match="warmup failed"):
        wrapped["capture_fresh_key"](None, None)
    with pytest.raises(RuntimeError, match="warmup failed"):
        wrapped["continue_candidate_preflight"](None, None)
    assert calls == []

    completed = Future()
    completed.set_result(None)
    wrapped = live_runtime._wait_for_fixed_world_warmup(handlers, completed)
    wrapped["continue_candidate_preflight"](None, None)
    wrapped["capture_fresh_key"](None, None)
    wrapped["reobserve_key_and_preflight"](None, None)
    assert calls == ["continue", "fresh", "reobserve"]


def test_fixed_world_warmup_can_overlap_capture_but_not_other_actions():
    future = Future()
    calls = []
    handlers = {
        "capture_fresh_key": lambda *_: calls.append("fresh"),
        "reobserve_key_and_preflight": lambda *_: calls.append("reobserve"),
        "continue_candidate_preflight": lambda *_: calls.append("continue"),
    }
    wrapped = live_runtime._wait_for_fixed_world_warmup(
        handlers, future, key_capture_overlaps_warmup=True)
    wrapped["capture_fresh_key"](None, None)
    wrapped["reobserve_key_and_preflight"](None, None)
    assert calls == ["fresh", "reobserve"]
    future.set_exception(RuntimeError("warmup failed"))
    with pytest.raises(RuntimeError, match="warmup failed"):
        wrapped["continue_candidate_preflight"](None, None)
    assert calls == ["fresh", "reobserve"]


def test_live_cli_imports_stock_and_demo_packages_from_another_cwd(tmp_path):
    script = Path(__file__).resolve().parents[1] / "run_live.py"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(script), "--help"], cwd=tmp_path, env=env,
        capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "--enable-robot-motion" in result.stdout
    assert "--exp-name" in result.stdout


def test_live_cli_rejects_implicit_stock_init_ports_before_motion(
        monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(run_live, "default_run_output", lambda *_args:
                        pytest.fail("missing init ports reached live setup"))
    with pytest.raises(SystemExit, match="2"):
        run_live.main([
            "--launch-config", str(tmp_path / "launch.json"),
            "--endpoint-catalog", str(tmp_path / "catalog.json"),
            "--integration", "precision_insertion.franka_integration:factory",
            "--enable-robot-motion",
        ])
    assert "explicit frame-bound init daemon ports" in capsys.readouterr().err


def test_live_static_preflight_forwards_alignment_source(
        monkeypatch, tmp_path, capsys):
    observed = {}

    def inspect(**kwargs):
        observed.update(kwargs)
        return {"schema": "test"}

    monkeypatch.setattr(run_live, "inspect_live_inputs", inspect)
    assert run_live.main([
        "--preflight",
        "--launch-config", str(tmp_path / "launch.json"),
        "--endpoint-catalog", str(tmp_path / "catalog.json"),
        "--xy-estimator", "sam_half_ellipse",
        "--same-trial-alignment-source", "partial_shape",
    ]) == 0
    assert observed["xy_estimator"] == "sam_half_ellipse"
    assert observed["same_trial_alignment_source"] == "partial_shape"
    assert observed["same_trial_axial_fallback_depth_m"] == .010
    assert json.loads(capsys.readouterr().out)["schema"] == "test"


def test_default_exp_path_uses_independent_project_runs(monkeypatch, tmp_path):
    mode = select_mode("cylinder", 20)
    launch = tmp_path / "launch.json"
    launch.write_text(json.dumps({"mode": {"family": "cylinder",
                                           "gap_mm": 20}}), encoding="utf-8")
    project = tmp_path / "precision_insertion"
    monkeypatch.delenv("PRECISION_RUN_OUTPUT_ROOT", raising=False)
    monkeypatch.setenv("PRECISION_LOCAL_PROJECT_ROOT", str(project))
    output = run_live.default_run_output(tmp_path / "launch.json",
                                         "precision-insertion")
    assert output.parent.parent == (
        project / "runs/zerodex_capture4/precision-insertion/inspire" /
        mode.key_object)
    assert output.parent.name == "_pipeline_runs"
    with pytest.raises(ValueError, match="path-safe"):
        run_live.default_run_output(tmp_path / "launch.json", "../other")


def test_static_preflight_reads_v8_files_without_opening_robot(
        monkeypatch, tmp_path):
    from precision_insertion import franka_integration

    launch_path = tmp_path / "launch.json"
    catalog_path = tmp_path / "catalog.json"
    launch_path.write_text("{}\n", encoding="utf-8")
    catalog_path.write_text("{}\n", encoding="utf-8")
    mode = select_mode("cylinder", 20)
    monkeypatch.setattr(live_runtime, "load_session_launch", lambda _path, **_kwargs:
                        SimpleNamespace(mode=mode, shared_root=tmp_path,
                                        evidence_dir=tmp_path / "saved_evidence",
                                        readiness=lambda: {"board_id": "9"}))
    monkeypatch.setattr(live_runtime, "preflight_endpoint_catalog_file",
                        lambda **_kwargs: {"candidates": [
                            {"tabletop_pose_stem": "000", "eligible": True},
                            {"tabletop_pose_stem": "001", "eligible": False}]})
    monkeypatch.setattr(franka_integration, "open_franka_core", lambda *_args:
                        pytest.fail("static preflight opened the robot"))
    monkeypatch.setattr(franka_integration, "import_module", lambda *_args:
                        pytest.fail("static preflight imported stage code"))
    robot_path = tmp_path / "robot.json"
    robot_path.write_text(json.dumps({
        "schema": "precision_insertion_franka_integration_v1",
        "feedback": {
            "max_arm_hand_skew_s": .1, "max_sample_age_s": 1.,
            "max_hand_command_error_raw": 20.,
            "max_arm_update_wait_s": .2,
            "max_arm_velocity_rad_s": .05},
        "stages_factory": "static_robot_pc_stages:configure",
    }), encoding="utf-8")
    vlm_cache = tmp_path / "qwen-cache"
    vlm_cache.mkdir()
    monkeypatch.setenv("PRECISION_VLM_MODEL_ID", str(vlm_cache))
    stage_policy = (Path(__file__).resolve().parents[1] / "config" /
                    "zerodex_capture4_stage_policy.json")
    monkeypatch.setenv("PRECISION_STAGE_POLICY", str(stage_policy))
    report = live_runtime.inspect_live_inputs(
        launch_config_path=launch_path, endpoint_catalog_path=catalog_path,
        robot_config_path=robot_path)
    assert report["eligible_candidate_count"] == 1
    assert report["candidates_by_tabletop_pose"] == {
        "000": {"catalogued": 1, "eligible": 1},
        "001": {"catalogued": 1, "eligible": 0},
    }
    assert report["direct_preflight_pose_stems"] == ["000"]
    assert report["launch"]["board_id"] == "9"
    assert report["launch_evidence_dir_exists"] is False
    assert report["robot_config"]["stage_factory_syntax_valid"] is True
    assert report["robot_config"]["stage_factory_module_on_path"] is False
    assert report["robot_config"]["stage_factory_imported"] is False
    assert report["stage_policy"]["path"] == str(stage_policy.resolve())
    assert report["stage_policy"]["minimum_hand_clearance_m"] == 0
    assert report["stage_policy"]["minimum_board_edge_clearance_m"] == 0
    assert report["stage_policy"]["retry_max_total_offset_m"] is None
    assert report["stage_policy"]["alignment_minimum_views"] == 2
    assert report["stage_policy"]["alignment_max_axis_tilt_deg"] == 10
    assert report["stage_policy"]["tabletop_pose_error_deg"] == 20
    assert report["stage_policy"]["post_lift_settle_s"] == .5
    assert report["stage_policy"]["preinsert_render_audit_overlay"] is False
    assert report["stage_policy"]["scope"] == (
        "static_configuration_only_no_hardware_import")
    assert report["final_vlm_view_policy"] == {
        "method": "all_available_views",
        "scope": "configuration_only_no_camera_access",
    }
    assert report["robot_config"]["vlm"] == {
        "mode": "local",
        "configured_model_id": None,
        "effective_model_id": str(vlm_cache),
        "environment_override": True,
        "model_directory_exists": True,
        "scope": "path_presence_only_no_cuda_model_load",
    }
    assert report["robot_ready"] is False
    assert report["xy_estimator"] == "vlm"
    assert report["same_trial_alignment_source"] == "endpoint"
    with pytest.raises(ValueError, match="needs the SAM half-ellipse"):
        live_runtime.inspect_live_inputs(
            launch_config_path=launch_path,
            endpoint_catalog_path=catalog_path,
            robot_config_path=robot_path,
            xy_estimator="vlm",
            same_trial_alignment_source="partial_shape")

    distributed = json.loads(robot_path.read_text(encoding="utf-8"))
    worker = {
        "host": "capture4@192.0.2.4", "ssh_port": 77,
        "python": "/home/capture4/python",
        "model_dir": "/home/capture4/model",
        "worker_root": "/home/capture4/qwen_worker",
    }
    distributed["vlm"] = {
        "mode": "distributed", "worker_root": "/home/hyunsu/qwen_worker",
        "workers": {camera: worker for camera in ("100", "200", "300", "400")},
    }
    robot_path.write_text(json.dumps(distributed), encoding="utf-8")
    distributed_report = live_runtime.inspect_live_inputs(
        launch_config_path=launch_path, endpoint_catalog_path=catalog_path,
        robot_config_path=robot_path)
    assert distributed_report["robot_config"]["vlm"] == {
        "mode": "distributed", "camera_count": 4, "host_count": 1,
        "workers": distributed["vlm"]["workers"],
        "scope": "configuration_only_no_ssh_or_model_load",
    }

    sam_python = tmp_path / "sam_python"
    sam_python.write_text("#!/bin/sh\n", encoding="utf-8")
    sam_python.chmod(0o755)
    sam_checkpoint = tmp_path / "sam.pt"
    sam_checkpoint.write_bytes(b"saved model placeholder")
    monkeypatch.setenv("PRECISION_SAM_PYTHON", str(sam_python))
    monkeypatch.setenv("PRECISION_SAM_CHECKPOINT", str(sam_checkpoint))
    sam_report = live_runtime.inspect_live_inputs(
        launch_config_path=launch_path, endpoint_catalog_path=catalog_path,
        robot_config_path=robot_path, xy_estimator="sam_half_ellipse",
        same_trial_alignment_source="partial_shape")
    assert sam_report["xy_estimator"] == "sam_half_ellipse"
    assert sam_report["same_trial_alignment_source"] == "partial_shape"
    assert sam_report["sam_roi_inputs"]["checkpoint"] == str(sam_checkpoint)
    assert sam_report["sam_roi_inputs"]["checkpoint_size_bytes"] == len(
        b"saved model placeholder")
    assert sam_report["robot_ready"] is False
    sam_checkpoint.unlink()
    with pytest.raises(FileNotFoundError, match="SAM3 checkpoint"):
        live_runtime.inspect_live_inputs(
            launch_config_path=launch_path, endpoint_catalog_path=catalog_path,
            robot_config_path=robot_path, xy_estimator="sam_half_ellipse")


def test_static_preflight_rejects_embedded_path_outside_allowed_nas(
        monkeypatch, tmp_path):
    launch = tmp_path / "launch.json"
    catalog = tmp_path / "catalog.json"
    launch.write_text(
        '{"shared_root":"/mnt/paradex2/another_user/assets"}\n',
        encoding="utf-8")
    catalog.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("PRECISION_NAS_MOUNT_ROOT", "/mnt/paradex2")
    monkeypatch.setenv("PRECISION_ALLOWED_NAS_ROOT", "/mnt/paradex2/hyunsu")
    with pytest.raises(ValueError, match=(
            "launch_config:shared_root=.*/another_user/assets")):
        live_runtime.inspect_live_inputs(
            launch_config_path=launch,
            endpoint_catalog_path=catalog)


def test_static_preflight_rejects_legacy_autodex_asset_reference(
        monkeypatch, tmp_path):
    launch = tmp_path / "launch.json"
    catalog = tmp_path / "catalog.json"
    launch.write_text(
        '{"shared_root":"/home/robot/shared_data/AutoDex"}\n',
        encoding="utf-8")
    catalog.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("PRECISION_NAS_MOUNT_ROOT", "/mnt/paradex2")
    monkeypatch.setenv("PRECISION_ALLOWED_NAS_ROOT", "/mnt/paradex2/hyunsu")
    monkeypatch.setenv(
        "PRECISION_LEGACY_ASSET_ROOTS",
        "/home/hyunsu/shared_data/AutoDex:/home/robot/shared_data/AutoDex")
    with pytest.raises(ValueError, match="legacy AutoDex asset root"):
        live_runtime.inspect_live_inputs(
            launch_config_path=launch,
            endpoint_catalog_path=catalog)


def test_stage_module_path_check_does_not_execute_package(monkeypatch, tmp_path):
    package = tmp_path / "robot_pc_package"
    package.mkdir()
    (package / "__init__.py").write_text(
        "raise RuntimeError('package must not run in static preflight')\n",
        encoding="utf-8")
    (package / "stages.py").write_text(
        "raise RuntimeError('stage module must not run in static preflight')\n",
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert live_runtime._stage_module_on_path(
        "robot_pc_package.stages:configure") is True
    assert "robot_pc_package" not in sys.modules
    assert "robot_pc_package.stages" not in sys.modules


def test_integration_is_complete_and_closed_after_session(monkeypatch, tmp_path):
    monkeypatch.setattr(live_runtime, "load_session_launch", lambda _path:
                        SimpleNamespace(mode=SimpleNamespace(family="cylinder")))
    class ClearView:
        pass

    monkeypatch.setattr(live_runtime, "ClearViewForPerception", ClearView)
    closed = []
    order = []
    warmup_started = []
    early_warmup = []
    module = ModuleType("test_robot_integration")

    def factory(options):
        assert options.enable_robot_motion is True
        assert options.launch_snapshot.mode.family == "cylinder"

        def components(live):
            return [SimpleNamespace(
                live=live,
                handlers=lambda: {name: lambda *_: None for name in _LIVE_ACTIONS})]

        def begin_warmup(live):
            warmup_started.append(live)
            future = Future()
            future.set_result(None)
            return future

        return live_runtime.LiveRuntimeIntegration(
            ClearView(), components,
            lambda: (closed.append(True), order.append("close")),
            begin_warmup, begin_pre_socket_warmup=lambda:
            early_warmup.append(True))

    module.factory = factory
    monkeypatch.setitem(sys.modules, module.__name__, module)
    live = SimpleNamespace()
    result = SimpleNamespace(status="success")

    def run(**kwargs):
        kwargs["begin_pre_socket_warmup"]()
        handlers = kwargs["build_handlers"](live)
        assert set(handlers) == _LIVE_ACTIONS
        assert warmup_started == [live]
        assert early_warmup == [True]
        handlers["capture_fresh_key"](None, None)
        assert kwargs["init_ports"] == (15006, 15007, 16893)
        return result

    monkeypatch.setattr(live_runtime, "run_live_precision_session", run)
    options = live_runtime.RunLiveOptions(
        tmp_path / "launch.json", tmp_path / "catalog.json",
        tmp_path / "run", enable_robot_motion=True,
        init_ports=(15006, 15007, 16893))
    assert live_runtime.run_integrated_live_session(
        options, integration_spec="test_robot_integration:factory",
        on_result=lambda saved: order.append(("result", saved))) is result
    assert closed == [True]
    assert order == [("result", result), "close"]


@pytest.mark.parametrize("interrupt_cleanup", [False, True])
def test_cli_saves_completed_action_before_integration_cleanup(
        monkeypatch, tmp_path, interrupt_cleanup):
    output = tmp_path / "run"
    monkeypatch.delenv("PRECISION_TIMING_LOCAL_ROOT", raising=False)

    def interrupted(options, *, integration_spec, on_result):
        assert integration_spec == "test:factory"
        assert options.same_trial_axial_fallback_depth_m == pytest.approx(.0075)
        output.mkdir()
        completed = SimpleNamespace(
            status="success", to_record=lambda: {"status": "success"})
        on_result(completed)
        if interrupt_cleanup:
            raise KeyboardInterrupt
        return completed

    monkeypatch.setattr(run_live, "run_integrated_live_session", interrupted)
    arguments = [
        "--launch-config", str(tmp_path / "launch.json"),
        "--endpoint-catalog", str(tmp_path / "catalog.json"),
        "--integration", "test:factory", "--enable-robot-motion",
        "--init-port-mask", "15006", "--init-port-pose", "15007",
        "--init-port-cmd", "16893", "--output-dir", str(output),
        "--same-trial-axial-fallback-depth-mm", "7.5",
    ]
    if interrupt_cleanup:
        with pytest.raises(KeyboardInterrupt):
            run_live.main(arguments)
    else:
        assert run_live.main(arguments) == 0
    saved = json.loads((output / "action_loop_result.json").read_text())
    assert saved["status"] == "success"
    assert saved["run_output_dir"] == str(output)


def test_skip_labeling_overrides_manual_profile_before_handlers(
        monkeypatch, tmp_path):
    output = tmp_path / "run"
    monkeypatch.delenv("PRECISION_TIMING_LOCAL_ROOT", raising=False)
    monkeypatch.setenv("PRECISION_SKIP_LABELING", "1")

    def run(options, *, integration_spec, on_result):
        assert integration_spec == "test:factory"
        assert options.label_mode == "vlm_only"
        assert options.annotator is None
        output.mkdir()
        completed = SimpleNamespace(
            status="success", to_record=lambda: {"status": "success"})
        on_result(completed)
        return completed

    monkeypatch.setattr(run_live, "run_integrated_live_session", run)
    assert run_live.main([
        "--launch-config", str(tmp_path / "launch.json"),
        "--endpoint-catalog", str(tmp_path / "catalog.json"),
        "--integration", "test:factory", "--enable-robot-motion",
        "--init-port-mask", "15006", "--init-port-pose", "15007",
        "--init-port-cmd", "16893", "--output-dir", str(output),
        "--label-mode", "manual", "--annotator", "ignored",
    ]) == 0


def test_integration_refuses_motion_without_opt_in_or_missing_handlers(
        monkeypatch, tmp_path):
    monkeypatch.setattr(live_runtime, "load_session_launch", lambda _path:
                        SimpleNamespace(mode=SimpleNamespace(family="cylinder")))
    options = live_runtime.RunLiveOptions(
        tmp_path / "launch.json", tmp_path / "catalog.json",
        tmp_path / "run")
    with pytest.raises(PermissionError, match="opt-in"):
        live_runtime.run_integrated_live_session(
            options, integration_spec="missing:factory")
    with pytest.raises(ValueError, match="nonnegative"):
        live_runtime.run_integrated_live_session(
            live_runtime.RunLiveOptions(
                options.launch_config_path, options.endpoint_catalog_path,
                options.run_output_dir, max_xy_retries=-1,
                enable_robot_motion=True),
            integration_spec="missing:factory")

    class ClearView:
        pass

    monkeypatch.setattr(live_runtime, "ClearViewForPerception", ClearView)
    closed = []
    module = ModuleType("incomplete_robot_integration")
    module.factory = lambda _: live_runtime.LiveRuntimeIntegration(
        ClearView(),
        lambda live: [SimpleNamespace(
            live=live,
            handlers=lambda: {"capture_fresh_key": lambda *_: None})],
        lambda: closed.append(True))
    monkeypatch.setitem(sys.modules, module.__name__, module)

    def run(**kwargs):
        kwargs["build_handlers"](SimpleNamespace())

    monkeypatch.setattr(live_runtime, "run_live_precision_session", run)
    with pytest.raises(ValueError, match="unconfigured actions"):
        live_runtime.run_integrated_live_session(
            live_runtime.RunLiveOptions(
                options.launch_config_path, options.endpoint_catalog_path,
                options.run_output_dir, enable_robot_motion=True),
            integration_spec="incomplete_robot_integration:factory")
    assert closed == [True]


def test_square_live_mode_stops_before_constructing_robot_integration(
        monkeypatch, tmp_path):
    monkeypatch.setattr(live_runtime, "load_session_launch", lambda _path:
                        SimpleNamespace(mode=SimpleNamespace(family="square")))
    monkeypatch.setattr(live_runtime, "load_runtime_integration", lambda *_a:
                        pytest.fail("square must not construct robot adapter"))
    options = live_runtime.RunLiveOptions(
        tmp_path / "launch.json", tmp_path / "catalog.json",
        tmp_path / "run", enable_robot_motion=True)
    with pytest.raises(ValueError, match="cylinder mode only"):
        live_runtime.run_integrated_live_session(
            options, integration_spec="ignored:factory")


def test_static_preflight_launch_stops_before_robot_integration(
        monkeypatch, tmp_path):
    monkeypatch.setattr(live_runtime, "load_session_launch", lambda _path:
                        SimpleNamespace(mode=SimpleNamespace(family="cylinder"),
                                        execution_scope="static_preflight_only"))
    monkeypatch.setattr(live_runtime, "load_runtime_integration", lambda *_a:
                        pytest.fail("static launch opened robot integration"))
    options = live_runtime.RunLiveOptions(
        tmp_path / "launch.json", tmp_path / "catalog.json",
        tmp_path / "run", enable_robot_motion=True)
    with pytest.raises(PermissionError, match="static preflight"):
        live_runtime.run_integrated_live_session(
            options, integration_spec="ignored:factory")


def test_cylinder_live_rejects_legacy_label_route_before_robot_integration(
        monkeypatch, tmp_path):
    monkeypatch.setattr(live_runtime, "load_runtime_integration", lambda *_a:
                        pytest.fail("legacy label must not construct robot adapter"))
    options = live_runtime.RunLiveOptions(
        tmp_path / "launch.json", tmp_path / "catalog.json",
        tmp_path / "run", label_mode="evidence_fused",
        enable_robot_motion=True)
    with pytest.raises(ValueError, match="vlm_only or manual"):
        live_runtime.run_integrated_live_session(
            options, integration_spec="ignored:factory")


@pytest.mark.parametrize("weight", [0.0, -0.1, float("nan")])
def test_invalid_xy_weight_is_rejected_before_robot_integration(
        monkeypatch, tmp_path, weight):
    monkeypatch.setattr(live_runtime, "load_runtime_integration", lambda *_a:
                        pytest.fail("bad gain must not construct robot adapter"))
    options = live_runtime.RunLiveOptions(
        tmp_path / "launch.json", tmp_path / "catalog.json",
        tmp_path / "run", xy_update_weight=weight, enable_robot_motion=True)
    with pytest.raises(ValueError, match="XY update weight"):
        live_runtime.run_integrated_live_session(
            options, integration_spec="ignored:factory")


@pytest.mark.parametrize("depth", [0.0, -0.1, float("nan")])
def test_invalid_same_trial_axial_fallback_is_rejected_before_robot_integration(
        monkeypatch, tmp_path, depth):
    monkeypatch.setattr(live_runtime, "load_runtime_integration", lambda *_a:
                        pytest.fail("bad fallback must not construct robot adapter"))
    options = live_runtime.RunLiveOptions(
        tmp_path / "launch.json", tmp_path / "catalog.json",
        tmp_path / "run", same_trial_axial_fallback_depth_m=depth,
        enable_robot_motion=True)
    with pytest.raises(ValueError, match="axial fallback depth"):
        live_runtime.run_integrated_live_session(
            options, integration_spec="ignored:factory")
