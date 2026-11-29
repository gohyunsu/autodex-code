import importlib.util
import json
from pathlib import Path


def _module():
    source = (Path(__file__).resolve().parents[1] /
              "materialize_zerodex_local_runtime.py")
    spec = importlib.util.spec_from_file_location("local_runtime", source)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_materializer_dereferences_and_rebinds_live_assets(tmp_path, monkeypatch):
    project = tmp_path / "nas/hyunsu/precision_insertion"
    source = project / "runtime/active_shared_data"
    assets = project / "assets/shared_data"
    stage = source / "AutoDex/precision_insertion/zerodex_capture4"
    stage.mkdir(parents=True)
    calibration = assets / "calibration"
    calibration.mkdir(parents=True)
    (calibration / "C2R.npy").write_bytes(b"c2r")
    (stage / "calibration").symlink_to(calibration)
    (stage / "launch.json").write_text(json.dumps({
        "shared_root": str(source),
        "calib_dir": str(stage / "calibration"),
    }), encoding="utf-8")
    (stage / "franka_runtime.json").write_text(json.dumps({
        "vlm": {"model_id": str(
            assets / "AutoDex/models/Qwen3-VL-2B-Instruct")},
        "held_motion_monitor": {"daemon_binary_path": str(
            stage / "robot_deps/franka_daemon/build/franka_daemon")},
    }), encoding="utf-8")
    for relative in (
            "object_processing/key",
            "AutoDex/candidates/robotiq_2f85/v8/precision_key_cylinder_r15_h80",
            "AutoDex/scene/robotiq_2f85/precision_key_cylinder_r15_h80",
            "AutoDex/precision_insertion/fixtures/f"):
        folder = assets / relative
        folder.mkdir(parents=True)
        (folder / "asset.json").write_text(json.dumps({
            "shared_root": str(source)}), encoding="utf-8")
    (source / "object_processing").symlink_to(assets / "object_processing")
    (source / "AutoDex/candidates").parent.mkdir(parents=True, exist_ok=True)
    (source / "AutoDex/candidates").symlink_to(assets / "AutoDex/candidates")
    (source / "AutoDex/scene").symlink_to(assets / "AutoDex/scene")
    (source / "AutoDex/precision_insertion/fixtures").symlink_to(
        assets / "AutoDex/precision_insertion/fixtures")
    for object_name in ("precision_key_cylinder_r15_h80",
                        "precision_socket_cylinder_gap_05mm"):
        folder = (assets / "AutoDex/foundpose_assets" / object_name /
                  "object_repre/v1" / object_name / "1")
        folder.mkdir(parents=True)
        (folder / "repre.pth").write_bytes(object_name.encode())

    local = tmp_path / "local"
    qwen = local / "cache/Qwen3-VL-2B-Instruct"
    qwen.mkdir(parents=True)
    sam = local / "cache/sam3.pt"
    sam.write_bytes(b"sam")
    daemon = local / "bin/franka_daemon"
    daemon.parent.mkdir(parents=True)
    daemon.write_bytes(b"daemon")
    destination = local / "runtime/active_shared_data"
    monkeypatch.setenv("PRECISION_NAS_MOUNT_ROOT", str(tmp_path / "nas"))
    monkeypatch.setenv("PRECISION_NAS_PROJECT_ROOT", str(project))

    report = _module().materialize(
        source_shared=source, destination_shared=destination,
        qwen_model=qwen, sam_checkpoint=sam, daemon_binary=daemon)
    launch = json.loads((destination / "AutoDex/precision_insertion/"
                         "zerodex_capture4/launch.json").read_text())
    runtime = json.loads((destination / "AutoDex/precision_insertion/"
                          "zerodex_capture4/franka_runtime.json").read_text())
    assert launch["shared_root"] == str(destination)
    assert Path(launch["calib_dir"]).is_dir()
    assert runtime["vlm"]["model_id"] == str(qwen)
    assert runtime["held_motion_monitor"]["daemon_binary_path"] == str(daemon)
    assert not any(path.is_symlink() for path in destination.rglob("*"))
    assert report["live_policy"] == "nas_not_used_after_materialization"
    assert report["foundpose_objects"] == [
        "precision_key_cylinder_r15_h80",
        "precision_socket_cylinder_gap_05mm",
    ]
