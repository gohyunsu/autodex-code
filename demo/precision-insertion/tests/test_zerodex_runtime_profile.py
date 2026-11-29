from pathlib import Path
import os
import subprocess


def test_machine_profile_defaults_to_saved_board_free_table_plane(tmp_path):
    demo = Path(__file__).resolve().parents[1]
    profile = demo / "config/zerodex_capture4.env.sh"
    command = (
        f"source {profile}; "
        "printf '%s\\n' \"$PRECISION_TABLE_PLANE_CONFIG\"")
    completed = subprocess.run(
        ["bash", "-c", command], env={**os.environ, "HOME": str(tmp_path)},
        check=True, capture_output=True, text=True)

    assert completed.stdout.strip() == str(
        tmp_path / "precision_insertion_project/calibration/table_plane/"
        "current/table_plane.json")


def test_machine_profile_keeps_live_outputs_local(tmp_path):
    demo = Path(__file__).resolve().parents[1]
    profile = demo / "config/zerodex_capture4.env.sh"
    command = (
        f"source {profile}; "
        "printf '%s\n%s\n%s\n' \"$PRECISION_RUN_OUTPUT_ROOT\" "
        "\"$PRECISION_RECORDING_RECEIPT_ROOT\" \"$PRECISION_DEV_ROOT\"")
    environment = {**os.environ, "HOME": str(tmp_path)}
    for name in ("PRECISION_RUN_OUTPUT_ROOT",
                 "PRECISION_RECORDING_RECEIPT_ROOT", "PRECISION_DEV_ROOT",
                 "PRECISION_LOCAL_PROJECT_ROOT"):
        environment.pop(name, None)
    completed = subprocess.run(
        ["bash", "-c", command], env=environment,
        check=True, capture_output=True, text=True)
    project = tmp_path / "precision_insertion_project"
    assert completed.stdout.splitlines() == [
        str(project / "runs/zerodex_capture4"),
        str(project / "runs/zerodex_capture4/_recording_receipts"),
        str(project / "local_runtime/development/zerodex_capture4"),
    ]


def test_machine_profile_never_falls_back_to_nas_for_live_inputs(tmp_path):
    demo = Path(__file__).resolve().parents[1]
    profile = demo / "config/zerodex_capture4.env.sh"
    command = (
        f"source {profile}; "
        "printf '%s\n%s\n%s\n%s\n%s\n' \"$PRECISION_SHARED_ROOT\" "
        "\"$PRECISION_SAM_CHECKPOINT\" \"$PRECISION_VLM_MODEL_ID\" "
        "\"$PRECISION_REQUIRE_LOCAL_RUNTIME_INPUTS:$PRECISION_REQUIRE_LOCAL_RUNTIME_WRITES\" "
        "\"$PRECISION_LIVE_LOCAL_ONLY\"")
    environment = {**os.environ, "HOME": str(tmp_path)}
    for name in ("PRECISION_SHARED_ROOT", "PRECISION_SAM_CHECKPOINT",
                 "PRECISION_VLM_MODEL_ID", "PRECISION_LOCAL_PROJECT_ROOT"):
        environment.pop(name, None)
    completed = subprocess.run(
        ["bash", "-c", command], env=environment,
        check=True, capture_output=True, text=True)
    project = tmp_path / "precision_insertion_project"
    assert completed.stdout.splitlines() == [
        str(project / "runtime/active_shared_data"),
        str(project / "cache/models/sam3.pt"),
        str(project / "cache/models/Qwen3-VL-2B-Instruct"),
        "1:1",
        "1",
    ]


def test_machine_profile_uses_capture4_nvme_for_live_fallbacks(tmp_path):
    demo = Path(__file__).resolve().parents[1]
    profile = demo / "config/zerodex_capture4.env.sh"
    command = (
        f"source {profile}; "
        "printf '%s\n' \"$PRECISION_CAPTURE4_RUNTIME_ROOT\"")
    environment = {**os.environ, "HOME": str(tmp_path)}
    for name in ("PRECISION_CAPTURE4_ADAPTER_DIR",
                 "PRECISION_CAPTURE4_RUNTIME_ROOT"):
        environment.pop(name, None)
    completed = subprocess.run(
        ["bash", "-c", command], env=environment,
        check=True, capture_output=True, text=True)
    assert completed.stdout.strip() == str(
        Path("/home/capture4/precision_insertion_capture4_20261027") /
        "local_runtime/main_mirror")


def test_mvgotrack_experiment_replaces_generic_alignment_defaults(tmp_path):
    demo = Path(__file__).resolve().parents[1]
    machine = demo / "config/zerodex_capture4.env.sh"
    experiment = (demo / "config/experiments" /
                  "mvgotrack_axis_alignment_capture4.env.sh")
    command = (
        f"source {machine}; source {experiment}; "
        "printf '%s:%s\\n' \"$PRECISION_SAME_TRIAL_XY_TOLERANCE_MM\" "
        "\"$PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG\"")
    environment = {**os.environ, "HOME": str(tmp_path)}
    for name in ("PRECISION_SAME_TRIAL_XY_TOLERANCE_MM",
                 "PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG",
                 "PRECISION_MVGOTRACK_XY_TOLERANCE_MM",
                 "PRECISION_MVGOTRACK_AXIS_TOLERANCE_DEG"):
        environment.pop(name, None)
    completed = subprocess.run(
        ["bash", "-c", command], env=environment,
        check=True, capture_output=True, text=True)
    assert completed.stdout.strip() == "1.5:1"


def test_mvgotrack_experiment_accepts_explicit_tolerances(tmp_path):
    demo = Path(__file__).resolve().parents[1]
    machine = demo / "config/zerodex_capture4.env.sh"
    experiment = (demo / "config/experiments" /
                  "mvgotrack_axis_alignment_capture4.env.sh")
    command = (
        f"source {machine}; source {experiment}; "
        "printf '%s:%s\\n' \"$PRECISION_SAME_TRIAL_XY_TOLERANCE_MM\" "
        "\"$PRECISION_SAME_TRIAL_AXIS_TOLERANCE_DEG\"")
    environment = {
        **os.environ,
        "HOME": str(tmp_path),
        "PRECISION_MVGOTRACK_XY_TOLERANCE_MM": "1.2",
        "PRECISION_MVGOTRACK_AXIS_TOLERANCE_DEG": "0.8",
    }
    completed = subprocess.run(
        ["bash", "-c", command], env=environment,
        check=True, capture_output=True, text=True)
    assert completed.stdout.strip() == "1.2:0.8"
