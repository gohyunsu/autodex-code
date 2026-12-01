#!/usr/bin/env python3
"""Continue upright insertion at random, IK-preflighted key positions.

Each accepted position is repeated exactly three times.  The socket stays at
its proprioception experiment location; the ordinary campaign runner freshly
checks it before every trial and invokes the commissioned relocation chain
only when its measured XY leaves the configured layout tolerance.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from precision_insertion.campaign_replay import write_position_catalog


HERE = Path(__file__).resolve().parent
SCHEMA = "precision_insertion_zerodex_campaign_v2"
CANDIDATE = "table/0/000"
CUROBO_EXTENSIONS = {
    "kinematics_fused_cu", "geom_cu", "tensor_step_cu",
    "lbfgs_step_cu", "line_search_cu",
}


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(
        payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)


def manifest(root: Path, *, position_index: int, sample_index: int,
             xy: tuple[float, float]) -> dict:
    tag = f"random_upright_p{position_index:04d}_s{sample_index:06d}"
    slots = []
    for repeat in range(1, 4):
        slots.append({
            "slot_index": repeat - 1,
            "position_id": f"random_{position_index:04d}",
            "grid_row": 0,
            "grid_column": 0,
            "target_center_xy_robot_m": [float(xy[0]), float(xy[1])],
            "pose_name": "upright",
            "repeat": repeat,
            "candidate_id": CANDIDATE,
            "campaign_tag": tag,
            "status": "pending",
            "launch_attempts": [],
        })
    now = time.time()
    return {
        "schema": SCHEMA,
        "campaign_tag": tag,
        "expected_trials": 3,
        "campaign_root": str(root),
        "created_at_s": now,
        "updated_at_s": now,
        "order": "random_ik_feasible_position_then_three_repeats",
        "grid": {"shape": [1, 1], "spacing_m": 0.0,
                 "center_xy_robot_m": [float(xy[0]), float(xy[1])]},
        "random_selection": {
            "position_index": position_index,
            "sample_index": sample_index,
            "selection_policy": "uniform_xy_then_full_fixed_grasp_preflight",
        },
        "poses": ["upright"],
        "repeats_per_pose": 3,
        "label_policy": "no_vlm_or_manual_labels_during_execution",
        "video_recording_policy": (
            "disabled_for_additional_random_positions; "
            "pose_correction_force_timing_artifacts_retained"),
        "force_policy": (
            "force_limit_exceeded_recorded_separately_release_and_continue"),
        "socket_policy": (
            "fresh_pretrial_measurement_relocate_to_proprio_nominal_if_needed"),
        "candidate_policy": {"upright": CANDIDATE,
                             "fixed_within_pose": True},
        "slots": slots,
    }


def load_state(path: Path, *, seed: int, bounds: list[float]) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema": "precision_insertion_random_upright_continuation_v1",
        "created_at_s": time.time(),
        "seed": seed,
        "bounds_xy_robot_m": bounds,
        "next_sample_index": 0,
        "next_position_index": 0,
        "active_campaign": None,
        "accepted_positions": [],
        "rejected_samples": [],
    }


def sample_xy(seed: int, sample_index: int,
              bounds: list[float]) -> tuple[float, float]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, sample_index]))
    return (float(rng.uniform(bounds[0], bounds[1])),
            float(rng.uniform(bounds[2], bounds[3])))


def clear_orphaned_curobo_locks() -> list[str]:
    """Remove only cuRobo build locks with no process in the build directory."""
    cache = Path.home() / ".cache" / "torch_extensions"
    if not cache.is_dir():
        return []
    process_cwds = set()
    for cwd in Path("/proc").glob("[0-9]*/cwd"):
        try:
            process_cwds.add(cwd.resolve())
        except (FileNotFoundError, PermissionError):
            continue
    cleared = []
    for lock in cache.glob("*/**/lock"):
        if lock.parent.name not in CUROBO_EXTENSIONS:
            continue
        if lock.parent.resolve() in process_cwds:
            continue
        try:
            lock.unlink()
        except FileNotFoundError:
            continue
        cleared.append(str(lock))
    return cleared


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--system-profile", type=Path, required=True)
    parser.add_argument("--endpoint-catalog", type=Path, required=True)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--source-session", type=Path, required=True)
    parser.add_argument("--source-measured-start-state", type=Path,
                        required=True)
    parser.add_argument("--source-preflight-report", type=Path, required=True)
    parser.add_argument("--socket-nominal-calibration", type=Path,
                        required=True)
    parser.add_argument("--socket-relocation-target-calibration", type=Path,
                        required=True)
    parser.add_argument("--socket-relocation-robot-config", type=Path,
                        required=True)
    parser.add_argument("--socket-relocation-threshold-mm", type=float,
                        default=10.0)
    parser.add_argument("--x-min", type=float, default=0.3151449600107722)
    parser.add_argument("--x-max", type=float, default=0.5151449600107723)
    parser.add_argument("--y-min", type=float, default=-0.25473829462352987)
    parser.add_argument("--y-max", type=float, default=-0.05473829462352986)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--max-positions", type=int, default=0,
                        help="0 keeps selecting positions until stopped")
    parser.add_argument("--position-catalog", type=Path,
                        help="refresh this 1 mm replay-position catalog")
    parser.add_argument("--position-source-campaign", type=Path,
                        action="append", default=[],
                        help="fixed campaign included when refreshing catalog")
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    bounds = [args.x_min, args.x_max, args.y_min, args.y_max]
    if not (args.x_min < args.x_max and args.y_min < args.y_max):
        parser.error("random position bounds must have positive area")
    state_path = root / "state.json"
    state = load_state(state_path, seed=args.seed, bounds=bounds)
    if state["seed"] != args.seed or state["bounds_xy_robot_m"] != bounds:
        raise ValueError("resume seed/bounds differ from saved continuation")
    atomic_json(state_path, state)

    def refresh_position_catalog() -> None:
        if args.position_catalog is None:
            return
        write_position_catalog(
            args.position_catalog,
            fixed_campaigns=args.position_source_campaign,
            random_roots=[root], source_gap_mm=1)

    refresh_position_catalog()

    while (args.max_positions == 0 or
           state["next_position_index"] < args.max_positions):
        if (root / "STOP_AFTER_CURRENT_POSITION").exists():
            return 0
        active = state.get("active_campaign")
        if active is None:
            sample_index = int(state["next_sample_index"])
            position_index = int(state["next_position_index"])
            xy = sample_xy(args.seed, sample_index, bounds)
            campaign_root = (root / "positions" /
                             f"p{position_index:04d}_s{sample_index:06d}")
            # A user-service restart can interrupt the offline preflight before
            # it advances state.json. Keep that partial directory as evidence
            # and move to the next deterministic sample instead of failing on
            # mkdir(exist_ok=False) forever. This is resume bookkeeping only;
            # it does not introduce another acceptance or safety threshold.
            while campaign_root.exists():
                cleared_locks = clear_orphaned_curobo_locks()
                state["rejected_samples"].append({
                    "sample_index": sample_index,
                    "xy_robot_m": list(xy),
                    "campaign_root": str(campaign_root),
                    "reason": "interrupted_preflight_directory",
                    "cleared_orphaned_curobo_locks": cleared_locks,
                })
                sample_index += 1
                state["next_sample_index"] = sample_index
                atomic_json(state_path, state)
                xy = sample_xy(args.seed, sample_index, bounds)
                campaign_root = (root / "positions" /
                                 f"p{position_index:04d}_s{sample_index:06d}")
            campaign_root.mkdir(parents=True, exist_ok=False)
            atomic_json(campaign_root / "campaign.json", manifest(
                campaign_root, position_index=position_index,
                sample_index=sample_index, xy=xy))
            preflight = campaign_root / "preflight"
            preflight_command = [
                sys.executable, str(HERE / "preflight_upright_campaign_grid.py"),
                "--campaign", str(campaign_root / "campaign.json"),
                "--shared-root", str(args.shared_root),
                "--session", str(args.source_session),
                "--catalog", str(args.endpoint_catalog),
                "--measured-start-state", str(args.source_measured_start_state),
                "--source-preflight-report", str(args.source_preflight_report),
                "--fixed-candidate", CANDIDATE, "--gap-mm", "1",
                "--output-dir", str(preflight),
            ]
            log = campaign_root / "preflight.log"
            preflight_env = dict(os.environ)
            preflight_env["PRECISION_END_EFFECTOR"] = "robotiq_2f85"
            with log.open("x", encoding="utf-8") as stream:
                completed = subprocess.run(
                    preflight_command, env=preflight_env, stdout=stream,
                    stderr=subprocess.STDOUT, text=True)
            state["next_sample_index"] = sample_index + 1
            if completed.returncode != 0:
                state["rejected_samples"].append({
                    "sample_index": sample_index,
                    "xy_robot_m": list(xy),
                    "campaign_root": str(campaign_root),
                    "preflight_exit_code": completed.returncode,
                })
                atomic_json(state_path, state)
                continue
            active = {
                "position_index": position_index,
                "sample_index": sample_index,
                "xy_robot_m": list(xy),
                "campaign_root": str(campaign_root),
                "selected_at_s": time.time(),
            }
            state["active_campaign"] = active
            atomic_json(state_path, state)

        campaign_root = Path(active["campaign_root"])
        command = [
            sys.executable, str(HERE / "run_81_trial_campaign.py"), "resume",
            "--campaign-root", str(campaign_root),
            "--system-profile", str(args.system_profile),
            "--endpoint-catalog", str(args.endpoint_catalog),
            "--no-archive-between-trials",
            "--no-video-recording",
            "--socket-nominal-calibration", str(args.socket_nominal_calibration),
            "--socket-relocation-target-calibration",
            str(args.socket_relocation_target_calibration),
            "--socket-relocation-threshold-mm",
            str(args.socket_relocation_threshold_mm),
            "--socket-relocation-robot-config",
            str(args.socket_relocation_robot_config),
            "--socket-relocation-shared-root", str(args.shared_root),
        ]
        log = campaign_root / "continuation_runner.log"
        with log.open("a", encoding="utf-8") as stream:
            completed = subprocess.run(
                command, stdout=stream, stderr=subprocess.STDOUT, text=True)
        if completed.returncode != 0:
            return completed.returncode
        manifest_record = json.loads(
            (campaign_root / "campaign.json").read_text(encoding="utf-8"))
        if manifest_record.get("status") != "complete":
            return 2
        state["accepted_positions"].append({
            **active, "completed_at_s": time.time(),
            "force_limit_exceeded": sum(
                slot.get("force_limit_exceeded") is True
                for slot in manifest_record["slots"]),
            "smooth_insertion": sum(
                slot.get("smooth_insertion") is True
                for slot in manifest_record["slots"]),
        })
        state["next_position_index"] = int(active["position_index"]) + 1
        state["active_campaign"] = None
        atomic_json(state_path, state)
        refresh_position_catalog()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
