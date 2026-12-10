#!/usr/bin/env python3
"""Preflight the fixed upright grasp at every unique campaign grid position.

This command issues no camera or robot command.  It reuses one measured socket
session, one measured clear-view robot state, the commissioned Robotiq catalog,
and the ordinary live trial planner.  Repeats share the same geometry, so each
unique grid position is planned once before its repeated campaign.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_ROOT = REPO_ROOT / "demo" / "precision-insertion"
# Match run_robot_pc.sh without requiring callers to reconstruct its private
# PYTHONPATH ordering.  The compatibility package is part of this demo and is
# required by AutoDex's cuRobo world helpers.
for dependency in reversed((
        REPO_ROOT / "autodex" / "planner" / "src",
        DEMO_ROOT / "compat", REPO_ROOT, DEMO_ROOT, REPO_ROOT / "src")):
    value = str(dependency)
    if value not in sys.path:
        sys.path.insert(0, value)

from precision_insertion.calibration import load_session_calibration
from precision_insertion.campaign_key_normalization import campaign_target_pose
from precision_insertion.config import select_mode
from precision_insertion.analytic_gripper import KEY_CENTER_LOCAL_M
from precision_insertion.assets import AssetPaths
from precision_insertion.geometry import validate_se3
from precision_insertion.path_audit import PathAuditLimits
from precision_insertion.planner_factory import new_offline_fr3_planner
from precision_insertion.table_surface import mesh_translation_z_on_support_plane
from precision_insertion.trial_preflight import (
    plan_fresh_key_trial,
    write_trial_preflight_artifacts,
)


SCHEMA = "precision_insertion_upright_grid_preflight_v1"
PASS_STATUS = "sampled_planning_pass"


def _relocate_source_upright_pose(
        *, source_report: dict, c2r: np.ndarray, center_xy_robot_m,
        shared_root: Path, mode, calibration,
) -> np.ndarray | None:
    """Move a measured successful upright pose to one campaign XY target.

    Live campaign execution always plans from the recaptured physical key pose.
    Replacing that pose with an exactly vertical synthetic cylinder can change
    the Franka IK branch even though axial roll is physically symmetric. Keep
    the measured successful rotation and only translate its CAD centre to the
    requested tabletop location. Older reports without a saved key pose retain
    the canonical fallback below.
    """
    raw = source_report.get("key_pose_world")
    if raw is None:
        return None
    source_world = validate_se3(
        np.asarray(raw, dtype=np.float64), name="source successful key pose")
    source_robot = validate_se3(
        np.linalg.inv(c2r) @ source_world,
        name="source successful T_robot_key")
    target = source_robot.copy()
    xy = np.asarray(center_xy_robot_m, dtype=np.float64)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("campaign centre XY must contain two finite values")
    center_offset = target[:3, :3] @ KEY_CENTER_LOCAL_M
    target[:2, 3] = xy - center_offset[:2]

    import trimesh
    mesh = trimesh.load_mesh(
        AssetPaths(Path(shared_root), mode).raw_mesh(mode.key_object),
        process=False)
    rotated = np.asarray(mesh.vertices) @ target[:3, :3].T
    target[2, 3] = mesh_translation_z_on_support_plane(
        rotated_vertices_robot=rotated,
        translation_xy_robot=target[:2, 3], calibration=calibration)
    return validate_se3(target, name="relocated source upright T_robot_key")


def _candidate_key(row: dict) -> tuple[str, str, str]:
    key = tuple(str(value) for value in row.get("key", ()))
    if len(key) != 3:
        raise ValueError("catalog candidate key must have three components")
    return key


def _fixed_candidate_attempted(catalog: dict,
                               fixed: str) -> tuple[tuple[str, str, str], ...]:
    selected = tuple(fixed.split("/"))
    if len(selected) != 3:
        raise ValueError("fixed candidate must be TYPE/SCENE/GRASP")
    keys = tuple(_candidate_key(row) for row in catalog["candidates"]
                 if row.get("eligible") is True)
    if selected not in keys:
        raise ValueError(f"fixed candidate is not eligible: {fixed}")
    return tuple(key for key in keys if key != selected)


def _grid_positions(manifest: dict) -> list[dict]:
    if manifest.get("poses") != ["upright"]:
        raise ValueError("grid preflight requires an upright-only campaign")
    rows = []
    seen = set()
    for slot in manifest["slots"]:
        position_id = slot["position_id"]
        if position_id in seen:
            continue
        seen.add(position_id)
        rows.append({
            "position_id": position_id,
            "grid_row": slot["grid_row"],
            "grid_column": slot["grid_column"],
            "center_xy_robot_m": slot["target_center_xy_robot_m"],
        })
    if not rows:
        raise ValueError("upright campaign must have at least one position")
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--measured-start-state", type=Path, required=True)
    parser.add_argument("--source-preflight-report", type=Path, required=True)
    parser.add_argument("--fixed-candidate", default="table/0/001")
    parser.add_argument(
        "--grasp-relation", type=Path,
        help=("physically verified key-to-gripper relation; when supplied, "
              "the preflight uses the same fixed grasp as live execution"))
    parser.add_argument(
        "--upright-adaptation", choices=("top_down_pad",),
        help="upright adaptation paired with --grasp-relation")
    parser.add_argument("--gap-mm", type=float, default=5.)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    if (args.grasp_relation is None) != (args.upright_adaptation is None):
        parser.error(
            "--grasp-relation and --upright-adaptation must be supplied together")
    if args.grasp_relation is not None:
        relation = args.grasp_relation.expanduser().resolve()
        if not relation.is_file():
            parser.error(f"grasp relation does not exist: {relation}")
        os.environ["PRECISION_ANALYTIC_GRASP_RELATION"] = str(relation)
        os.environ["PRECISION_SAVED_GRASP_UPRIGHT_ADAPTATION"] = (
            args.upright_adaptation)

    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    manifest = json.loads(args.campaign.read_text(encoding="utf-8"))
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    source_report = json.loads(
        args.source_preflight_report.read_text(encoding="utf-8"))
    measured = json.loads(
        args.measured_start_state.read_text(encoding="utf-8"))
    mode = select_mode("cylinder", args.gap_mm)
    shared_root = args.shared_root.expanduser().resolve()
    calibration = load_session_calibration(
        args.session, mode=mode, shared_root=shared_root)
    limits = PathAuditLimits(**source_report["limits"])
    limits.validate()
    start_q = np.asarray(measured["full_q"], dtype=np.float64)
    if start_q.shape != (8,) or not np.isfinite(start_q).all():
        raise ValueError("measured Robotiq start state must contain eight joints")
    attempted = _fixed_candidate_attempted(catalog, args.fixed_candidate)
    c2r = np.asarray(calibration.record["c2r"], dtype=np.float64)
    reference_robot = _relocate_source_upright_pose(
        source_report=source_report, c2r=c2r,
        center_xy_robot_m=(0., 0.), shared_root=shared_root, mode=mode,
        calibration=calibration)
    socket_times = [float(row["timestamp_s"])
                    for row in calibration.record["socket_observations"]]
    reference_timestamp_s = max(
        float(measured["sample_timestamp_s"]), max(socket_times) + 1.)
    planner = new_offline_fr3_planner(shared_root=shared_root, mode=mode)

    rows = []
    for index, grid in enumerate(_grid_positions(manifest)):
        folder = output / grid["position_id"]
        folder.mkdir()
        log = folder / "planner.log"
        started = time.time()
        try:
            target_robot = _relocate_source_upright_pose(
                source_report=source_report, c2r=c2r,
                center_xy_robot_m=grid["center_xy_robot_m"],
                shared_root=shared_root, mode=mode,
                calibration=calibration)
            pose_source = "source_successful_measured_upright"
            if target_robot is None:
                _, target_robot = campaign_target_pose(
                    shared_root=shared_root, mode=mode,
                    calibration=calibration, pose_name="upright",
                    center_xy_robot_m=tuple(grid["center_xy_robot_m"]))
                pose_source = "canonical_upright_fallback"
            target_world = c2r @ target_robot
            with log.open("w", encoding="utf-8") as stream:
                with redirect_stdout(stream), redirect_stderr(stream):
                    result = plan_fresh_key_trial(
                        planner=planner, mode=mode, shared_root=shared_root,
                        calibration=calibration, catalog=catalog,
                        key_pose_world=target_world,
                        key_observation_id=(
                            f"upright_grid_preflight_{grid['position_id']}"),
                        key_capture_timestamp_s=reference_timestamp_s,
                        live_start_q=start_q,
                        start_q_acquisition_timestamp_s=reference_timestamp_s,
                        max_key_state_skew_s=.1, limits=limits,
                        max_pose_error_deg=10., axial_waypoint_step_m=.005,
                        attempted=attempted, max_candidate_attempts=1)
            artifact = write_trial_preflight_artifacts(result, folder / "plan")
            rows.append({
                **grid, "status": result.status,
                "ik_path_available": result.status == PASS_STATUS,
                "candidate_id": args.fixed_candidate,
                "preflight_key_pose_source": pose_source,
                "report": str(artifact / "report.json"),
                "elapsed_s": time.time() - started,
            })
        except Exception as exc:
            rows.append({
                **grid, "status": "planner_exception",
                "ik_path_available": False,
                "candidate_id": args.fixed_candidate,
                "error_type": type(exc).__name__, "error": str(exc),
                "traceback": traceback.format_exc(),
                "elapsed_s": time.time() - started,
            })
    report = {
        "schema": SCHEMA,
        "created_at_s": time.time(),
        "scope": "offline_ik_and_path_preflight_no_camera_or_robot_command",
        "campaign_manifest": str(args.campaign.expanduser().resolve()),
        "source_session": str(args.session.expanduser().resolve()),
        "source_measured_start_state": str(
            args.measured_start_state.expanduser().resolve()),
        "source_preflight_report": str(
            args.source_preflight_report.expanduser().resolve()),
        "fixed_candidate": args.fixed_candidate,
        "grasp_relation": (
            str(args.grasp_relation.expanduser().resolve())
            if args.grasp_relation is not None else None),
        "upright_adaptation": args.upright_adaptation,
        "source_key_pose_available": reference_robot is not None,
        "positions_total": len(rows),
        "positions_passed": sum(row["ik_path_available"] for row in rows),
        "all_positions_passed": all(
            row["ik_path_available"] for row in rows),
        "positions": rows,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "positions_total": report["positions_total"],
        "positions_passed": report["positions_passed"],
        "all_positions_passed": report["all_positions_passed"],
        "report": str(output / "report.json"),
    }, indent=2))
    return 0 if report["all_positions_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
