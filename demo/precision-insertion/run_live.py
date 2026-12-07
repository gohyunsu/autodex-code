#!/usr/bin/env python3
"""Run one independent precision-insertion session with an integration module.

This CLI is intentionally opt-in for robot motion. It calls the demo-local
session loop, not stock run_pipeline.py or run_auto.py. The integration module
supplies commissioned robot/camera adapters and all ten action components.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import time


_PROCESS_STARTED_NS = time.perf_counter_ns()

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
for module_root in (str(REPO_ROOT), str(SRC_DIR), str(DEMO_DIR)):
    if module_root not in sys.path:
        sys.path.insert(0, module_root)


# Match AutoDex run_auto.py's quiet_curobo() before importing live modules.
# Child cuRobo loggers propagate through this parent, so a parent filter alone
# cannot silence their per-solve messages.
_curobo_logger = logging.getLogger("curobo")
_curobo_logger.setLevel(logging.WARNING)
_curobo_logger.propagate = False
_curobo_logger.addHandler(logging.NullHandler())

from precision_insertion.live_runtime import (  # noqa: E402
    RunLiveOptions, inspect_live_inputs, run_integrated_live_session,
)
from precision_insertion.config import select_mode  # noqa: E402
from precision_insertion.project_layout import (  # noqa: E402
    local_project_root, path_is_on_nas, runtime_json_namespace_report,
    runtime_namespace_report,
)
from precision_insertion.timing_profile import (  # noqa: E402
    profile_run, timed, timing_directory,
)


_EXP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def default_run_output(launch_config: Path, exp_name: str) -> Path:
    """Derive an output path; full launch validation runs inside the trace."""
    if not _EXP_NAME.fullmatch(exp_name):
        raise ValueError("exp name must be a single path-safe directory name")
    record = json.loads(Path(launch_config).read_text(encoding="utf-8"))
    if not isinstance(record, dict) or not isinstance(record.get("mode"), dict):
        raise ValueError("launch config needs an explicit socket/key mode")
    mode = select_mode(record["mode"].get("family"),
                       record["mode"].get("gap_mm"))
    project_runs = Path(os.environ.get(
        "PRECISION_RUN_OUTPUT_ROOT",
        str(local_project_root() / "runs/zerodex_capture4"))).expanduser()
    object_root = project_runs / exp_name / "inspire" / mode.key_object
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return object_root / "_pipeline_runs" / run_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-config", type=Path, required=True)
    parser.add_argument("--endpoint-catalog", type=Path, required=True)
    parser.add_argument("--exp-name", "--exp_name", default="precision-insertion",
                        help="experiment name (default: precision-insertion)")
    parser.add_argument("--output-dir", type=Path,
                        help="new run directory; ZeroDex defaults to local SSD")
    parser.add_argument("--integration",
                        help="importable robot/camera module:factory")
    parser.add_argument("--preflight", action="store_true",
                        help="validate static v8 inputs without cameras or robot")
    parser.add_argument("--robot-config", type=Path,
                        help="FR3 config for precision_insertion.franka_integration:factory")
    parser.add_argument("--init-port-mask", type=int)
    parser.add_argument("--init-port-pose", type=int)
    parser.add_argument("--init-port-cmd", type=int)
    parser.add_argument(
        "--max-xy-retries", type=int,
        help="optional cap on failed-trial XY advisories; default has no arbitrary count cap")
    parser.add_argument(
        "--xy-update-weight", type=float, default=1.0,
        help="gain applied to each failed-trial XY residual before adding to the next trial (default: 1.0)")
    parser.add_argument("--max-steps", type=int,
                        help="optional action-loop cap; default runs until success or a real stop decision")
    parser.add_argument("--label-mode", choices=(
        "vlm_only", "manual"), default="vlm_only",
        help="task labels: VLM only or interactive human with independent VLM evidence")
    parser.add_argument("--xy-estimator", choices=("none", "vlm",
                                                  "tracked_tip",
                                                  "sam_half_ellipse",
                                                  "mvgotrack"),
                        default="vlm", help="failed-trial XY point estimator; "
                        "none disables pre-insertion and next-trial correction; "
                        "tracked_tip uses saved preinsert images and initial key masks; "
                        "sam_half_ellipse runs Qwen box then warmed SAM3 on "
                        "the same saved image ROI; mvgotrack continuously "
                        "tracks the FoundPose-initialized cylindrical key")
    parser.add_argument(
        "--same-trial-xy-tolerance-mm", type=float,
        help="opt in to repeated pre-insertion XY observation and planned "
             "held correction within this episode; insert after the measured "
             "residual is at or below this socket-frame threshold")
    parser.add_argument(
        "--same-trial-alignment-source",
        choices=("endpoint", "partial_shape"), default="endpoint",
        help="use the distal endpoint/temporal estimate, or prefer the "
             "multiview partial-cylinder pose and fall back to endpoint "
             "when visible shaft geometry is insufficient")
    parser.add_argument(
        "--same-trial-max-step-mm", type=float, default=3.,
        help="maximum XY movement between pre-insertion photographs (default: 3 mm)")
    parser.add_argument(
        "--same-trial-axial-fallback-depth-mm", type=float, default=10.,
        help="insertion depth retried when the corrected full-depth endpoint "
             "or path does not plan (default: 10 mm)")
    parser.add_argument(
        "--same-trial-axis-tolerance-deg", type=float,
        help="within-episode cylindrical key-axis convergence target; this "
             "controls reobservation, not insertion admission")
    parser.add_argument(
        "--same-trial-max-tilt-step-deg", type=float, default=3.,
        help="maximum wrist tilt between pre-insertion photographs (default: 3 deg)")
    parser.add_argument(
        "--same-trial-observation-raise-mm", type=float, default=0.,
        help="if the first preinsert view has no metric XY point, temporarily "
             "raise the held key along the socket axis, recapture, then "
             "return to preinsert before the planned insertion (default: 0)")
    parser.add_argument(
        "--same-trial-observation-yaw-deg", type=float, default=0.,
        help="if no metric key end is found after the initial/raised view, "
             "rotate the held cylinder around its nominal axis and recapture; "
             "0 disables this experimental observation action")
    parser.add_argument(
        "--same-trial-observation-lateral-mm", type=float, default=0.,
        help="after an unmeasurable view, temporarily separate the "
             "held key from the socket in a calibration-ranked XY direction; "
             "return before correction (default: 0)")
    parser.add_argument(
        "--same-trial-observation-lateral-attempts", type=int, default=1,
        help="number of ranked lateral viewpoints to try after an "
             "unmeasurable pre-insertion image (default: 1)")
    parser.add_argument("--annotator", help="required with --label-mode manual")
    parser.add_argument("--enable-robot-motion", action="store_true",
                        help="required: initial clear-view and trial motions")
    parser.add_argument("--stop-after-planning", action="store_true",
                        help="stop when a candidate plan is ready, before pickup motion")
    parser.add_argument("--reuse-session-evidence", type=Path,
                        help="use previously verified fixed-socket images and calibration")
    parser.add_argument("--key-already-placed", action="store_true",
                        help="skip the initial key-placement prompt")
    parser.add_argument(
        "--extract-after-success", action="store_true",
        help="after a session_success decision, regrasp the inserted key, "
             "return it to its original tabletop pose, and clear the cameras")
    parser.add_argument("--initial-candidate",
                        help="eligible v8 key for the first pickup plan, e.g. table/0/20237")
    parser.add_argument(
        "--fixed-candidate", action="store_true",
        help="reuse --initial-candidate for every fresh pickup and do not "
             "fall through to another grasp")
    parser.add_argument("--exclude-candidate", action="append", default=[],
                        help="skip one previously observed failed grasp in this session")
    args = parser.parse_args(argv)
    initial_candidate = None
    if args.initial_candidate is not None:
        parts = args.initial_candidate.split("/")
        if len(parts) != 3 or any(not part for part in parts):
            parser.error("--initial-candidate needs scene/pose/grasp")
        initial_candidate = tuple(parts)
    if args.fixed_candidate and initial_candidate is None:
        parser.error("--fixed-candidate requires --initial-candidate")
    excluded_candidates = []
    for value in args.exclude_candidate:
        parts = value.split("/")
        if len(parts) != 3 or any(not part for part in parts):
            parser.error("--exclude-candidate needs scene/pose/grasp")
        excluded_candidates.append(tuple(parts))
    if not _EXP_NAME.fullmatch(args.exp_name):
        parser.error("exp name must be a single path-safe directory name")
    ports = (args.init_port_mask, args.init_port_pose, args.init_port_cmd)
    if any(port is not None for port in ports) and any(
            port is None for port in ports):
        parser.error("supply all three precision init daemon ports together")
    init_ports = None if all(port is None for port in ports) else ports
    if init_ports is not None and (any(not 0 < port < 65536 for port in ports)
                                   or len(set(ports)) != 3):
        parser.error("init daemon ports must be distinct TCP ports")
    if args.preflight:
        if args.integration not in (None,
                                    "precision_insertion.franka_integration:factory"):
            parser.error("static preflight supports the built-in FR3 integration only")
        report = inspect_live_inputs(
            launch_config_path=args.launch_config,
            endpoint_catalog_path=args.endpoint_catalog,
            robot_config_path=args.robot_config,
            xy_estimator=args.xy_estimator,
            same_trial_alignment_source=args.same_trial_alignment_source,
            same_trial_axial_fallback_depth_m=(
                args.same_trial_axial_fallback_depth_mm / 1000.))
        report["exp_name"] = args.exp_name
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        return 0
    config_namespace = runtime_json_namespace_report({
        "launch_config": args.launch_config,
        "endpoint_catalog": args.endpoint_catalog,
        **({"robot_config": args.robot_config}
           if args.robot_config is not None else {}),
    })
    if config_namespace is not None and config_namespace["violations"]:
        first = config_namespace["violations"][0]
        parser.error(
            "runtime JSON path resolves outside the allowed NAS namespace: "
            f"{first['source']}:{first['field']}={first['path']}")
    if (config_namespace is not None and
            os.environ.get("PRECISION_REQUIRE_LOCAL_RUNTIME_INPUTS") == "1" and
            not config_namespace["all_runtime_paths_local"]):
        first = config_namespace["nas_path_references"][0]
        parser.error(
            "live runtime JSON must not read NAS: "
            f"{first['path']}")
    if (config_namespace is not None and
            config_namespace["legacy_path_references"]):
        first = config_namespace["legacy_path_references"][0]
        parser.error(
            "ZeroDex runtime JSON still references a legacy AutoDex asset "
            f"root: {first['source']}:{first['field']}={first['path']}")
    runtime_namespace = runtime_namespace_report()
    if (runtime_namespace is not None and
            runtime_namespace["legacy_path_references"]):
        first = runtime_namespace["legacy_path_references"][0]
        parser.error(
            "ZeroDex runtime variable still references a legacy AutoDex "
            f"asset root: {first['variable']}={first['path']}")
    if init_ports is None:
        parser.error("live run requires explicit frame-bound init daemon ports")
    if args.integration is None:
        parser.error("--integration is required for a live run")
    output_dir = args.output_dir or default_run_output(
        args.launch_config, args.exp_name)
    if (os.environ.get("PRECISION_REQUIRE_LOCAL_RUNTIME_WRITES") == "1" and
            path_is_on_nas(output_dir)):
        parser.error(f"live output must be local, not NAS: {output_dir}")
    if args.output_dir is None:
        output_dir.parent.mkdir(parents=True, exist_ok=True)
    # ``PRECISION_SKIP_LABELING`` means the physical episode must not block on
    # either a VLM or an interactive annotation.  The integration replaces
    # the VLM with MotionOnlyNoLabelBackend; normalize an inherited/manual
    # profile here so checkpoint handlers also cannot call input().
    effective_label_mode = (
        "vlm_only" if os.environ.get("PRECISION_SKIP_LABELING") == "1"
        else args.label_mode)
    options = RunLiveOptions(
        launch_config_path=args.launch_config,
        endpoint_catalog_path=args.endpoint_catalog,
        run_output_dir=output_dir,
        max_xy_retries=args.max_xy_retries,
        xy_update_weight=args.xy_update_weight,
        max_steps=args.max_steps,
        enable_robot_motion=args.enable_robot_motion,
        robot_config_path=args.robot_config,
        label_mode=effective_label_mode,
        annotator=(None if os.environ.get("PRECISION_SKIP_LABELING") == "1"
                   else args.annotator),
        xy_estimator=args.xy_estimator,
        same_trial_alignment_source=args.same_trial_alignment_source,
        same_trial_xy_tolerance_m=(
            None if args.same_trial_xy_tolerance_mm is None else
            args.same_trial_xy_tolerance_mm / 1000.),
        same_trial_max_step_m=args.same_trial_max_step_mm / 1000.,
        same_trial_axial_fallback_depth_m=(
            args.same_trial_axial_fallback_depth_mm / 1000.),
        same_trial_axis_tolerance_rad=(
            None if args.same_trial_axis_tolerance_deg is None else
            math.radians(args.same_trial_axis_tolerance_deg)),
        same_trial_max_tilt_step_rad=math.radians(
            args.same_trial_max_tilt_step_deg),
        same_trial_observation_raise_m=(
            args.same_trial_observation_raise_mm / 1000.),
        same_trial_observation_lateral_m=(
            args.same_trial_observation_lateral_mm / 1000.),
        same_trial_observation_lateral_attempts=(
            args.same_trial_observation_lateral_attempts),
        same_trial_observation_yaw_rad=math.radians(
            args.same_trial_observation_yaw_deg),
        init_ports=init_ports, stop_after_planning=args.stop_after_planning,
        reuse_session_evidence_dir=args.reuse_session_evidence,
        key_already_placed=args.key_already_placed,
        initial_preferred_candidate=initial_candidate,
        fixed_candidate=args.fixed_candidate,
        extract_after_success=args.extract_after_success,
        excluded_candidates=tuple(excluded_candidates))
    output = options.run_output_dir.expanduser().resolve()
    report_path = output / "action_loop_result.json"

    def save_action_result(result):
        payload = result.to_record()
        payload["exp_name"] = args.exp_name
        payload["run_output_dir"] = str(output)
        payload["timing_dir"] = str(timing_directory(output))
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")

    with profile_run(
            output_dir, process_started_ns=_PROCESS_STARTED_NS) as profile:
        with timed("live.session", phase="session"):
            result = run_integrated_live_session(
                options, integration_spec=args.integration,
                on_result=save_action_result)
        if result.status != "success":
            profile.outcome = result.status
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    print(json.dumps({"result": payload, "report_path": str(report_path)},
                     indent=2, sort_keys=True))
    return 0 if result.status in ("success", "planning_ready") else 2


if __name__ == "__main__":
    raise SystemExit(main())
