"""Judge a lifted key in measured-hand close-ups of real camera pixels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np
from PIL import Image

from .observer import (ImageVLM, LabeledFrame, VLMObservation,
                       camera_routed_batch_prompt,
                       resize_classification_images)
from .end_effector import full_dof_end_effector_spec
from .timing_profile import timed
from .view_parallel import map_view_calls


CAMERAS = ("24122734", "25322638")
LEGACY_QUESTIONS = {
    "24122734": (
        "Is the small white cylindrical key visibly between the black robot "
        "fingers in this image, rather than loose on the checkerboard? "
        "Reply only YES or NO."),
    "25322638": (
        "Is the small white cylindrical key held between the black robot "
        "fingers and lifted clear of the checkerboard? "
        "Answer only YES or NO."),
}
LEGACY_IMAGE_SIZE = {"24122734": 384, "25322638": 512}
LEGACY_SCHEMA = "precision_insertion_visible_grip_v1"
SCHEMA = "precision_insertion_visible_grip_v2"
CAPTURE4_SCHEMA_V3 = "precision_insertion_visible_grip_v3"
CAPTURE4_SCHEMA_V4 = "precision_insertion_visible_grip_v4"
CAPTURE4_SCHEMA = "precision_insertion_visible_grip_v5"
HAND_PROMPT_V3 = (
    "Is the small solid white cylindrical peg visibly held by the robot's "
    "black fingers in this image? The robot also has white finger shells. "
    "Reply only YES or NO.")
HAND_PROMPT_V4 = (
    "Ignore the white robot shells. Is a separate long straight beige-white "
    "cylinder visibly extending between the black fingertip pads? An empty "
    "gap or checkerboard alone means NO. Reply only YES or NO.")
# Saved capture4 replay showed that the longer v4 wording rejected 12 of 13
# human-positive lifts. The concise prompt preserves useful per-view evidence;
# v5 differs from v3 by requiring two agreeing cameras and by not promoting
# the ambiguous fingertip retry to a held label.
HAND_PROMPT = HAND_PROMPT_V3
HAND_CROP_SIDE = 650
FINGER_CROP_SIDE = 320
HAND_IMAGE_SIZE = 640
HAND_FOCUS = np.array([0., .07, -.08, 1.])


def _hand_geometry_links(name: str) -> tuple[str, tuple[str, ...]]:
    """Return the palm and opposing fingertip links for each saved URDF."""
    return {
        "inspire": (
            "base_link",
            ("right_thumb_4", "right_index_2", "right_middle_2"),
        ),
        "franka_gripper": (
            "fr3_hand", ("fr3_leftfinger", "fr3_rightfinger"),
        ),
        "robotiq_2f85": (
            "robotiq_85_base_link",
            ("robotiq_85_left_finger_tip_link",
             "robotiq_85_right_finger_tip_link"),
        ),
    }[name]


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


def _vote(answer: str) -> bool | None:
    value = answer.strip().upper()
    return True if value == "YES" else False if value == "NO" else None


def _mask_roi(mask_path: Path, image_size: tuple[int, int]) -> tuple[int, ...]:
    with Image.open(mask_path) as source:
        mask = source.convert("L")
        if mask.size != image_size:
            raise ValueError("key mask and after-lift image have different sizes")
        box = mask.getbbox()
    if box is None:
        raise ValueError("initial key mask is empty")
    width, height = image_size
    side = min(900, width, height)
    cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
    left = max(0, min(width - side, cx - side // 2))
    top = max(0, min(height - side, cy - 2 * side // 3))
    return left, top, left + side, top + side


def _legacy_result(rows: list[dict]) -> dict:
    votes = [row["yes"] for row in rows]
    label = ("held" if votes == [True, True] else
             "miss" if votes == [False, False] else "unobservable")
    return {
        "class": label,
        "evidence": "Visible key between fingers in two views" if label == "held"
                    else "No visible held key in two views" if label == "miss"
                    else "Close views disagree or do not resolve the key",
        "evidence_views": list(CAMERAS) if label != "unobservable" else [],
    }


def _robot_at_q(joint_q: Sequence[float], robot_urdf: Path, robot=None):
    from yourdfpy import URDF

    joints = np.asarray(joint_q, dtype=float)
    spec = full_dof_end_effector_spec(joints.size)
    if joints.shape != (spec.full_dof,) or not np.all(np.isfinite(joints)):
        raise ValueError("hand crop needs finite measured robot joints")
    if robot is None:
        robot = URDF.load(str(robot_urdf), build_scene_graph=True,
                          load_meshes=False)
    names = [joint.name for joint in robot.actuated_joints]
    arm_joints = names[:spec.arm_dof]
    arm_contract = (
        arm_joints == [f"joint{i}" for i in range(1, 7)]
        if spec.robot_arm == "xarm" else
        all(name.startswith("fr3_") for name in arm_joints))
    if len(names) != spec.full_dof or not arm_contract:
        raise ValueError(
            f"hand crop needs the {spec.robot_arm}/{spec.name} adapter URDF")
    robot.update_cfg(dict(zip(names, joints)))
    return robot


def _hand_transform(joint_q: Sequence[float], robot_urdf: Path) -> np.ndarray:
    robot = _robot_at_q(joint_q, robot_urdf)
    spec = full_dof_end_effector_spec(np.asarray(joint_q).size)
    hand_link, _ = _hand_geometry_links(spec.name)
    return np.asarray(robot.get_transform(hand_link, robot.base_link),
                      dtype=float)


def _hand_and_finger_focus(
    joint_q: Sequence[float], robot_urdf: Path, *, robot=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project the measured thumb/index/middle contact region, not the wrist."""
    robot = _robot_at_q(joint_q, robot_urdf, robot)
    spec = full_dof_end_effector_spec(np.asarray(joint_q).size)
    hand_link, tip_links = _hand_geometry_links(spec.name)
    base = np.asarray(robot.get_transform(hand_link, robot.base_link),
                      dtype=float).copy()
    tips = np.stack([
        np.asarray(robot.get_transform(name, robot.base_link),
                   dtype=float)[:3, 3]
        for name in tip_links
    ])
    finger_world = np.r_[tips.mean(axis=0), 1.]
    focus_local = np.linalg.inv(base) @ finger_world
    return base, focus_local


def _hand_foci_for_pair(after_lift_q, preinsert_q, robot_urdf: Path):
    """Load the hand model once for both measured exposure states."""
    from yourdfpy import URDF

    robot = URDF.load(str(robot_urdf), build_scene_graph=True,
                      load_meshes=False)
    return {
        "after_lift": _hand_and_finger_focus(
            after_lift_q, robot_urdf, robot=robot),
        "preinsert": _hand_and_finger_focus(
            preinsert_q, robot_urdf, robot=robot),
    }


def _hand_roi(*, image_size: tuple[int, int], camera: str,
              calibration: Mapping, T_robot_hand: np.ndarray,
              focus_local: np.ndarray = HAND_FOCUS,
              side_px: int = HAND_CROP_SIDE,
              ) -> tuple[tuple[int, int, int, int], list[float]]:
    camera_cal = calibration["camera_calibration"]
    K = np.asarray(camera_cal["intrinsics_full"][camera]["K_undist"],
                   dtype=float)
    camera_world = np.asarray(camera_cal["extrinsics_full"][camera], dtype=float)
    world_robot = np.asarray(calibration["c2r"], dtype=float)
    if (K.shape != (3, 3) or camera_world.shape != (4, 4) or
            world_robot.shape != (4, 4) or
            not all(np.all(np.isfinite(matrix)) for matrix in
                    (K, camera_world, world_robot, T_robot_hand)) or
            K[0, 0] <= 0 or K[1, 1] <= 0):
        raise ValueError("hand crop needs finite undistorted session calibration")
    point = camera_world @ world_robot @ T_robot_hand @ focus_local
    if point[2] <= 0:
        raise ValueError("measured hand is behind the camera")
    pixel = K @ point[:3]
    xy = pixel[:2] / pixel[2]
    if not np.all(np.isfinite(xy)):
        raise ValueError("measured hand projection is not finite")
    width, height = image_size
    side = min(side_px, width, height)
    left = max(0, min(width - side, int(round(xy[0] - side / 2))))
    top = max(0, min(height - side, int(round(xy[1] - side / 2))))
    return (left, top, left + side, top + side), xy.tolist()


def _hand_answer(backend: ImageVLM, camera: str, frame: LabeledFrame,
                 calibration: Mapping, hand_transform: np.ndarray,
                 *, focus_local: np.ndarray = HAND_FOCUS,
                 side_px: int = HAND_CROP_SIDE,
                 stage: str = "post_lift",
                 prompt: str = HAND_PROMPT,
                 method: str =
                 "measured_fr3_inspire_fk_and_undistorted_camera") -> dict:
    prepared, transform, roi, pixel = _hand_input(
        camera, frame, calibration, hand_transform,
        focus_local=focus_local, side_px=side_px)
    infer_for_camera = getattr(backend, "infer_for_camera", None)
    start = time.perf_counter()
    with timed("vlm.infer", phase="vlm", kind="inference",
               stage=stage, camera_id=camera, image_count=1,
               image_sizes=[list(prepared[0].size)],
               model=getattr(backend, "model", None)):
        raw = (infer_for_camera(camera, prepared, prompt)
               if callable(infer_for_camera) else backend.infer(
                   prepared, prompt))
    return _hand_row(camera, frame, raw, transform, roi, pixel,
                     time.perf_counter() - start,
                     prompt=prompt, method=method)


def _crop_method(joint_q: Sequence[float], *, side_px: int) -> str:
    """Describe crop provenance without changing its geometry or decision."""
    name = full_dof_end_effector_spec(np.asarray(joint_q).size).name
    focus = "fingertip" if side_px == FINGER_CROP_SIDE else "fk"
    return f"measured_fr3_{name}_{focus}_and_undistorted_camera"


def _hand_input(camera: str, frame: LabeledFrame, calibration: Mapping,
                hand_transform: np.ndarray, *,
                focus_local: np.ndarray = HAND_FOCUS,
                side_px: int = HAND_CROP_SIDE):
    roi, pixel = _hand_roi(image_size=frame.image.size, camera=camera,
                           calibration=calibration,
                           T_robot_hand=hand_transform,
                           focus_local=focus_local, side_px=side_px)
    prepared, transform = resize_classification_images(
        [frame.image.crop(roi)], (HAND_IMAGE_SIZE, HAND_IMAGE_SIZE))
    return prepared, transform, roi, pixel


def _hand_row(camera: str, frame: LabeledFrame, raw: str, transform: dict,
              roi: tuple[int, int, int, int], pixel: list[float],
              latency_s: float, *,
              prompt: str = HAND_PROMPT,
              method: str = "measured_fr3_inspire_fk_and_undistorted_camera") -> dict:
    if not isinstance(raw, str):
        raise TypeError("lift VLM response must be text")
    return {
        "camera_id": camera,
        "image_order": [f"after_lift/{camera}@{frame.timestamp_s:.6f}"],
        "prompt": prompt, "raw_answer": raw,
        "yes": _vote(raw),
        "latency_s": latency_s,
        "input_transform": transform,
        "crop": {"source_roi_xyxy": list(roi),
                 "original_image_size_wh": list(frame.image.size),
                 "projected_hand_px": pixel,
                 "method": method},
    }


def _hand_result_v3(rows: list[dict]) -> dict:
    confirmed = [row["camera_id"] for row in rows
                 if row["yes"] is True]
    if confirmed:
        label = "held"
        evidence = "A close hand view shows the gripped key"
    elif all(row["yes"] is False for row in rows):
        label = "miss"
        evidence = ("Neither close hand view shows a gripped key"
                    if len(rows) == 2 else
                    "No close hand view shows a gripped key")
    else:
        label = "unobservable"
        evidence = "Close hand views do not resolve the key"
    return {"class": label, "evidence": evidence,
            "evidence_views": [row["camera_id"] for row in rows]
            if label != "unobservable" else [],
            "confirming_views": confirmed}


def _hand_result(rows: list[dict]) -> dict:
    """Require multiview agreement for new capture4 lift observations."""
    confirmed = [row["camera_id"] for row in rows
                 if row["yes"] is True]
    if len(confirmed) >= 2:
        label = "held"
        evidence = "Two close hand views show the gripped key"
    elif all(row["yes"] is False for row in rows):
        label = "miss"
        evidence = "No close hand view shows a gripped key"
    else:
        label = "unobservable"
        evidence = "Close hand views do not agree that the key is held"
    return {"class": label, "evidence": evidence,
            "evidence_views": [row["camera_id"] for row in rows]
            if label != "unobservable" else [],
            "confirming_views": confirmed}


def _finger_retry_result(primary: list[dict], retry: list[dict]) -> dict:
    """A second crop can rescue an all-NO result, not override any YES."""
    result = _hand_result(primary)
    if (result["class"] == "miss" and
            sum(row["yes"] is True for row in retry) >= 2):
        return {
            "class": "held",
            "evidence": "Two fingertip views show the gripped key",
            "evidence_views": [row["camera_id"] for row in retry],
            "confirming_views": [row["camera_id"] for row in retry
                                 if row["yes"] is True],
        }
    return result


def _finger_retry_result_v3(primary: list[dict], retry: list[dict]) -> dict:
    """Reproduce the historical v3 one-view primary consensus exactly."""
    result = _hand_result_v3(primary)
    if (result["class"] == "miss" and
            sum(row["yes"] is True for row in retry) >= 2):
        return {
            "class": "held",
            "evidence": "Two fingertip views show the gripped key",
            "evidence_views": [row["camera_id"] for row in retry],
            "confirming_views": [row["camera_id"] for row in retry
                                 if row["yes"] is True],
        }
    return result


def observe_visible_grip(
    backend: ImageVLM, frames: Sequence[LabeledFrame], before_bundle: Path,
    *, calibration: Mapping, joint_q: Sequence[float], robot_urdf: Path,
) -> VLMObservation:
    paired = {(frame.phase, frame.camera_id): frame for frame in frames}
    cameras = {frame.camera_id for frame in frames}
    selected = tuple(getattr(backend, "visible_grip_camera_ids", CAMERAS))
    capture4 = selected != CAMERAS
    prompt = HAND_PROMPT if capture4 else HAND_PROMPT_V3
    if (len(paired) != len(frames) or
            len(frames) != 2 * len(cameras) or
            any((phase, camera) not in paired
                for phase in ("before_grasp", "after_lift")
                for camera in cameras) or
            len(selected) < 2 or len(set(selected)) != len(selected) or
            not set(selected) <= cameras):
        raise ValueError("visible grip needs both saved phases and close cameras")
    source = Path(before_bundle).expanduser().resolve()
    if not source.is_dir():
        raise ValueError("visible grip needs the saved before bundle")
    robot_urdf = Path(robot_urdf).expanduser().resolve()
    hand = _hand_transform(joint_q, robot_urdf)
    crop_method = _crop_method(joint_q, side_px=HAND_CROP_SIDE)
    batched = len(selected) > 1 and callable(getattr(backend, "infer_many", None))
    if batched:
        inputs = [_hand_input(
            camera, paired["after_lift", camera], calibration, hand)
            for camera in selected]
        started = time.perf_counter()
        with timed("vlm.view_batch", phase="vlm", kind="inference",
                   view_count=len(selected), parallel_workers=1,
                   gpu_batch_size=len(selected)):
            with timed("vlm.infer", phase="vlm", kind="inference",
                       stage="post_lift", camera_id="multiple",
                       camera_ids=list(selected), image_count=len(selected),
                       model=getattr(backend, "model", None)):
                request_prompts = [
                    camera_routed_batch_prompt(backend, camera, prompt)
                    for camera in selected]
                answers = backend.infer_many([
                    (prepared, request_prompt)
                    for (prepared, _, _, _), request_prompt
                    in zip(inputs, request_prompts)])
        elapsed = time.perf_counter() - started
        if len(answers) != len(selected):
            raise RuntimeError("lift VLM batch returned the wrong number of views")
        rows = [_hand_row(
            camera, paired["after_lift", camera], answer, transform, roi,
            pixel, elapsed, prompt=request_prompt, method=crop_method)
            for camera, (prepared, transform, roi, pixel), answer,
            request_prompt in zip(selected, inputs, answers, request_prompts)]
    else:
        rows = map_view_calls(
            backend, list(selected),
            lambda camera: _hand_answer(
                backend, camera, paired["after_lift", camera], calibration, hand,
                prompt=prompt, method=crop_method))
    parsed = _hand_result(rows) if capture4 else _hand_result_v3(rows)
    retry_rows = None
    retry_latency_s = 0.
    if (not capture4 and parsed["class"] == "miss" and
            getattr(backend, "supports_finger_focus_retry", False)):
        _, finger_focus = _hand_and_finger_focus(joint_q, robot_urdf)
        if batched:
            retry_inputs = [_hand_input(
                camera, paired["after_lift", camera], calibration, hand,
                focus_local=finger_focus, side_px=FINGER_CROP_SIDE)
                for camera in selected]
            retry_started = time.perf_counter()
            with timed("vlm.view_batch", phase="vlm", kind="inference",
                       stage="post_lift_finger_retry", view_count=len(selected),
                       parallel_workers=1, gpu_batch_size=len(selected)):
                with timed("vlm.infer", phase="vlm", kind="inference",
                           stage="post_lift_finger_retry", camera_id="multiple",
                           camera_ids=list(selected), image_count=len(selected),
                           model=getattr(backend, "model", None)):
                    retry_prompts = [
                        camera_routed_batch_prompt(backend, camera, HAND_PROMPT)
                        for camera in selected]
                    retry_answers = backend.infer_many([
                        (prepared, request_prompt)
                        for (prepared, _, _, _), request_prompt
                        in zip(retry_inputs, retry_prompts)])
            retry_latency_s = time.perf_counter() - retry_started
            if len(retry_answers) != len(selected):
                raise RuntimeError("lift retry VLM batch returned wrong view count")
            retry_rows = [_hand_row(
                camera, paired["after_lift", camera], answer, transform,
                roi, pixel, retry_latency_s,
                method=_crop_method(joint_q, side_px=FINGER_CROP_SIDE),
                prompt=request_prompt)
                for camera, (prepared, transform, roi, pixel), answer,
                request_prompt in zip(
                    selected, retry_inputs, retry_answers, retry_prompts)]
        else:
            retry_rows = map_view_calls(
                backend, list(selected),
                lambda camera: _hand_answer(
                    backend, camera, paired["after_lift", camera], calibration,
                    hand, focus_local=finger_focus, side_px=FINGER_CROP_SIDE,
                    stage="post_lift_finger_retry", prompt=HAND_PROMPT,
                    method=_crop_method(
                        joint_q, side_px=FINGER_CROP_SIDE)))
            retry_latency_s = sum(row["latency_s"] for row in retry_rows)
        parsed = _finger_retry_result(rows, retry_rows)
    order = tuple(
        f"{frame.phase}/{frame.camera_id}@{frame.timestamp_s:.6f}"
        for frame in frames)
    prompt = ("Images are supplied in this exact order:\n" +
              "\n".join(f"{i + 1}: {label}" for i, label in enumerate(order)) +
              "\n\nPost-lift close-view questions are recorded per camera in aggregation.")
    return VLMObservation(
        "post_lift", parsed, json.dumps(parsed, sort_keys=True), prompt,
        order, None, str(getattr(backend, "model", "local_qwen")),
        (max(row["latency_s"] for row in rows) if batched else
         sum(row["latency_s"] for row in rows)) + retry_latency_s,
        aggregation={
            "schema": SCHEMA if selected == CAMERAS else CAPTURE4_SCHEMA,
            "per_view": rows,
            **({"finger_focus_retry": {"per_view": retry_rows,
                                        "crop_side_px": FINGER_CROP_SIDE}}
               if retry_rows is not None else {}),
            **({"camera_ids": list(selected)} if selected != CAMERAS else {}),
            **({"execution_mode": (
                    "distributed_host_batch"
                    if getattr(backend, "independent_remote_inference", False)
                    else "single_gpu_batch"),
                "batch_latency_s": rows[0]["latency_s"]} if batched else {}),
            "calibration_sha256": _digest(calibration),
            "robot_urdf": str(robot_urdf),
            "robot_urdf_sha256": hashlib.sha256(
                robot_urdf.read_bytes()).hexdigest(),
        })


def _verify_legacy_visible_grip(visual: dict, cameras: set[str],
                                before_bundle: Path) -> None:
    aggregation = visual.get("aggregation")
    rows = aggregation.get("per_view") if isinstance(aggregation, dict) else None
    if (not isinstance(aggregation, dict) or
            aggregation.get("schema") != LEGACY_SCHEMA or
            not set(CAMERAS) <= cameras or
            not isinstance(rows, list) or
            [row.get("camera_id") for row in rows] != list(CAMERAS)):
        raise ValueError("visible grip camera evidence changed")
    source = Path(before_bundle).expanduser().resolve()
    for row in rows:
        camera = row["camera_id"]
        mask_path = source / "masks" / f"{camera}.png"
        crop = row.get("crop")
        if not mask_path.is_file():
            raise ValueError("visible grip key mask is missing")
        with Image.open(mask_path) as mask:
            mask_size = mask.size
        order = next((item for item in visual.get("image_order", [])
                      if item.startswith(f"after_lift/{camera}@")), None)
        if (row.get("prompt") != LEGACY_QUESTIONS[camera] or
                not isinstance(row.get("raw_answer"), str) or
                row.get("yes") is not _vote(row["raw_answer"]) or
                row.get("input_transform", {}).get("max_size") !=
                [LEGACY_IMAGE_SIZE[camera], LEGACY_IMAGE_SIZE[camera]] or
                order is None or row.get("image_order") != [order] or
                not isinstance(crop, dict) or
                crop.get("mask_path") != str(mask_path) or
                crop.get("mask_sha256") !=
                hashlib.sha256(mask_path.read_bytes()).hexdigest() or
                crop.get("source_roi_xyxy") != list(_mask_roi(
                    mask_path, mask_size))):
            raise ValueError("visible grip prompt, crop or answer changed")
    expected = _legacy_result(rows)
    if (visual.get("parsed") != expected or
            visual.get("raw_answer") != json.dumps(expected, sort_keys=True) or
            visual.get("parse_error") is not None):
        raise ValueError("visible grip consensus changed")


def verify_visible_grip(visual: dict, cameras: set[str],
                        before_bundle: Path, *, joint_q: Sequence[float] | None = None,
                        calibration: Mapping | None = None) -> None:
    aggregation = visual.get("aggregation")
    if not isinstance(aggregation, dict):
        raise ValueError("visible grip aggregation is missing")
    if aggregation.get("schema") == LEGACY_SCHEMA:
        _verify_legacy_visible_grip(visual, cameras, before_bundle)
        return
    rows = aggregation.get("per_view")
    schema = aggregation.get("schema")
    selected = (list(CAMERAS) if schema == SCHEMA else
                aggregation.get("camera_ids")
                if schema in {CAPTURE4_SCHEMA_V3, CAPTURE4_SCHEMA_V4,
                              CAPTURE4_SCHEMA} else None)
    historical_consensus = schema in {SCHEMA, CAPTURE4_SCHEMA_V3}
    expected_prompt = (HAND_PROMPT_V4 if schema == CAPTURE4_SCHEMA_V4
                       else HAND_PROMPT_V3)
    routed_batch = aggregation.get("execution_mode") == "distributed_host_batch"
    if (not isinstance(selected, list) or len(selected) < 2 or
            len(set(selected)) != len(selected) or
            not set(selected) <= cameras or
            not isinstance(rows, list) or
            [row.get("camera_id") for row in rows] != selected or
            joint_q is None):
        raise ValueError("visible grip camera evidence changed")
    if calibration is None:
        source = Path(before_bundle).expanduser().resolve()
        calibration = json.loads((source.parents[1] /
                                  "frozen_session_calibration.json").read_text())
    robot_urdf = Path(aggregation["robot_urdf"])
    if (aggregation.get("calibration_sha256") != _digest(calibration) or
            aggregation.get("robot_urdf_sha256") !=
            hashlib.sha256(robot_urdf.read_bytes()).hexdigest()):
        raise ValueError("visible grip calibration or robot geometry changed")
    hand = _hand_transform(joint_q, robot_urdf)
    crop_method = _crop_method(joint_q, side_px=HAND_CROP_SIDE)
    for row in rows:
        camera = row["camera_id"]
        order = next((item for item in visual.get("image_order", [])
                      if item.startswith(f"after_lift/{camera}@")), None)
        if order is None or row.get("image_order") != [order]:
            raise ValueError("visible grip image order changed")
        row_prompt = (f"Camera {camera}. {expected_prompt}"
                      if routed_batch else expected_prompt)
        if (row.get("prompt") != row_prompt or
                not isinstance(row.get("raw_answer"), str) or
                row.get("yes") is not _vote(row["raw_answer"])):
            raise ValueError("visible grip prompt or answer changed")
        transform = row.get("input_transform", {})
        if transform.get("max_size") != [HAND_IMAGE_SIZE, HAND_IMAGE_SIZE]:
            raise ValueError("visible grip input resolution changed")
        source_size = transform.get("images", [{}])[0].get("source_size")
        if (not isinstance(source_size, list) or len(source_size) != 2 or
                not all(type(value) is int and value > 0
                        for value in source_size)):
            raise ValueError("visible grip crop size changed")
        crop = row.get("crop", {})
        original_size = crop.get("original_image_size_wh")
        if (not isinstance(original_size, list) or len(original_size) != 2 or
                not all(type(value) is int and value > 0
                        for value in original_size)):
            raise ValueError("visible grip source image size changed")
        roi, pixel = _hand_roi(image_size=tuple(original_size), camera=camera,
                               calibration=calibration, T_robot_hand=hand)
        if (crop.get("method") != crop_method or
                crop.get("source_roi_xyxy") != list(roi) or
                source_size != [roi[2] - roi[0], roi[3] - roi[1]] or
                not np.allclose(crop.get("projected_hand_px", []), pixel,
                                atol=1e-6, rtol=0)):
            raise ValueError("visible grip hand crop changed")
    retry = aggregation.get("finger_focus_retry")
    retry_rows = None
    if retry is not None:
        if schema == CAPTURE4_SCHEMA:
            raise ValueError("capture4 v5 does not use a fingertip retry")
        primary_result = (_hand_result_v3(rows) if historical_consensus
                          else _hand_result(rows))
        if (primary_result["class"] != "miss" or
                not isinstance(retry, dict) or
                retry.get("crop_side_px") != FINGER_CROP_SIDE or
                not isinstance(retry.get("per_view"), list) or
                [row.get("camera_id") for row in retry["per_view"]] != selected):
            raise ValueError("visible grip fingertip retry changed")
        retry_rows = retry["per_view"]
        _, focus = _hand_and_finger_focus(joint_q, robot_urdf)
        retry_method = _crop_method(joint_q, side_px=FINGER_CROP_SIDE)
        for row in retry_rows:
            camera = row["camera_id"]
            row_prompt = (f"Camera {camera}. {expected_prompt}"
                          if routed_batch else expected_prompt)
            order = next((item for item in visual.get("image_order", [])
                          if item.startswith(f"after_lift/{camera}@")), None)
            transform = row.get("input_transform", {})
            crop = row.get("crop", {})
            size = crop.get("original_image_size_wh")
            if (order is None or row.get("image_order") != [order] or
                    row.get("prompt") != row_prompt or
                    not isinstance(row.get("raw_answer"), str) or
                    row.get("yes") is not _vote(row["raw_answer"]) or
                    transform.get("max_size") !=
                    [HAND_IMAGE_SIZE, HAND_IMAGE_SIZE] or
                    not isinstance(size, list) or len(size) != 2 or
                    not all(type(value) is int and value > 0
                            for value in size)):
                raise ValueError("visible grip fingertip input changed")
            roi, pixel = _hand_roi(
                image_size=tuple(size), camera=camera,
                calibration=calibration, T_robot_hand=hand,
                focus_local=focus, side_px=FINGER_CROP_SIDE)
            if (crop.get("method") != retry_method or
                    crop.get("source_roi_xyxy") != list(roi) or
                    transform.get("images", [{}])[0].get("source_size") !=
                    [roi[2] - roi[0], roi[3] - roi[1]] or
                    not np.allclose(crop.get("projected_hand_px", []), pixel,
                                    atol=1e-6, rtol=0)):
                raise ValueError("visible grip fingertip crop changed")
    if retry_rows is not None:
        expected = (_finger_retry_result_v3(rows, retry_rows)
                    if historical_consensus else
                    _finger_retry_result(rows, retry_rows))
    else:
        expected = (_hand_result_v3(rows) if historical_consensus
                    else _hand_result(rows))
    if (visual.get("parsed") != expected or
            visual.get("raw_answer") != json.dumps(expected, sort_keys=True) or
            visual.get("parse_error") is not None):
        raise ValueError("visible grip consensus changed")
