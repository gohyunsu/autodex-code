#!/usr/bin/env python3
"""Estimate rigid bread thickness with Capture4 Fast-FoundationStereo.

Inputs are the undistorted PNGs saved by the precision pipeline. A robust
plane is fitted to the table around the SAM bread mask; thickness is the
median signed distance from that plane to the flat bread surface. Stereo is
used to refine/validate thickness while multiview silhouettes remain the
source of the more stable face outline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


LEFT = "25305462"
RIGHT = "25322642"


def _load_calibration(calibration_dir: Path) -> tuple[dict, dict]:
    intr_raw = json.loads((calibration_dir / "intrinsics.json").read_text())
    extr_raw = json.loads((calibration_dir / "extrinsics.json").read_text())
    intrinsic, extrinsic = {}, {}
    for serial, row in intr_raw.items():
        intrinsic[serial] = {
            "intrinsics_undistort": np.asarray(
                row["intrinsics_undistort"], dtype=np.float64),
            "width": int(row["width"]),
            "height": int(row["height"]),
        }
        extrinsic[serial] = np.asarray(extr_raw[serial], dtype=np.float64)
    return intrinsic, extrinsic


def _points_from_depth(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    yy, xx = np.indices(depth.shape, dtype=np.float64)
    z = depth.astype(np.float64)
    x = (xx - K[0, 2]) * z / K[0, 0]
    y = (yy - K[1, 2]) * z / K[1, 1]
    return np.stack((x, y, z), axis=-1)


def _to_4x4(transform: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :] = np.asarray(transform, dtype=np.float64)
    return result


def _proper_stereo_order(
    intrinsic: dict, extrinsic: dict, first: str, second: str,
) -> tuple[str, str]:
    """Return an order with positive standard left-to-right disparity."""
    first_to_second = (
        _to_4x4(extrinsic[second]) @ np.linalg.inv(_to_4x4(extrinsic[first])))
    _, _, _, projection_second, _, _, _ = cv2.stereoRectify(
        intrinsic[first]["intrinsics_undistort"], None,
        intrinsic[second]["intrinsics_undistort"], None,
        (100, 100), first_to_second[:3, :3], first_to_second[:3, 3],
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    if projection_second[0, 3] > 0:
        return second, first
    return first, second


def _fit_plane_ransac(points: np.ndarray, seed: int = 0):
    if len(points) < 300:
        raise ValueError(f"too few table points: {len(points)}")
    rng = np.random.default_rng(seed)
    best = None
    threshold = 0.004
    for _ in range(500):
        sample = points[rng.choice(len(points), size=3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        offset = -float(normal @ sample[0])
        inliers = np.abs(points @ normal + offset) < threshold
        score = int(inliers.sum())
        if best is None or score > best[0]:
            best = (score, inliers)
    if best is None or best[0] < 200:
        raise ValueError("table plane RANSAC did not converge")
    inlier_points = points[best[1]]
    center = inlier_points.mean(axis=0)
    _, _, vh = np.linalg.svd(inlier_points - center, full_matrices=False)
    normal = vh[-1] / np.linalg.norm(vh[-1])
    return normal, -float(normal @ center)


def _colorize_depth(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros((*depth.shape, 3), dtype=np.uint8)
    values = depth[valid]
    if values.size == 0:
        return out
    lo, hi = np.percentile(values, [2, 98])
    scaled = np.clip((depth - lo) / max(hi - lo, 1e-9), 0, 1)
    color = cv2.applyColorMap(
        (255 * (1 - scaled)).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[valid] = color[valid]
    return out


def estimate(args: argparse.Namespace) -> dict:
    sys.path.insert(0, str(args.object6d_root))
    from pose6d.tracking.core import (
        StereoRectifier, FastStereoDepthEstimator, StereoDepthEstimator)

    intrinsic, extrinsic = _load_calibration(args.calibration_dir)
    left_id, right_id = _proper_stereo_order(
        intrinsic, extrinsic, args.left, args.right)
    rectifier = StereoRectifier.from_dicts(
        intrinsic=intrinsic, extrinsic=extrinsic,
        left_id=left_id, right_id=right_id,
        target_width=args.width, target_height=args.height, alpha=0.0)
    if args.estimator == "full":
        estimator = StereoDepthEstimator(
            engine_path=str(args.full_engine), K_rect=rectifier.K_rect,
            baseline=rectifier.baseline, width=args.width,
            height=args.height, device_id=0)
    else:
        estimator = FastStereoDepthEstimator(
            engine_dir=str(args.engine_dir), K_rect=rectifier.K_rect,
            baseline=rectifier.baseline, device_id=0)

    left = cv2.imread(str(args.observation_dir / "images" / f"{left_id}.png"))
    right = cv2.imread(str(args.observation_dir / "images" / f"{right_id}.png"))
    mask = cv2.imread(
        str(args.observation_dir / "masks" / f"{left_id}.png"),
        cv2.IMREAD_GRAYSCALE)
    if left is None or right is None or mask is None:
        raise FileNotFoundError("stereo images or left bread mask are missing")

    rect_left, rect_right = rectifier.rectify(left, right, resize_first=True)
    mask_small = cv2.resize(
        mask, (args.width, args.height), interpolation=cv2.INTER_NEAREST)
    rect_mask = cv2.remap(
        mask_small, rectifier.map1_left, rectifier.map2_left,
        cv2.INTER_NEAREST) > 127

    depth, disparity = estimator.estimate(rect_left, rect_right)
    valid = (np.isfinite(depth) & (depth > 0.25) & (depth < 2.0) &
             np.isfinite(disparity) & (disparity > 1.0))
    points = _points_from_depth(depth, rectifier.K_rect)

    inner = cv2.erode(
        rect_mask.astype(np.uint8), np.ones((9, 9), np.uint8),
        iterations=1) > 0
    outer_near = cv2.dilate(
        rect_mask.astype(np.uint8), np.ones((35, 35), np.uint8),
        iterations=1) > 0
    outer_far = cv2.dilate(
        rect_mask.astype(np.uint8), np.ones((101, 101), np.uint8),
        iterations=1) > 0
    table_ring = outer_far & ~outer_near & valid

    table_points = points[table_ring]
    normal, offset = _fit_plane_ransac(table_points)
    table_residual = table_points @ normal + offset
    bread_points = points[inner & valid]
    signed = bread_points @ normal + offset
    if np.median(signed) < 0:
        normal, offset, signed = -normal, -offset, -signed
        table_residual = -table_residual
    plausible = signed[(signed > 0.003) & (signed < 0.050)]
    if plausible.size < 100:
        raise ValueError(f"too few plausible bread surface points: {plausible.size}")
    ordered = np.sort(plausible)
    trimmed = ordered[int(0.1 * len(ordered)):int(0.9 * len(ordered))]

    result = {
        "method": f"capture4_{args.estimator}_foundationstereo_table_plane_distance",
        "requested_camera_pair": [args.left, args.right],
        "left_camera": left_id,
        "right_camera": right_id,
        "camera_order_auto_corrected": [left_id, right_id] != [args.left, args.right],
        "baseline_m": float(rectifier.baseline),
        "rectified_size": [args.width, args.height],
        "K_rect": rectifier.K_rect.tolist(),
        "valid_depth_fraction": float(valid.mean()),
        "bread_mask_pixels": int(rect_mask.sum()),
        "bread_valid_pixels": int((inner & valid).sum()),
        "bread_plausible_pixels": int(plausible.size),
        "table_ring_pixels": int(table_ring.sum()),
        "table_plane_normal_rect_left": normal.tolist(),
        "table_plane_offset_m": float(offset),
        "table_plane_residual_median_mm": float(
            np.median(np.abs(table_residual)) * 1000),
        "table_plane_residual_p90_mm": float(
            np.percentile(np.abs(table_residual), 90) * 1000),
        "thickness_median_mm": float(np.median(plausible) * 1000),
        "thickness_trimmed_mean_mm": float(np.mean(trimmed) * 1000),
        "thickness_p10_mm": float(np.percentile(plausible, 10) * 1000),
        "thickness_p90_mm": float(np.percentile(plausible, 90) * 1000),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output_dir / "rectified_left.png"), rect_left)
    cv2.imwrite(str(args.output_dir / "rectified_right.png"), rect_right)
    cv2.imwrite(str(args.output_dir / "rectified_bread_mask.png"),
                rect_mask.astype(np.uint8) * 255)
    cv2.imwrite(str(args.output_dir / "depth_color.png"),
                _colorize_depth(depth, valid))
    np.savez_compressed(
        args.output_dir / "stereo_depth.npz",
        depth_m=depth.astype(np.float32),
        disparity_px=disparity.astype(np.float32),
        rectified_bread_mask=rect_mask,
        K_rect=rectifier.K_rect, R1=rectifier.R1, R2=rectifier.R2)
    (args.output_dir / "stereo_thickness.json").write_text(
        json.dumps(result, indent=2) + "\n")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation-dir", type=Path, required=True,
                        help="directory containing images/ and masks/")
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--object6d-root", type=Path,
                        default=Path("/home/capture4/object-6d-tracking"))
    parser.add_argument("--engine-dir", type=Path,
                        default=Path("/home/capture4/object-6d-tracking/thirdparty/Fast-FoundationStereo/engines/20-30-48_iter8"))
    parser.add_argument("--estimator", choices=("fast", "full"), default="fast")
    parser.add_argument("--full-engine", type=Path,
                        default=Path("/home/capture4/object-6d-tracking/thirdparty/FoundationStereo/pretrained_models/23-51-11/foundation_stereo.plan"))
    parser.add_argument("--left", default=LEFT)
    parser.add_argument("--right", default=RIGHT)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--height", type=int, default=448)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(estimate(parse_args()), indent=2))
