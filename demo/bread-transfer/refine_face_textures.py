#!/usr/bin/env python3
"""Constrain bread broad-face appearance to the metric mesh boundary.

The source texture is sampled only for the crumb interior. A metric-width
crust band is written on the inside of the exact cap silhouette and every
texel outside that silhouette is filled with crust colour. Texture filtering
at the mesh boundary can therefore never pull the grey photographic
background onto the rendered bread.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
import trimesh


FACE_NAMES = ("bread_front_25322639.png", "bread_back_25322639.png")


def _cap_mask(mesh: trimesh.Trimesh, size: int) -> np.ndarray:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    y_min = float(mesh.bounds[0, 1])
    cap = np.all(np.isclose(vertices[faces, 1], y_min, atol=1e-7), axis=1)
    if not np.any(cap):
        raise ValueError("mesh has no planar -Y broad-face cap")

    x0, z0 = float(mesh.bounds[0, 0]), float(mesh.bounds[0, 2])
    width, height = float(mesh.extents[0]), float(mesh.extents[2])
    mask = np.zeros((size, size), dtype=np.uint8)
    for triangle in vertices[faces[cap]]:
        u = (triangle[:, 0] - x0) / width
        v = (triangle[:, 2] - z0) / height
        points = np.rint(np.column_stack((
            u * (size - 1),
            (1.0 - v) * (size - 1),
        ))).astype(np.int32)
        cv2.fillConvexPoly(mask, points, 255, lineType=cv2.LINE_8)
    return mask


def _edge_rgb(texture_bgr: np.ndarray, mask: np.ndarray, width_px: int) -> np.ndarray:
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    band = (mask > 0) & (distance <= max(2, width_px * 3))
    pixels = texture_bgr[band]
    if len(pixels) == 0:
        raise ValueError("unable to estimate crust colour")
    # Reject near-neutral photographic background if it was present in an
    # older texture. Bread crust is warmer in Lab b than the grey backdrop.
    lab = cv2.cvtColor(pixels.reshape((-1, 1, 3)), cv2.COLOR_BGR2LAB)[:, 0]
    warm = pixels[lab[:, 2] >= np.percentile(lab[:, 2], 55.0)]
    if len(warm) < 32:
        warm = pixels
    return np.median(warm, axis=0).astype(np.uint8)


def _refine_one(
    source: Path,
    output: Path,
    mask: np.ndarray,
    width_m: float,
    height_m: float,
    crust_width_mm: float,
    transition_mm: float,
    crust_bgr: np.ndarray | None = None,
) -> dict:
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(source)
    size = mask.shape[0]
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LANCZOS4)

    sample_y_mm = height_m * 1000.0 / (size - 1)
    sample_x_mm = width_m * 1000.0 / (size - 1)
    distance_mm = distance_transform_edt(
        mask > 0, sampling=(sample_y_mm, sample_x_mm)
    )
    crust = (
        np.asarray(crust_bgr, dtype=np.uint8)
        if crust_bgr is not None
        else _edge_rgb(
            image,
            mask,
            max(1, int(round(
                crust_width_mm / min(sample_x_mm, sample_y_mm)
            ))),
        )
    )

    # Start with crust everywhere. Out-of-silhouette bilinear samples are
    # therefore safe by construction; no camera/background pixel can leak in.
    refined = np.empty_like(image)
    refined[:] = crust
    inside = mask > 0
    refined[inside] = image[inside]

    inner_end = crust_width_mm + transition_mm
    blend = np.clip(
        (distance_mm - crust_width_mm) / max(transition_mm, 1e-6), 0.0, 1.0
    )[..., None]
    crust_field = np.broadcast_to(crust, refined.shape)
    affected = inside & (distance_mm <= inner_end)
    mixed = (
        crust_field.astype(np.float32) * (1.0 - blend)
        + refined.astype(np.float32) * blend
    ).astype(np.uint8)
    refined[affected] = mixed[affected]

    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), refined):
        raise RuntimeError(f"failed to write {output}")

    return {
        "source": str(source),
        "output": str(output),
        "crust_bgr": crust.tolist(),
        "crust_width_mm": crust_width_mm,
        "transition_mm": transition_mm,
        "outside_camera_background_pixels_used": False,
        "outside_texels_filled_with_crust": int(np.count_nonzero(~inside)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path)
    parser.add_argument("source_texture_dir", type=Path)
    parser.add_argument("output_texture_dir", type=Path)
    parser.add_argument("--size", type=int, default=1536)
    parser.add_argument("--crust-width-mm", type=float, default=0.8)
    parser.add_argument("--transition-mm", type=float, default=0.35)
    args = parser.parse_args()

    mesh = trimesh.load(args.mesh, force="mesh", process=False)
    mask = _cap_mask(mesh, args.size)
    metadata_path = args.source_texture_dir / "bread_texture_sources.json"
    metadata = (
        json.loads(metadata_path.read_text())
        if metadata_path.exists() else {}
    )
    face_metadata = (metadata.get("front", {}), metadata.get("back", {}))
    reports = []
    for name, face_meta in zip(FACE_NAMES, face_metadata):
        edge_rgb = face_meta.get("edge_rgb")
        edge_bgr = edge_rgb[::-1] if edge_rgb is not None else None
        reports.append(_refine_one(
            args.source_texture_dir / name,
            args.output_texture_dir / name,
            mask,
            float(mesh.extents[0]),
            float(mesh.extents[2]),
            args.crust_width_mm,
            args.transition_mm,
            edge_bgr,
        ))

    args.output_texture_dir.mkdir(parents=True, exist_ok=True)
    for name in ("bread_side_upright.png", "bread_texture_sources.json"):
        source = args.source_texture_dir / name
        if source.exists():
            shutil.copy2(source, args.output_texture_dir / name)
    cv2.imwrite(str(args.output_texture_dir / "exact_cap_mask.png"), mask)
    report = {
        "schema": "bread_exact_face_boundary_v3",
        "mesh": str(args.mesh),
        "texture_size_px": [args.size, args.size],
        "metric_extents_mm": [
            float(mesh.extents[0] * 1000.0),
            float(mesh.extents[2] * 1000.0),
        ],
        "faces": reports,
        "guarantee": (
            "the exact metric cap boundary owns the brown band; all texels "
            "outside it are crust-coloured and contain no camera background"
        ),
    }
    (args.output_texture_dir / "boundary_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(args.output_texture_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
