#!/usr/bin/env python3
"""Render a clean preview of the reconstructed bread and two holder assets."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
from PIL import Image
import pyrender
import trimesh


def _camera_pose(eye, target) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, up, -forward))
    pose[:3, 3] = eye
    return pose


def _mesh(path: Path, color, roughness: float = 0.75) -> pyrender.Mesh:
    source = trimesh.load(path, force="mesh", process=True)
    material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=color, metallicFactor=0.02,
        roughnessFactor=roughness)
    return pyrender.Mesh.from_trimesh(source, material=material, smooth=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("asset_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()
    root = args.asset_root.expanduser().resolve()

    bread_id = "bread_slice_rigid_v1"
    holder_id = "bread_slice_stand_v1"
    bread_path = root / "object_processing" / bread_id / "processed_data/mesh/simplified.obj"
    holder_path = root / "object_processing" / holder_id / "processed_data/mesh/simplified.obj"
    bread = _mesh(bread_path, (0.35, 0.78, 0.10, 1.0), 0.65)
    holder = _mesh(holder_path, (0.86, 0.88, 0.92, 1.0), 0.48)

    scene = pyrender.Scene(
        bg_color=np.array([8, 12, 19, 255], dtype=np.uint8),
        ambient_light=np.array([0.035, 0.040, 0.055]))
    left_holder = np.eye(4)
    left_holder[:3, 3] = [-0.15, 0.0, 0.012]
    right_holder = np.eye(4)
    right_holder[:3, 3] = [0.10, 0.0, 0.012]
    scene.add(holder, pose=left_holder)
    scene.add(holder, pose=right_holder)

    seated = left_holder.copy()
    seated[:3, 3] += [0.025, 0.0, 0.005]
    scene.add(bread, pose=seated)

    table = trimesh.creation.box(extents=(0.46, 0.32, 0.018))
    table.apply_translation((0.0, 0.0, 0.0))
    table_material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(0.12, 0.15, 0.20, 1.0),
        metallicFactor=0.04, roughnessFactor=0.88)
    scene.add(pyrender.Mesh.from_trimesh(
        table, material=table_material, smooth=False))

    camera = pyrender.PerspectiveCamera(yfov=np.deg2rad(43.0), aspectRatio=args.width / args.height)
    scene.add(camera, pose=_camera_pose((0.34, -0.50, 0.30), (-0.015, 0.0, 0.065)))
    key = pyrender.DirectionalLight(color=np.ones(3), intensity=1.25)
    scene.add(key, pose=_camera_pose((0.10, -0.20, 0.55), (0.0, 0.0, 0.05)))
    fill = pyrender.PointLight(color=np.array([0.70, 0.82, 1.0]), intensity=2.8)
    fill_pose = np.eye(4)
    fill_pose[:3, 3] = [-0.25, -0.12, 0.22]
    scene.add(fill, pose=fill_pose)
    rim = pyrender.PointLight(color=np.array([1.0, 0.68, 0.40]), intensity=1.8)
    rim_pose = np.eye(4)
    rim_pose[:3, 3] = [0.26, 0.18, 0.24]
    scene.add(rim, pose=rim_pose)

    renderer = pyrender.OffscreenRenderer(args.width, args.height)
    color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    renderer.delete()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(color, mode="RGBA").convert("RGB").save(
        args.output, quality=95)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
