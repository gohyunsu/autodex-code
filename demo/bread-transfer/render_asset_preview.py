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


def _bread_meshes(path: Path) -> list[pyrender.Mesh]:
    """Render a dark crust shell with light inset crumb on both broad faces."""
    source = trimesh.load(path, force="mesh", process=True)
    crust_material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(0.43, 0.30, 0.17, 1.0),
        metallicFactor=0.0,
        roughnessFactor=0.96,
    )
    crumb_material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(0.88, 0.70, 0.34, 1.0),
        metallicFactor=0.0,
        roughnessFactor=0.98,
    )
    rendered = [
        pyrender.Mesh.from_trimesh(
            source, material=crust_material, smooth=True
        )
    ]
    vertices = np.asarray(source.vertices)
    faces = np.asarray(source.faces)
    center_x = float(np.mean(source.bounds[:, 0]))
    center_z = float(np.mean(source.bounds[:, 2]))
    for face_y, outward_sign in (
        (float(source.bounds[0, 1]), -1.0),
        (float(source.bounds[1, 1]), 1.0),
    ):
        face_mask = np.all(
            np.isclose(vertices[faces, 1], face_y, atol=1e-7), axis=1
        )
        cap_faces = faces[face_mask]
        used, inverse = np.unique(cap_faces.reshape(-1), return_inverse=True)
        cap_vertices = vertices[used].copy()
        cap_vertices[:, 0] = center_x + 0.86 * (cap_vertices[:, 0] - center_x)
        cap_vertices[:, 2] = center_z + 0.86 * (cap_vertices[:, 2] - center_z)
        cap_vertices[:, 1] = face_y + outward_sign * 0.00015
        crumb = trimesh.Trimesh(
            vertices=cap_vertices,
            faces=inverse.reshape((-1, 3)),
            process=False,
        )
        rendered.append(
            pyrender.Mesh.from_trimesh(
                crumb, material=crumb_material, smooth=False
            )
        )
    return rendered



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
    bread_meshes = _bread_meshes(bread_path)
    holder = _mesh(holder_path, (0.46, 0.49, 0.54, 1.0), 0.90)

    scene = pyrender.Scene(
        bg_color=np.array([15, 17, 20, 255], dtype=np.uint8),
        ambient_light=np.array([0.024, 0.023, 0.022]))
    left_holder = np.eye(4)
    left_holder[:3, 3] = [-0.125, 0.0, 0.009]
    right_holder = np.eye(4)
    right_holder[:3, 3] = [0.125, 0.0, 0.009]
    scene.add(holder, pose=left_holder)
    scene.add(holder, pose=right_holder)

    seated = left_holder.copy()
    seated[:3, 3] += [0.0, 0.0, 0.005]
    for bread_mesh in bread_meshes:
        scene.add(bread_mesh, pose=seated)

    table = trimesh.creation.box(extents=(0.46, 0.32, 0.018))
    table.apply_translation((0.0, 0.0, 0.0))
    table_material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(0.15, 0.14, 0.13, 1.0),
        metallicFactor=0.01, roughnessFactor=0.94)
    scene.add(pyrender.Mesh.from_trimesh(
        table, material=table_material, smooth=False))

    camera = pyrender.PerspectiveCamera(yfov=np.deg2rad(43.0), aspectRatio=args.width / args.height)
    scene.add(camera, pose=_camera_pose((0.34, -0.50, 0.30), (-0.015, 0.0, 0.065)))
    key = pyrender.DirectionalLight(color=np.array([1.0, 0.94, 0.86]), intensity=0.34)
    scene.add(key, pose=_camera_pose((0.10, -0.20, 0.55), (0.0, 0.0, 0.05)))
    fill = pyrender.PointLight(color=np.array([0.78, 0.86, 1.0]), intensity=0.16)
    fill_pose = np.eye(4)
    fill_pose[:3, 3] = [-0.25, -0.12, 0.22]
    scene.add(fill, pose=fill_pose)
    rim = pyrender.PointLight(color=np.array([1.0, 0.76, 0.56]), intensity=0.10)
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
