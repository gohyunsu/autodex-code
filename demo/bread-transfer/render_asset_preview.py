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


def _bread_meshes(
    path: Path, texture_dir: Path | None = None
) -> list[pyrender.Mesh]:
    """Render independently photographed front, back, and crust surfaces."""
    source = trimesh.load(path, force="mesh", process=True)
    if texture_dir is None:
        face_paths = (None, None)
        side_texture = None
        side_color = (0.43, 0.30, 0.17, 1.0)
    else:
        import json

        metadata = json.loads(
            (texture_dir / "bread_texture_sources.json").read_text()
        )
        side_rgb = np.asarray(metadata["side_rgb_median"], dtype=np.float64) / 255.0
        side_color = (*side_rgb.tolist(), 1.0)
        face_paths = (
            texture_dir / "bread_front_25322639.png",
            texture_dir / "bread_back_25322639.png",
        )
        side_texture = Image.open(
            texture_dir / "bread_side_upright.png"
        ).convert("RGB")
    crust_material = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=side_color,
        baseColorTexture=side_texture,
        emissiveTexture=side_texture,
        emissiveFactor=(0.025, 0.025, 0.025) if side_texture else None,
        metallicFactor=0.0,
        roughnessFactor=0.96,
    )
    vertices = np.asarray(source.vertices)
    faces = np.asarray(source.faces)
    min_cap = np.all(
        np.isclose(vertices[faces, 1], source.bounds[0, 1], atol=1e-7), axis=1
    )
    max_cap = np.all(
        np.isclose(vertices[faces, 1], source.bounds[1, 1], atol=1e-7), axis=1
    )
    side_faces = faces[~(min_cap | max_cap)]
    used, inverse = np.unique(side_faces.reshape(-1), return_inverse=True)
    side_vertices = vertices[used].copy()
    center_x = float(np.mean(source.bounds[:, 0]))
    center_z = float(np.mean(source.bounds[:, 2]))
    side_uv = np.column_stack(
        (
            (
                np.arctan2(
                    side_vertices[:, 2] - center_z,
                    side_vertices[:, 0] - center_x,
                )
                % (2.0 * np.pi)
            )
            / (2.0 * np.pi),
            (side_vertices[:, 1] - source.bounds[0, 1])
            / (source.bounds[1, 1] - source.bounds[0, 1]),
        )
    )
    side_mesh = trimesh.Trimesh(
        vertices=side_vertices,
        faces=inverse.reshape((-1, 3)),
        visual=trimesh.visual.texture.TextureVisuals(uv=side_uv),
        process=False,
    )
    rendered = [
        pyrender.Mesh.from_trimesh(
            side_mesh, material=crust_material, smooth=True
        )
    ]
    for face_y, outward_sign, texture_path in (
        (float(source.bounds[0, 1]), -1.0, face_paths[0]),
        (float(source.bounds[1, 1]), 1.0, face_paths[1]),
    ):
        face_texture = (
            Image.open(texture_path).convert("RGB") if texture_path else None
        )
        face_material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=(1.0, 1.0, 1.0, 1.0)
            if face_texture
            else (0.80, 0.75, 0.58, 1.0),
            baseColorTexture=face_texture,
            emissiveTexture=face_texture,
            emissiveFactor=(0.025, 0.025, 0.025) if face_texture else None,
            metallicFactor=0.0,
            roughnessFactor=0.98,
        )
        face_mask = np.all(
            np.isclose(vertices[faces, 1], face_y, atol=1e-7), axis=1
        )
        cap_faces = faces[face_mask]
        used, inverse = np.unique(cap_faces.reshape(-1), return_inverse=True)
        cap_vertices = vertices[used].copy()
        cap_vertices[:, 1] = face_y + outward_sign * 0.00015
        uv = np.column_stack(
            (
                (cap_vertices[:, 0] - source.bounds[0, 0])
                / (source.bounds[1, 0] - source.bounds[0, 0]),
                (cap_vertices[:, 2] - source.bounds[0, 2])
                / (source.bounds[1, 2] - source.bounds[0, 2]),
            )
        )
        crumb = trimesh.Trimesh(
            vertices=cap_vertices,
            faces=inverse.reshape((-1, 3)),
            visual=trimesh.visual.texture.TextureVisuals(uv=uv),
            process=False,
        )
        rendered.append(
            pyrender.Mesh.from_trimesh(
                crumb, material=face_material, smooth=False
            )
        )
    return rendered



def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("asset_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--bread-texture-dir", type=Path)
    parser.add_argument(
        "--bread-mesh", type=Path,
        help="Optional appearance mesh; defaults to the processed metric mesh",
    )
    args = parser.parse_args()
    root = args.asset_root.expanduser().resolve()

    bread_id = "bread_slice_rigid_v1"
    holder_id = "bread_slice_stand_v1"
    bread_path = (
        args.bread_mesh.expanduser().resolve()
        if args.bread_mesh
        else root / "object_processing" / bread_id / "processed_data/mesh/simplified.obj"
    )
    holder_path = root / "object_processing" / holder_id / "processed_data/mesh/simplified.obj"
    bread_meshes = _bread_meshes(bread_path, args.bread_texture_dir)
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
