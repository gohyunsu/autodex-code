#!/usr/bin/env python3
"""Render object-frame conventions on the actual precision-task meshes."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


@dataclass(frozen=True)
class AssetView:
    object_id: str
    title: str
    mesh_path: Path
    axis_text: str
    symmetry_text: str
    origin_text: str
    color: str
    elev: float = 22.0
    azim: float = -58.0


AXIS_COLORS = {"X": "#ff4d4d", "Y": "#43d17a", "Z": "#4da3ff"}


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected a triangle mesh at {path}, got {type(mesh)!r}")
    return mesh


def draw_asset(ax, asset: AssetView) -> dict[str, object]:
    mesh = load_mesh(asset.mesh_path)
    triangles = np.asarray(mesh.triangles)
    ax.add_collection3d(
        Poly3DCollection(
            triangles,
            facecolor=asset.color,
            edgecolor=(0.92, 0.95, 1.0, 0.20),
            linewidth=0.18,
            alpha=0.78,
            zorder=1,
        )
    )

    origin = np.zeros(3, dtype=float)
    bounds = np.vstack((np.asarray(mesh.bounds), origin[None, :]))
    max_extent = float(max(np.ptp(bounds, axis=0).max(), 1e-6))
    arrow_length = 0.52 * max_extent
    for index, axis_name in enumerate(("X", "Y", "Z")):
        direction = np.zeros(3, dtype=float)
        direction[index] = arrow_length
        ax.quiver(
            *origin,
            *direction,
            color=AXIS_COLORS[axis_name],
            linewidth=3.3,
            arrow_length_ratio=0.13,
            normalize=False,
            zorder=20,
        )
        label_point = origin + 1.10 * direction
        ax.text(
            *label_point,
            axis_name,
            color=AXIS_COLORS[axis_name],
            fontsize=13,
            fontweight="bold",
            ha="center",
            va="center",
        )

    ax.scatter(*origin, color="white", edgecolor="#0b1118", s=42, depthshade=False)
    ax.text(
        *(origin + np.array([0.02, 0.02, 0.02]) * max_extent),
        "O",
        color="white",
        fontsize=9,
        fontweight="bold",
    )

    plot_min = np.minimum(bounds.min(axis=0), origin)
    plot_max = np.maximum(bounds.max(axis=0), origin + arrow_length)
    center = 0.5 * (plot_min + plot_max)
    radius = 0.62 * float(max((plot_max - plot_min).max(), max_extent))
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=asset.elev, azim=asset.azim)
    ax.set_axis_off()
    ax.set_facecolor("#0b1118")
    ax.set_title(asset.title, color="white", fontsize=15, fontweight="bold", pad=5)
    ax.text2D(
        0.5,
        0.055,
        f"{asset.axis_text}\n{asset.symmetry_text}",
        transform=ax.transAxes,
        color="#d8e2ec",
        fontsize=9.4,
        ha="center",
        va="bottom",
        linespacing=1.35,
    )
    return {
        "object_id": asset.object_id,
        "mesh_path": str(asset.mesh_path),
        "origin_m": [0.0, 0.0, 0.0],
        "origin_semantics": asset.origin_text,
        "axis_semantics": asset.axis_text,
        "symmetry": asset.symmetry_text,
        "bounds_m": np.asarray(mesh.bounds).tolist(),
    }


def build_assets(runtime_root: Path) -> list[AssetView]:
    object_root = runtime_root / "object_processing"
    return [
        AssetView(
            "bread_slice_rigid_v1",
            "BREAD SLICE",
            object_root / "bread_slice_rigid_v1/processed_data/mesh/simplified.obj",
            "X: face width   Y: thickness / slot normal   Z: bottom -> crown",
            "symmetry: none (crown, base, and faces remain directional)",
            "bottom-face center",
            "#d69c5b",
            elev=18,
            azim=-62,
        ),
        AssetView(
            "bread_slice_stand_v1",
            "BREAD HOLDER",
            object_root / "bread_slice_stand_v1/processed_data/mesh/simplified.obj",
            "X: trough length   Y: slot width   Z: upward placement direction",
            "symmetry: none",
            "center of the holder support footprint on its base plane",
            "#b8c4cf",
            elev=24,
            azim=-55,
        ),
        AssetView(
            "precision_key_cylinder_r15_h80",
            "CYLINDRICAL KEY",
            object_root / "precision_key_cylinder_r15_h80/processed_data/mesh/simplified.obj",
            "X,Y: radial plane   Z: longitudinal / insertion axis",
            "symmetry: D-infinity (yaw and end-for-end flip are equivalent)",
            "center of the z=0 end face",
            "#72dce6",
            elev=22,
            azim=-55,
        ),
        AssetView(
            "precision_socket_cylinder_gap_01mm",
            "CYLINDRICAL SOCKET",
            object_root
            / "precision_socket_cylinder_gap_01mm/processed_data/mesh/simplified.obj",
            "X,Y: radial/base plane   Z: bore axis toward the open rim",
            "symmetry: C-infinity (yaw equivalent; axial flip is not)",
            "socket body-axis center on the base plane",
            "#f1eee4",
            elev=23,
            azim=-54,
        ),
    ]


def render_grid(assets: list[AssetView], output_path: Path) -> list[dict[str, object]]:
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="#0b1118")
    fig.suptitle(
        "OBJECT-FRAME CONVENTIONS - ACTUAL RUNTIME MESHES",
        color="white",
        fontsize=19,
        fontweight="bold",
        y=0.965,
    )
    records = []
    for index, asset in enumerate(assets, start=1):
        ax = fig.add_subplot(
            2, 2, index, projection="3d", computed_zorder=False
        )
        records.append(draw_asset(ax, asset))
    fig.text(
        0.5,
        0.018,
        "X  red     Y  green     Z  blue     O  object-frame origin",
        color="#c8d3dc",
        fontsize=11,
        ha="center",
    )
    plt.subplots_adjust(
        left=0.025, right=0.975, top=0.91, bottom=0.065, wspace=0.02, hspace=0.09
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    return records


def render_individual(asset: AssetView, output_path: Path) -> dict[str, object]:
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="#0b1118")
    ax = fig.add_subplot(
        1, 1, 1, projection="3d", computed_zorder=False
    )
    record = draw_asset(ax, asset)
    fig.text(
        0.5,
        0.035,
        "X  red     Y  green     Z  blue     O  object-frame origin",
        color="#c8d3dc",
        fontsize=12,
        ha="center",
    )
    plt.subplots_adjust(left=0.04, right=0.96, top=0.92, bottom=0.08)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=Path("/home/hyunsu/precision_insertion_project/runtime/active_shared_data"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/home/hyunsu/precision_insertion_project/assets/"
            "bread_transfer_20261217/axis_visualization"
        ),
    )
    args = parser.parse_args()
    assets = build_assets(args.runtime_root)
    output_dir = args.output_dir.resolve()
    grid_path = output_dir / "axis_conventions_2x2_1920x1080.png"
    records = render_grid(assets, grid_path)
    for asset in assets:
        render_individual(asset, output_dir / f"{asset.object_id}_axes_1920x1080.png")
    manifest = {
        "render": str(grid_path),
        "axis_colors": AXIS_COLORS,
        "assets": records,
    }
    (output_dir / "axis_conventions.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(grid_path)


if __name__ == "__main__":
    main()

