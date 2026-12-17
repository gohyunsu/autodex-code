#!/usr/bin/env python3
"""Run FoundPose onboarding with Faiss K-means forced to CPU.

This process-local wrapper leaves the shared MV-GoTrack checkout unchanged.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import faiss
import torch

MVGOTRACK_ROOT = Path("/home/capture4/AutoDex/autodex/perception/thirdparty/MV-GoTrack")
ONBOARD_SCRIPT = MVGOTRACK_ROOT / "scripts/onboard_custom_mesh_for_foundpose.py"
if str(MVGOTRACK_ROOT) not in sys.path:
    sys.path.insert(0, str(MVGOTRACK_ROOT))

from utils import cluster_util, torch_helpers  # noqa: E402


def cpu_kmeans(samples, num_centroids, num_iter=50, verbose=True):
    """Drop-in replacement for utils.cluster_util.kmeans using CPU Faiss."""
    device = samples.device
    samples_cpu = samples.detach().to(device="cpu", dtype=torch.float32).numpy()
    num_dims = int(samples_cpu.shape[1])
    model = faiss.Kmeans(
        num_dims,
        int(num_centroids),
        niter=int(num_iter),
        gpu=False,
        verbose=bool(verbose),
        seed=0,
        spherical=False,
    )
    print(
        "[bread-onboard] CPU Faiss K-means: "
        f"samples={samples_cpu.shape[0]}, dims={num_dims}, "
        f"centroids={num_centroids}, iterations={num_iter}"
    )
    model.train(samples_cpu)
    centroid_distances, cluster_ids = model.index.search(samples_cpu, 1)
    return (
        torch_helpers.array_to_tensor(model.centroids).to(device),
        torch_helpers.array_to_tensor(cluster_ids[:, 0]).to(torch.int32).to(device),
        torch_helpers.array_to_tensor(centroid_distances[:, 0]).to(device),
    )


cluster_util.kmeans = cpu_kmeans
spec = importlib.util.spec_from_file_location("bread_foundpose_onboard", ONBOARD_SCRIPT)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not import onboarding script: {ONBOARD_SCRIPT}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.main()
