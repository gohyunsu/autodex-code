# Rigid Bread Holder Transfer Assets

This branch adds pipeline-compatible geometry for moving a rigid bread model
between two identical printed holders. It does not yet claim a validated robot
grasp or transfer trajectory.

## Geometry method

- Bread face outline: four calibrated Capture4 views, SAM masks, a jointly
  optimized ChArUco board pose, and metric board-plane silhouette intersection.
- Bread thickness: Capture4 Fast-FoundationStereo on the near-parallel front
  pair. The latest extrinsic requires the automatic order
  `25322642 -> 25305462`; the legacy order produces invalid disparity.
- Holder: the supplied metric STL, rebased to the center of its support
  footprint on the base plane, and preserved as exact concave static collision.
- Bread collision: a convex collision proxy of the reconstructed watertight
  prism.

Measured bread dimensions are approximately `104.93 x 20.94 x 130.31 mm`
(width x thickness x height). The holder slot is `24 mm`, leaving `3.06 mm`
total nominal clearance.

Stereo validation used two independent flat captures. Their trimmed-mean
thicknesses are `20.941 mm` and `20.946 mm`; the surrounding table-plane
residual medians are `0.734 mm` and `0.741 mm`.

## Rebuild

```bash
cd /home/hyunsu/precision-moving-socket
PYTHONPATH=demo/bread-transfer:demo/precision-insertion \
  /home/hyunsu/.venvs/precision-foundpose/bin/python \
  demo/bread-transfer/build_assets.py \
  --evidence-root /home/hyunsu/precision_insertion_project/evidence \
  --calibration-dir /home/hyunsu/shared_data/handeye_calibration_jisoo/20261204_225313_franka/0/cam_param \
  --board-config demo/precision-insertion/config/zerodex_charuco_board11_50mm.json \
  --output-root /home/hyunsu/precision_insertion_project/assets/bread_transfer_20261217
```

Validate and render:

```bash
/home/hyunsu/.venvs/precision-foundpose/bin/python \
  demo/bread-transfer/validate_assets.py \
  /home/hyunsu/precision_insertion_project/assets/bread_transfer_20261217

/home/hyunsu/.venvs/precision-foundpose/bin/python \
  demo/bread-transfer/render_asset_preview.py \
  /home/hyunsu/precision_insertion_project/assets/bread_transfer_20261217 \
  /home/hyunsu/precision_insertion_project/assets/bread_transfer_20261217/bread_holder_preview_1920x1080.png

/home/hyunsu/.venvs/precision-vlm/bin/python \
  demo/bread-transfer/render_axis_conventions.py
```

The axis renderer uses the actual runtime meshes and produces a 1920x1080
comparison grid, one image per object, and a machine-readable convention
manifest under `axis_visualization/`.

`estimate_stereo_thickness.py` is intended to run in Capture4's existing
`object_6d` environment and reuses its Fast-FoundationStereo TensorRT engines.

## Remaining runtime onboarding

The mesh assets are ready for geometry-level use. Before autonomous transfer,
the bread and holder still need their runtime pose representations, one or more
Robotiq grasp candidates, collision-aware pick/transfer/place planning, and
physical validation of the seated transform and actual material compliance.
