# Precision insertion thesis draft

This directory contains the undergraduate thesis on pose correction for
symmetric cylindrical peg-in-hole assembly. The primary experiment compares
one shared modular manipulation pipeline under three observation conditions:
planned open-loop execution, post-transfer endpoint estimation, and continuous
multi-view 6D tracking initialized before grasping. A proprioceptive contact
policy is positioned as an exploratory extension rather than primary evidence.

The 2026-10-30 endpoint-based success is presented as one representative
qualitative case. It demonstrates end-to-end executability but is not used as
quantitative evidence for either endpoint estimation or continuous tracking.
Primary claims are reserved for independent repeated runs. Each run starts
with zero accumulated correction and contains at most five attempts. Results
are reported as exact success counts, cumulative success
within the attempt budget, Wilson confidence intervals, absolute rate
differences, attempts to first success, stage-wise outcomes, failure modes,
pose-correction statistics, tracking continuity, and runtime distributions.
Multiple attempts from one run are not counted as independent samples.

## Outputs

- `precision_insertion_thesis_ko.md`: authoritative editable source
- `precision_insertion_thesis_ko.pdf`: A4 review PDF
- `precision_insertion_thesis_ko.docx`: editable Word export
- `precision_insertion_thesis_ko.html`: self-contained PDF-rendering input
- `assets/`: report figures and the linked closed-loop GIF
- `assets/source/`: presentation-style composites used only to derive the
  camera-specific evidence crops

Before submission, confirm the submission and degree dates on the cover.

## Physical evidence

- Attempt:
  `/mnt/paradex2/hyunsu/precision_insertion/runs/zerodex_capture4/precision-insertion/inspire/precision_key_cylinder_r15_h80/attempt_3c8ff1b830d347a2b8c45aa7ae1a5363`
- Session:
  `/mnt/paradex2/hyunsu/precision_insertion/runs/zerodex_capture4/precision-insertion/inspire/precision_key_cylinder_r15_h80/_pipeline_runs/20261030_222800_220645_219060`
- Canonical visualization:
  `/mnt/paradex2/hyunsu/precision_insertion/runs/zerodex_capture4/2026/10/30/20261030_222800_220645_219060/visualizations/closed_loop_multiview_without_25305462`
- Thesis presentation GIFs and physical execution clip:
  `/mnt/paradex2/hyunsu/precision_insertion/development/zerodex_capture4/visualizations/thesis_20261103/success_20261030`

Camera `25305462` is omitted only from figures for this episode because it was
physically disturbed after calibration. The report does not define a permanent
camera blacklist.

## Rebuild

The DOCX postprocessor requires the `python-docx` package in the selected
Python environment.

```bash
cd /home/hyunsu/autodex-code/demo/precision-insertion/reports/thesis_draft_20261102
python3 make_figures.py

pandoc precision_insertion_thesis_ko.md \
  --from markdown+tex_math_dollars+tex_math_single_backslash \
  --toc --standalone --mathml \
  --css report.css --self-contained --resource-path=. \
  -o precision_insertion_thesis_ko.html

pandoc precision_insertion_thesis_ko.md \
  --from markdown+tex_math_dollars+tex_math_single_backslash \
  --toc --resource-path=. \
  -o precision_insertion_thesis_ko.raw.docx

python3 finalize_docx.py \
  precision_insertion_thesis_ko.raw.docx \
  precision_insertion_thesis_ko.docx

google-chrome --headless --disable-gpu --no-sandbox \
  --disable-dev-shm-usage --no-pdf-header-footer \
  --print-to-pdf="$PWD/precision_insertion_thesis_ko.pdf" \
  "file://$PWD/precision_insertion_thesis_ko.html"
```
