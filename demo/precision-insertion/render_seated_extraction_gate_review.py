#!/usr/bin/env python3
"""Render a report-backed review of seated-key extraction gates.

This is an explanatory scientific figure, not an execution claim.  Candidate
status and path sample counts are read directly from one saved plan report.
The cross-section uses the experiment's 80 mm key, 50 mm seated depth and
requested extraction/reset distances.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Wedge
import numpy as np


BG = "#101923"
PANEL = "#162532"
TEXT = "#EEF3F7"
MUTED = "#9FB0BD"
CYAN = "#28D7E5"
BLUE = "#3C82F6"
GREEN = "#22D69A"
RED = "#FF6470"
AMBER = "#FFB547"
GREY = "#526574"


def _style_axis(axis, title: str) -> None:
    axis.set_facecolor(PANEL)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title, loc="left", color=TEXT, fontsize=17,
                   fontweight="bold", pad=14)


def _candidate_panel(axis, report: dict) -> None:
    _style_axis(axis, "A  Symmetry-equivalent radial grasps")
    axis.set_aspect("equal")
    axis.set_xlim(-1.35, 1.35)
    axis.set_ylim(-1.30, 1.30)
    axis.add_patch(Circle((0, 0), .62, facecolor="#D9D8CF",
                          edgecolor=CYAN, linewidth=2.5, alpha=.95))
    axis.add_patch(Circle((0, 0), .34, facecolor="#E8E7DF",
                          edgecolor=BLUE, linewidth=2.2))
    axis.text(0, .03, "seated\nkey", ha="center", va="center",
              color=BG, fontsize=13, fontweight="bold")
    axis.text(0, -.83, "socket rim (top view)", ha="center",
              color=MUTED, fontsize=11)

    observed = {row["candidate_id"].split("/")[-1]: row
                for row in report["attempted_candidates"]}
    for index in range(8):
        stem = f"{index:03d}"
        angle = 2 * np.pi * index / 8
        inner = np.asarray([np.cos(angle), np.sin(angle)]) * .72
        outer = np.asarray([np.cos(angle), np.sin(angle)]) * 1.12
        row = observed.get(stem)
        if row is None:
            color, label = GREY, "not reached"
        elif row["status"] == "selected_complete_plan":
            color, label = GREEN, "selected"
        else:
            color, label = RED, "world collision"
        axis.add_patch(FancyArrowPatch(
            outer, inner, arrowstyle="-|>", mutation_scale=16,
            linewidth=3.2 if color == GREEN else 2.2, color=color))
        text_at = np.asarray([np.cos(angle), np.sin(angle)]) * 1.23
        axis.text(*text_at, stem, color=color, ha="center", va="center",
                  fontsize=10, fontweight="bold")
        if row is not None:
            axis.text(*(outer * .88), label, color=color, ha="center",
                      va="center", fontsize=7.8,
                      rotation=np.degrees(angle) + 90)

    axis.text(-1.25, -1.19,
              "Cylinder D∞ symmetry → 8 radial IK/collision variants\n"
              "Search stops at the first complete plan; grey is untested, not failed.",
              color=MUTED, fontsize=9.8, va="bottom")


def _cross_section_panel(axis, report: dict) -> None:
    _style_axis(axis, "B  Selected seated-key extraction geometry")
    axis.set_xlim(-45, 45)
    axis.set_ylim(-8, 112)
    axis.set_aspect("equal")
    # Socket wall and base, schematic dimensions faithful to task geometry.
    axis.add_patch(Rectangle((-25, 0), 10, 55, facecolor="#B7C0C8",
                             edgecolor=CYAN, linewidth=2))
    axis.add_patch(Rectangle((15, 0), 10, 55, facecolor="#B7C0C8",
                             edgecolor=CYAN, linewidth=2))
    axis.add_patch(Rectangle((-25, 0), 50, 7, facecolor="#B7C0C8",
                             edgecolor=CYAN, linewidth=2))
    # Key: 50 mm inside, 30 mm exposed.
    axis.add_patch(Rectangle((-15, 7), 30, 80, facecolor="#E7E4D7",
                             edgecolor=BLUE, linewidth=2.5))
    axis.text(0, 42, "key", ha="center", color=BG, fontsize=13,
              fontweight="bold", rotation=90)
    # Fingers around exposed portion; selected grasp centre is the key top.
    axis.add_patch(Rectangle((-33, 65), 12, 29, facecolor="#E4E7EB",
                             edgecolor=GREEN, linewidth=2))
    axis.add_patch(Rectangle((21, 65), 12, 29, facecolor="#E4E7EB",
                             edgecolor=GREEN, linewidth=2))
    axis.plot([-21, 21], [87, 87], color=GREEN, linewidth=1.8,
              linestyle="--")
    axis.text(0, 91, "selected grasp centre\n+40 mm from key centre",
              color=GREEN, ha="center", fontsize=10)
    axis.annotate("50 mm seated", xy=(29, 7), xytext=(35, 57), color=CYAN,
                  arrowprops=dict(arrowstyle="<->", color=CYAN, lw=1.8),
                  ha="left", va="center", fontsize=10)
    axis.annotate("30 mm exposed", xy=(-29, 57), xytext=(-39, 81),
                  color=AMBER,
                  arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.8),
                  ha="right", va="center", fontsize=10)
    axis.add_patch(FancyArrowPatch((0, 100), (0, 89), arrowstyle="-|>",
                                   mutation_scale=18, color=GREEN, lw=2.4))
    axis.add_patch(FancyArrowPatch((0, 61), (0, 105), arrowstyle="-|>",
                                   mutation_scale=18, color=AMBER, lw=3.0))
    axis.text(4, 103, f"withdraw {report['withdrawal_travel_m']*1000:.0f} mm",
              color=AMBER, fontsize=11, va="center")
    axis.text(-43, -5,
              "Intentional key–bore occupancy is allowed only during monotonic withdrawal.\n"
              "Gripper–socket, arm–world and self-collision remain active.",
              color=MUTED, fontsize=9.5, va="top")


def _timeline_panel(axis, report: dict) -> None:
    _style_axis(axis, "C  Complete-plan gates and executed reset")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    counts = report["sample_counts"]
    stages = [
        ("Open approach", counts["pickup_approach"], BLUE,
         "IK + arm/self/world collision"),
        ("Close / grasp", 1, GREEN,
         "Robotiq command; seated key remains fixed"),
        ("Axis withdrawal", counts["axis_withdrawal"], AMBER,
         "60 mm Jacobian stroke; hand–socket still checked"),
        ("Held transfer", counts["held_transfer"], "#A77BF3",
         "held-key + hand + arm collision"),
        ("Release / drop", 1, GREEN,
         "80 mm bottom clearance above original XY"),
        ("Lift + clear view", counts["post_release_lift"] +
         counts["open_retract"], CYAN,
         "open-hand lift and collision-checked retract"),
    ]
    total = sum(max(count, 8) for _, count, _, _ in stages)
    x = .04
    y = .79
    usable = .92
    for name, count, color, gate in stages:
        width = usable * max(count, 8) / total
        axis.add_patch(Rectangle((x, y), width, .085, facecolor=color,
                                 edgecolor="none"))
        x += width
    axis.text(.04, .91, "Path samples (length proportional)", color=MUTED,
              fontsize=10)
    for index, (name, count, color, gate) in enumerate(stages):
        yy = .67 - index * .102
        axis.add_patch(Circle((.065, yy), .016, color=color))
        axis.text(.10, yy + .012, name, color=TEXT, fontsize=11.5,
                  fontweight="bold", va="center")
        shown = f"{count} samples" if count > 1 else "event"
        axis.text(.42, yy + .012, shown, color=color, fontsize=10.5,
                  va="center", ha="right")
        axis.text(.10, yy - .025, gate, color=MUTED, fontsize=9.3,
                  va="center")
    axis.text(.04, .035,
              "Removed as over-conservative\n"
              "• key–socket collision during intentional bore withdrawal\n"
              "• exact rigid return to the old side-down pose",
              color=GREEN, fontsize=10.5, va="bottom")
    axis.text(.55, .035,
              "Kept because it prevents a real invalid motion\n"
              "• IK / arm and gripper collision\n"
              "• full extraction before lateral transfer",
              color=AMBER, fontsize=10.5, va="bottom")


def render(report_path: Path, output: Path) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    grid = fig.add_gridspec(1, 3, width_ratios=(1.05, .82, 1.20),
                            left=.028, right=.98, top=.88, bottom=.08,
                            wspace=.07)
    _candidate_panel(fig.add_subplot(grid[0, 0]), report)
    _cross_section_panel(fig.add_subplot(grid[0, 1]), report)
    _timeline_panel(fig.add_subplot(grid[0, 2]), report)
    fig.text(.03, .955, "SEATED-KEY EXTRACTION — WHAT IS ACTUALLY FILTERED?",
             color=TEXT, fontsize=24, fontweight="bold", va="top")
    fig.text(.03, .912,
             f"Saved plan {report['candidate_id']}  |  "
             f"selected offset {report['upright_grasp_above_center_m']*1000:.0f} mm  |  "
             "motion completed; visual landing verification pending",
             color=MUTED, fontsize=12, va="top")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor=BG, dpi=100)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.report.expanduser().resolve(),
           args.output.expanduser().resolve())
    print(args.output.expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
