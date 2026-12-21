#!/usr/bin/env python3
"""Generate all publication-grade PDF figures for the Honors Technical Report
directly from the preserved workbench runs and human label CSVs.
"""
from __future__ import annotations

import csv
import json
import pathlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.optimize import linear_sum_assignment

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent
CHN_JOB = ROOT / "workbench-data/jobs/9e2159a54f1c"
OOD_JOB = ROOT / "workbench-data/jobs/8339a8e26948"
CHN_CSV = pathlib.Path("/home/user/Downloads/China_Italy_labels.csv")

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 8.8,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    }
)

NAVY = "#1b4f72"
TEAL = "#0e7c7b"
CRIMSON = "#c0392b"
AMBER = "#d4791b"
SLATE = "#4a5d6a"


def _box(ax, x, y, w, h, title, subtitle, fc, ec, title_color="#111111", title_fs=8.0, sub_fs=6.8):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.010,rounding_size=0.016",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.25,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h * 0.70,
        title,
        ha="center",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=sub_fs,
        color="#2c3e50",
        linespacing=1.24,
    )


def _arrow(ax, x0, y0, x1, y1, color="#34495e"):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5,head_width=2.8",
        color=color,
        linewidth=1.2,
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arr)


def make_fig1_pipeline_flow() -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.07, 1.0)
    ax.axis("off")

    # Top input banner
    _box(
        ax,
        0.06,
        0.84,
        0.88,
        0.13,
        "Inputs: Split-Screen Broadcast MP4 (Left / Right Houses)  +  Explicit Operator Calibration",
        "Point-and-line landmarks, 7-DOF regulation template, or direct 4-pt ring + hog (SHA-256 sealed, immutable)",
        fc="#eef5f9",
        ec=NAVY,
        title_color=NAVY,
        title_fs=8.1,
        sub_fs=6.9,
    )

    # Stage 1 container
    s1 = FancyBboxPatch(
        (0.02, 0.47),
        0.96,
        0.30,
        boxstyle="round,pad=0.010,rounding_size=0.016",
        facecolor="#fafcfd",
        edgecolor="#95a5a6",
        linewidth=1.0,
        linestyle="--",
    )
    ax.add_patch(s1)
    ax.text(
        0.035,
        0.748,
        "Stage 1 · Observations (two-pass active-window scheduling)",
        fontsize=7.9,
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
    )

    _box(
        ax,
        0.035,
        0.495,
        0.215,
        0.215,
        "Pre-Pass: Integrity",
        "10 s panel-change scan\n(diagnostic frozen-panel\ninterval report)",
        fc="#fef9e7",
        ec=AMBER,
        title_fs=7.8,
        sub_fs=6.6,
    )
    _box(
        ax,
        0.285,
        0.495,
        0.305,
        0.215,
        "Pass 1: Detection & Track",
        "stones_v4 YOLO (5 Hz, iGPU)\n+ ByteTrack (3 s buffer)\n+ dual-hog active schedule",
        fc="#eaf2f8",
        ec=NAVY,
        title_fs=7.8,
        sub_fs=6.6,
    )
    _box(
        ax,
        0.625,
        0.495,
        0.340,
        0.215,
        "Pass 2: Geometry & OCR",
        "1 Hz probe + 5 Hz active SIFT/RANSAC\n+ YOLOv8n-seg mask + height shift $M_h$\n+ 20 s RapidOCR scoreboard poll",
        fc="#e8f6f3",
        ec=TEAL,
        title_fs=7.8,
        sub_fs=6.5,
    )

    _arrow(ax, 0.50, 0.84, 0.44, 0.775)
    _arrow(ax, 0.255, 0.602, 0.282, 0.602)
    _arrow(ax, 0.595, 0.602, 0.622, 0.602)

    # Stages 2, 3, 4
    _box(
        ax,
        0.02,
        0.20,
        0.285,
        0.195,
        "Stage 2 · Stone Colour",
        "OpenCLIP ViT-B-32 (zero-shot)\nGOP-aware sequential decode\nTimestamped red / yellow crops",
        fc="#eaf2f8",
        ec=NAVY,
        title_fs=7.9,
        sub_fs=6.6,
    )
    _box(
        ax,
        0.355,
        0.20,
        0.290,
        0.195,
        "Stage 3 · Handoff & Rink",
        "Metric hog crossings (L / M / D)\nCross-view temporal+colour link\nShared 34.747 m sheet coords",
        fc="#e8f6f3",
        ec=TEAL,
        title_fs=7.9,
        sub_fs=6.6,
    )
    _box(
        ax,
        0.695,
        0.20,
        0.285,
        0.195,
        "Stage 4 · Boards & Score",
        "Earliest quiet-board settle\nHard-sphere swap repair\nRadial scoring + kinematics",
        fc="#fdedec",
        ec=CRIMSON,
        title_fs=7.9,
        sub_fs=6.6,
    )

    _arrow(ax, 0.795, 0.49, 0.165, 0.405)
    _arrow(ax, 0.310, 0.298, 0.350, 0.298)
    _arrow(ax, 0.650, 0.298, 0.690, 0.298)

    # Stage 5 bottom output
    _box(
        ax,
        0.08,
        0.01,
        0.84,
        0.12,
        "Stage 5 · Synchronized Viewers & Provenance Bundle",
        "Throws viewer · Top-view trajectories · Stone observations · Calibration evidence · summary.json",
        fc="#f4f6f7",
        ec=SLATE,
        title_color="#1c2833",
        title_fs=8.0,
        sub_fs=6.8,
    )
    _arrow(ax, 0.835, 0.195, 0.66, 0.135)
    _arrow(ax, 0.50, 0.195, 0.50, 0.135)

    # Cleanly spaced provenance legend
    legend_items = [
        (0.03, "#eaf2f8", NAVY, "Learned model"),
        (0.24, "#e8f6f3", TEAL, "Classical geometry / handoff"),
        (0.54, "#fdedec", CRIMSON, "Physics & scoring rules"),
        (0.78, "#fef9e7", AMBER, "Diagnostic probe"),
    ]
    for lx, fc, ec, lbl in legend_items:
        ax.add_patch(
            FancyBboxPatch(
                (lx, -0.055),
                0.020,
                0.030,
                boxstyle="round,pad=0.002",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.0,
            )
        )
        ax.text(lx + 0.027, -0.040, lbl, fontsize=7.0, va="center", ha="left", color="#2c3e50")

    fig.savefig(OUT / "fig1_pipeline_flow.pdf")
    plt.close(fig)


def make_fig2_worked_throw() -> None:
    agg = json.loads((CHN_JOB / "result/aggregate-rink.json").read_text())
    ae = [e for e in agg["events"] if e["candidate_id"] == "M00041"][0]

    dep_seg = [s for s in ae["segments"] if s["role"] == "departure"][0]
    rec_seg = [s for s in ae["segments"] if s["role"] == "receiving"][0]

    TEE = 34.747
    dep_ha = np.array([p["rink_position_m"] for p in dep_seg["geometry_samples"] if p.get("rink_position_m")])
    dep_ice = np.array([[p["top_view_m"][0], -p["top_view_m"][1]] for p in dep_seg["geometry_samples"] if p.get("top_view_m")])

    rec_pts = [p for p in rec_seg["geometry_samples"] if p.get("rink_position_m") and p["time_s"] <= 4845.6]
    rec_ha = np.array([p["rink_position_m"] for p in rec_pts])
    rec_ice = np.array([[p["top_view_m"][0], TEE - p["top_view_m"][1]] for p in rec_pts])

    raw = {6700: [], 7168: []}
    with open(CHN_JOB / "observations/match-observations.jsonl") as fh:
        for line in fh:
            row = json.loads(line)
            t = row["time_s"]
            if 4843.4 <= t <= 4846.6:
                for s in row["boards"]["right"]["stones"]:
                    tid = s.get("tracker_id")
                    if tid in raw and s.get("height_adjusted_local_m") is not None:
                        raw[tid].append((round(t, 2), s["height_adjusted_local_m"][0], s["height_adjusted_local_m"][1]))

    r67 = np.array(raw[6700])
    r71 = np.array(raw[7168])
    yel_rep = np.vstack([r71[r71[:, 0] < 4845.0], r67[r67[:, 0] >= 4845.0]])
    red_rep = np.vstack([r67[r67[:, 0] < 4845.0], r71[r71[:, 0] >= 4845.0]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.85), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.28})

    # --- Panel (a): Full-sheet trajectory + height parallax shift ---
    ax1.axhline(6.401, color=SLATE, ls=":", lw=0.9, alpha=0.7)
    ax1.axhline(TEE - 6.401, color=SLATE, ls=":", lw=0.9, alpha=0.7)
    ax1.axhline(TEE, color="#7f8c8d", ls="--", lw=0.8, alpha=0.6)
    ax1.text(0.45, 6.8, "Left hog (6.40 m)", fontsize=6.9, color=SLATE)
    ax1.text(0.45, TEE - 6.0, "Right hog (28.35 m)", fontsize=6.9, color=SLATE)
    ax1.text(0.40, TEE + 0.55, "Receiving tee (34.75 m)", fontsize=6.9, color=SLATE)

    ax1.plot(dep_ice[:, 0], dep_ice[:, 1], color="#7f8c8d", ls="--", lw=1.25, label=r"Flat ice projection ($z=0$)")
    ax1.plot(rec_ice[:, 0], rec_ice[:, 1], color="#7f8c8d", ls="--", lw=1.25)
    ax1.plot(dep_ha[:, 0], dep_ha[:, 1], color=NAVY, lw=2.0, marker="o", ms=2.4, label=r"Height-adjusted ($h=0.068$ m): left")
    ax1.plot(rec_ha[:, 0], rec_ha[:, 1], color=AMBER, lw=2.0, marker="o", ms=2.0, label=r"Height-adjusted ($h=0.068$ m): right")

    p_dep_end = dep_ha[-1]
    p_rec_start = rec_ha[0]
    ax1.plot([p_dep_end[0], p_rec_start[0]], [p_dep_end[1], p_rec_start[1]], color=TEAL, ls=":", lw=1.9)
    ax1.annotate(
        "Cross-view handoff\n1.00 s · 4.72 m (4.72 m/s)\nlateral diff = 3 mm",
        xy=(p_dep_end[0], 0.5 * (p_dep_end[1] + p_rec_start[1])),
        xytext=(0.12, 17.5),
        fontsize=7.0,
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.24", fc="#e8f6f3", ec=TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0),
    )

    idx_p = 24
    ax1.annotate(
        "Height parallax shift\n+60 cm near house",
        xy=(rec_ha[idx_p, 0], rec_ha[idx_p, 1]),
        xytext=(-1.38, 29.8),
        fontsize=7.0,
        color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.24", fc="#fdedec", ec=CRIMSON, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
    )

    ax1.set_xlim(-1.48, 1.48)
    ax1.set_ylim(4.8, 37.8)
    ax1.set_xlabel("Lateral rink coordinate $x$ (m)")
    ax1.set_ylabel("Longitudinal rink coordinate $y$ (m)")
    ax1.set_title("(a) Full-Sheet Throw M00041 & Parallax")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.9)

    # --- Panel (b): Hard-Sphere Collision Swap Repair in House ---
    for r_m, fc, ec in [(1.829, "#dceaf5", "#3b75a8"), (1.219, "#ffffff", "#7f8c8d"), (0.610, "#fadbd8", "#c0392b")]:
        ax2.add_patch(Circle((0, 0), r_m, facecolor=fc, edgecolor=ec, lw=0.9, alpha=0.55, zorder=0))
    ax2.axhline(0, color="#95a5a6", lw=0.6, ls=":", zorder=1)
    ax2.axvline(0, color="#95a5a6", lw=0.6, ls=":", zorder=1)

    p67_prev = r67[r67[:, 0] == 4844.8][0]
    p67_cur = r67[r67[:, 0] == 4845.0][0]
    p71_prev = r71[r71[:, 0] == 4844.8][0]
    p71_cur = r71[r71[:, 0] == 4845.0][0]
    ax2.plot([p67_prev[1], p67_cur[1]], [p67_prev[2], p67_cur[2]], color="#444444", ls="--", lw=1.5, zorder=3, label=r"Raw ByteTrack swap ($d=1.48$ m)")
    ax2.plot([p71_prev[1], p71_cur[1]], [p71_prev[2], p71_cur[2]], color="#444444", ls="--", lw=1.5, zorder=3)

    ax2.plot(yel_rep[:, 1], yel_rep[:, 2], color=AMBER, lw=2.2, marker="o", ms=2.8, zorder=4, label="Repaired Yellow (delivered, sticks)")
    ax2.plot(red_rep[:, 1], red_rep[:, 2], color=CRIMSON, lw=2.2, marker="s", ms=2.8, zorder=4, label="Repaired Red (struck, exits)")

    ax2.scatter([yel_rep[-1, 1]], [yel_rep[-1, 2]], s=80, facecolor="#f4d03f", edgecolor="#7d6608", lw=1.3, zorder=6)
    ax2.scatter([red_rep[-1, 1]], [red_rep[-1, 2]], s=80, facecolor=CRIMSON, edgecolor="#641e16", lw=1.3, zorder=6)

    ax2.scatter([0.255], [-1.347], s=55, facecolor="#e6b0aa", edgecolor=CRIMSON, lw=1.0, zorder=5)
    ax2.text(0.38, -1.42, "Red #2\n(1.37 m)", fontsize=6.7, color=CRIMSON)

    ax2.annotate(
        "Swap step (0.2 s)\n1.48 m -> 0.39 m\n+ red/yellow flip",
        xy=(-0.22, 0.36),
        xytext=(0.45, 1.38),
        fontsize=6.9,
        color="#1c2833",
        bbox=dict(boxstyle="round,pad=0.24", fc="#fef9e7", ec=AMBER, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0),
    )
    ax2.annotate(
        "Yellow sticks\n(0.74 m, shot 1)",
        xy=(yel_rep[-1, 1], yel_rep[-1, 2]),
        xytext=(-1.92, 1.35),
        fontsize=6.8,
        fontweight="bold",
        color="#9a5b00",
        arrowprops=dict(arrowstyle="->", color="#9a5b00", lw=0.9),
    )
    ax2.annotate(
        "Red exits\n(out of play)",
        xy=(red_rep[-2, 1], red_rep[-2, 2]),
        xytext=(-1.92, -1.35),
        fontsize=6.8,
        fontweight="bold",
        color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9),
    )

    ax2.set_xlim(-2.05, 2.15)
    ax2.set_ylim(-3.15, 2.55)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel("House local $x$ (m)")
    ax2.set_ylabel("House local $y$ (m, +toward hog)")
    ax2.set_title("(b) Collision ID-Swap Repair (House View)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.4)

    fig.savefig(OUT / "fig2_worked_throw.pdf")
    plt.close(fig)


def make_fig3_evaluation() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.45), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.28})

    splits = ["KOR-EST\nInitial Frozen\n(Val, N=122)", "KOR-EST\nDev Rebuild\n(Val, N=122)", "CHN-ITA\nFrozen Test\n(1080p, N=96)", "proxy_01\nOOD Transfer\n(480p, N=58)"]
    prec = [98.46, 100.0, 100.0, 94.55]
    rec = [52.46, 100.0, 100.0, 89.66]
    f1 = [68.45, 100.0, 100.0, 92.04]

    x = np.arange(len(splits))
    w = 0.25
    b1 = ax1.bar(x - w, prec, w, color=NAVY, label="Precision")
    b2 = ax1.bar(x, rec, w, color=TEAL, label="Recall")
    b3 = ax1.bar(x + w, f1, w, color=AMBER, label="F1")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            lbl = "100" if h >= 99.95 else f"{h:.1f}"
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, lbl, ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(splits, fontsize=7.3)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Event Detection Score (%)")
    ax1.set_title("(a) Event Detection Across Splits")
    ax1.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.94, fontsize=6.9)

    ends = np.arange(1, 7)
    official = [4, 2, -2, 3, 1, 2]
    board_only = [4, 2, -2, 2, 1, 2]

    w2 = 0.34
    ax2.axhline(0, color="#2c3e50", lw=0.9)
    ax2.bar(ends - w2 / 2, official, w2, color=NAVY, label="Official Score")
    ax2.bar(ends + w2 / 2, board_only, w2, color=TEAL, label="Board-Only (Zero OCR)")

    for i, (ov, bv) in enumerate(zip(official, board_only)):
        yo = ov + 0.16 if ov > 0 else ov - 0.18
        yb = bv + 0.16 if bv > 0 else bv - 0.18
        ax2.text(ends[i] - w2 / 2, yo, f"{abs(ov)}", ha="center", va="bottom" if ov > 0 else "top", fontsize=7.2, color=NAVY, fontweight="bold")
        ax2.text(ends[i] + w2 / 2, yb, f"{abs(bv)}", ha="center", va="bottom" if bv > 0 else "top", fontsize=7.2, color=TEAL, fontweight="bold")

    ax2.annotate(
        "Off by 1 stone\n(CHN +2 vs +3)",
        xy=(4 + w2 / 2, 2.25),
        xytext=(4.35, 3.65),
        fontsize=6.8,
        color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.22", fc="#fdedec", ec=CRIMSON, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9),
    )

    ax2.set_xticks(ends)
    ax2.set_xticklabels([f"End {e}" for e in ends])
    ax2.set_ylim(-3.85, 5.1)
    ax2.set_ylabel("Signed End Score (+CHN / -ITA)")
    ax2.set_title("(b) CHN-ITA Board Score (Zero OCR)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.8)

    fig.savefig(OUT / "fig3_evaluation.pdf")
    plt.close(fig)


def make_fig4_failure_modes() -> None:
    agg = json.loads((CHN_JOB / "result/aggregate-rink.json").read_text())
    events = agg["events"]
    with open(CHN_CSV, newline="", encoding="utf-8") as fh:
        labels = [float(r["time_s"]) for r in csv.DictReader(fh)]

    cost = np.full((len(labels), len(events)), 1e6)
    for i, lt in enumerate(labels):
        for j, ev in enumerate(events):
            dt = ev["event_prediction"]["crossing_time_s"] - lt
            if -20.0 <= dt <= 20.0:
                cost[i, j] = abs(dt)
    ri, ci = linear_sum_assignment(cost)

    offs_L, offs_M, offs_D = [], [], []
    for i, j in zip(ri, ci):
        dt = events[j]["event_prediction"]["crossing_time_s"] - labels[i]
        cid = events[j]["candidate_id"]
        if cid.startswith("L"):
            offs_L.append(dt)
        elif cid.startswith("M"):
            offs_M.append(dt)
        else:
            offs_D.append(dt)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.50), gridspec_kw={"width_ratios": [1.02, 1.15], "wspace": 0.28})

    bins = np.linspace(0, 19, 20)
    ax1.hist(
        [offs_L, offs_M, offs_D],
        bins=bins,
        stacked=True,
        color=[NAVY, TEAL, AMBER],
        edgecolor="white",
        linewidth=0.6,
        label=[f"Pixel line L (n={len(offs_L)})", f"Promoted receiving M (n={len(offs_M)})", f"Promoted departure D (n={len(offs_D)})"],
    )
    med = float(np.median(offs_L + offs_M + offs_D))
    ax1.axvline(med, color=CRIMSON, ls="--", lw=1.3, label=f"Median +{med:.2f} s")
    ax1.set_ylim(0, 29.0)
    ax1.set_xlabel("Predicted Crossing minus Human Release (s)")
    ax1.set_ylabel("Matched Throws (N = 96)")
    ax1.set_title("(a) CHN-ITA Timing & Receiving Promotion")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.4)

    metrics = ["Scheduled\nRegistration", "Resolved\nBoards", "Unique\nCam Links", "Mapped\nTraj. Coords"]
    chn_vals = [98.96, 100.0, 92.71, 99.60]
    ood_frozen = [99.997, 70.91, 16.36, 65.10]
    ood_fixed = [99.997, 70.91, 14.55, 99.93]

    x = np.arange(len(metrics))
    w = 0.25
    b1 = ax2.bar(x - w, chn_vals, w, color=NAVY, label="CHN-ITA (1080p frozen)")
    b2 = ax2.bar(x, ood_frozen, w, color=CRIMSON, label="proxy_01 (480p OOD, 3617536)")
    b3 = ax2.bar(x + w, ood_fixed, w, color=TEAL, label="proxy_01 (post-audit oblique fix)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            lbl = "100" if h >= 99.95 else f"{h:.1f}"
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, lbl, ha="center", va="bottom", fontsize=6.2, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=7.4)
    ax2.set_ylim(0, 144)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Coverage / Availability (%)")
    ax2.set_title("(b) 1080p Broadcast vs. 480p Oblique OOD")
    ax2.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.95, fontsize=6.6)

    fig.savefig(OUT / "fig4_failure_modes.pdf")
    plt.close(fig)


def main() -> None:
    make_fig1_pipeline_flow()
    make_fig2_worked_throw()
    make_fig3_evaluation()
    make_fig4_failure_modes()
    print("Generated all 4 polished PDF figures in", OUT)


if __name__ == "__main__":
    main()
