"""
Generate high-DPI publication-style PNG figures in artifacts/ from eval_results.json
for repository documentation & reproducible inspection.
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")


def main():
    with open(os.path.join(ARTIFACTS_DIR, "eval_results.json"), "r", encoding="utf-8") as f:
        ev = json.load(f)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), dpi=160)
    fig.patch.set_facecolor("#0b101b")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.grid(True, alpha=0.18, linestyle="--")

    # 1. Rate-Distortion Pareto Frontier (Exp 1)
    ax = axes[0, 0]
    pts = ev["exp1_rate_distortion_ge30"]
    fam_style = {
        "Raw": ("#ef4444", "X", 95, "Raw Matrices (816B)"),
        "Classical": ("#f59e0b", "s", 60, "Classical Linear-DR (36-69B)"),
        "Classical-Strong": ("#a855f7", "D", 60, "Classical Curvilinear-DR (36B)"),
        "Ablation": ("#ec4899", "^", 65, "Stateless FSQ-AE (12B, no dyn)"),
        "SLDC": ("#38bdf8", "o", 75, "SLDC Fixed-Rate (12B/8B/5B)"),
        "SLDC-Adaptive": ("#22c55e", "*", 130, "SLDC Surprise-Gated Adaptive"),
    }
    seen = set()
    for p in pts:
        col, mk, sz, lbl = fam_style[p["family"]]
        ax.scatter(p["bitrate_kbps"], p["mpjpe_cm"], c=col, marker=mk, s=sz,
                   label=lbl if p["family"] not in seen else None, zorder=4, edgecolors="#0b101b", linewidths=0.7)
        seen.add(p["family"])
    # Connect SLDC curve
    sldc_pts = sorted([p for p in pts if p["family"] == "SLDC"], key=lambda x: x["bitrate_kbps"])
    ax.plot([p["bitrate_kbps"] for p in sldc_pts], [p["mpjpe_cm"] for p in sldc_pts], color="#38bdf8", lw=2.0, alpha=0.85)
    cs_pts = sorted([p for p in pts if p["family"] == "Classical-Strong"], key=lambda x: x["bitrate_kbps"])
    ax.plot([p["bitrate_kbps"] for p in cs_pts], [p["mpjpe_cm"] for p in cs_pts], color="#a855f7", lw=1.6, ls="--", alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Bitrate per Entity (kbps, log scale)")
    ax.set_ylabel("3D Joint MPJPE (cm, lower is better)")
    ax.set_title("Exp 1: Rate-Distortion Pareto (30% Gilbert-Elliott Bursty Loss)")
    ax.legend(fontsize=8, framealpha=0.6, loc="upper right")

    # 2. Packet Loss Resilience Sweep (Exp 2)
    ax = axes[0, 1]
    rows = ev["exp2_loss_sweep"]
    xs = [r["loss_pct"] for r in rows]
    for key, lbl, col, ls, lw in [
        ("raw_zoh_30hz", "Raw ZOH (195.8 kbps)", "#ef4444", ":", 1.8),
        ("linear_dr_10hz_iso", "Linear-DR @10Hz (2.88 kbps)", "#f59e0b", "-", 1.8),
        ("curv_dr_10hz_iso", "Curv-DR @10Hz (2.88 kbps)", "#a855f7", "--", 1.8),
        ("stateless_fsq_30hz", "Stateless FSQ (2.88 kbps)", "#ec4899", "-.", 1.8),
        ("sldc_lod0_10hz", "SLDC-LOD0 @10Hz (0.96 kbps)", "#38bdf8", "--", 2.3),
        ("sldc_lod0_30hz", "SLDC-LOD0 @30Hz (2.88 kbps)", "#22c55e", "-", 2.6),
    ]:
        ax.plot(xs, [r[key]["mpjpe_cm"] for r in rows], label=lbl, color=col, ls=ls, lw=lw, marker="o", ms=4.5)
    ax.set_xlabel("Gilbert-Elliott Bursty Packet Loss (%)")
    ax.set_ylabel("3D Joint MPJPE (cm)")
    ax.set_title("Exp 2: Packet Loss Resilience (0% -> 50% Bursty Loss)")
    ax.legend(fontsize=8, framealpha=0.6, loc="upper left")

    # 3. MMO Bandwidth Scaling (Exp 5)
    ax = axes[1, 0]
    tbl = ev["exp5_mmo_scaling"]["table"]
    ns = [r["entities"] for r in tbl]
    for key, lbl, col, ls, lw in [
        ("raw_matrices_mbps", "Raw 17x(3x4) Matrices (816B)", "#ef4444", "-", 2.0),
        ("quat_pose_30hz_mbps", "Smallest-3 Quat Pose (69B @30Hz)", "#f59e0b", "-", 1.8),
        ("compact_dof_30hz_mbps", "Compact 20-DOF (36B @30Hz)", "#a855f7", "--", 1.8),
        ("cloud_video_1080p60_mbps", "Cloud Gaming 1080p60 Video", "#94a3b8", ":", 1.8),
        ("sldc_hier_adaptive_mbps", "SLDC Hier-LOD Broadcast (15/10/10Hz)", "#22c55e", "-", 2.8),
    ]:
        ax.plot(ns, [r[key] for r in tbl], label=lbl, color=col, ls=ls, lw=lw, marker="o", ms=4.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Simultaneous Articulated 3D Entities (17 joints each)")
    ax.set_ylabel("Total Client Downstream Bandwidth (Mbps, log)")
    ax.set_title("Exp 5: MMO Bandwidth Scaling (10 -> 1,000 Entities)")
    ax.legend(fontsize=8, framealpha=0.6, loc="upper left")

    # 4. Emergent Semantic Latent Manifold PCA (Exp 6)
    ax = axes[1, 1]
    sem = ev["exp6_latency_and_semantics"]
    pts_pca = np.array(sem["pca_points"])
    bcols = ["#94a3b8", "#38bdf8", "#a855f7", "#22c55e", "#ef4444", "#f59e0b", "#ec4899"]
    for b_id, b_name in enumerate(sem["behavior_names"]):
        sub = pts_pca[pts_pca[:, 2] == b_id]
        ax.scatter(sub[:, 0], sub[:, 1], s=14, alpha=0.72, color=bcols[b_id], label=b_name.replace("_", " "))
    ax.set_title(
        f"Exp 6: Emergent Semantic Manifold (Probe: LOD0 {sem['linear_probe_lod0_acc_pct']:.1f}%, LOD2 {sem['linear_probe_lod2_acc_pct']:.1f}%)"
    )
    ax.set_xlabel("FSQ Latent PC-1")
    ax.set_ylabel("FSQ Latent PC-2")
    ax.legend(fontsize=7.8, framealpha=0.6, ncol=2)

    plt.tight_layout()
    out_png = os.path.join(ARTIFACTS_DIR, "benchmark_summary.png")
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved publication summary chart to {out_png}")


if __name__ == "__main__":
    main()
