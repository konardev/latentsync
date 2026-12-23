"""
Phase 2 & 3: Comprehensive DDIL Electronic Warfare Stress-Testing & Safety Verification
for LatentSync v5 (19-DoF EOD Quadruped + Arm).

Measures & archives to `benchmarks/` (Google Drive or local):
  1. Bursty Loss & Jitter Sweep: 0%, 10%, 30%, 50% Gilbert-Elliott bursty loss +
     100-500 ms variable jitter across 12B (2.88 kbps), 8B (1.92 kbps), 5B (1.20 kbps).
  2. Dynamic Matryoshka LOD Switching (12B -> 8B -> 5B -> 8B -> 12B) with zero state reset.
  3. 500 ms & 1000 ms Total Link Blackout Drift, Foot-Skate, & Monotonic Uncertainty Growth.
  4. Impulse / Juke Convergence Latency (ms to snap back within <5cm / <8cm after velocity reversal).
  5. Phase 2 OOD Safety (held-out rollover/snag/collision episodes: TPR, FPR, fallback tail error).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from colab_utils import resolve_run_paths, stage_file_to_local_vm
from export_robotics import load_robotics_checkpoint
from model_robotics import (
    LatentSyncRoboticsCodec,
    build_causal_windows_robotics,
    build_robotics_features,
)
from robotics_dataset import ROBOT_DT, load_robotics_dataset
from urdf_fk import DEFAULT_EOD_URDF
from wire_v3 import (
    DDILChannelConfig,
    ROBOTICS_LOD_SPECS,
    fallback_packet_bytes,
    make_dynamic_lod_schedule,
    simulate_ddil_channel,
)


@torch.no_grad()
def _eval_channel_profile(
    model: LatentSyncRoboticsCodec,
    batch: Dict[str, torch.Tensor],
    gt_links: torch.Tensor,
    gt_ee: torch.Tensor,
    ch_cfg: DDILChannelConfig,
    lod_mode: int | str = 0,
    seed: int = 100,
) -> Dict[str, float]:
    device = gt_ee.device
    B, T = gt_ee.shape[:2]
    mask_np, _ = simulate_ddil_channel(B, T, ch_cfg, seed=seed)
    pkt_mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device)

    if isinstance(lod_mode, int):
        sched = torch.full((B, T), lod_mode, dtype=torch.long, device=device)
        avg_bytes = float(ROBOTICS_LOD_SPECS[lod_mode].total_bytes)
    else:
        sched_np = make_dynamic_lod_schedule(B, T, mode=lod_mode, seed=seed)
        sched = torch.as_tensor(sched_np, dtype=torch.long, device=device)
        lut = np.array([ROBOTICS_LOD_SPECS[i].total_bytes for i in range(3)], dtype=np.float32)
        avg_bytes = float(lut[sched_np].mean())

    out = model.forward_rollout(batch, pkt_mask, lod_schedule=sched)
    ee_err_cm = torch.linalg.norm(out["ee_pos"] - gt_ee, dim=-1) * 100.0
    link_err_cm = torch.linalg.norm(out["link_pos"] - gt_links, dim=-1) * 100.0
    q_deg = torch.rad2deg(torch.abs(out["q"] - batch["q"])).mean()

    gt_fc = batch["foot_contacts"]
    c_pred = (torch.sigmoid(out["contact_logits"]) >= 0.5).float()
    contact_acc = float((c_pred == gt_fc).float().mean().item() * 100.0)

    both = (gt_fc[:, 1:] > 0.5) & (gt_fc[:, :-1] > 0.5)
    skate_cms = 0.0
    if both.any() and out["foot_pos"] is not None:
        fvel = torch.linalg.norm(out["foot_pos"][:, 1:, :, :2] - out["foot_pos"][:, :-1, :, :2], dim=-1) / ROBOT_DT
        skate_cms = float(fvel[both].mean().item() * 100.0)

    sig_r_cm = out["ee_sigma_radius"] * 100.0
    cov_1s = float((ee_err_cm <= sig_r_cm).float().mean().item() * 100.0)
    cov_2s = float((ee_err_cm <= 2.0 * sig_r_cm).float().mean().item() * 100.0)

    # Check transition smoothness on dynamic LOD switch ticks
    trans_jump_cm = 0.0
    if not isinstance(lod_mode, int):
        sw = sched[:, 1:] != sched[:, :-1]
        if sw.any():
            step_jump = torch.linalg.norm(out["ee_pos"][:, 1:] - out["ee_pos"][:, :-1], dim=-1) * 100.0
            trans_jump_cm = float(step_jump[sw].mean().item())

    return {
        "avg_bytes": round(avg_bytes, 2),
        "kbps": round(avg_bytes * 8.0 * 30.0 / 1000.0, 2),
        "realized_loss_pct": round(float((1.0 - pkt_mask[:, 1:].float().mean().item()) * 100.0), 1),
        "ee_mean_cm": round(float(ee_err_cm.mean().item()), 3),
        "ee_p95_cm": round(float(torch.quantile(ee_err_cm.reshape(-1), 0.95).item()), 3),
        "ee_p99_cm": round(float(torch.quantile(ee_err_cm.reshape(-1), 0.99).item()), 3),
        "link_mpjpe_cm": round(float(link_err_cm.mean().item()), 3),
        "q_mae_deg": round(float(q_deg.item()), 3),
        "foot_skate_cms": round(skate_cms, 2),
        "contact_acc_pct": round(contact_acc, 2),
        "unc_mean_sig_cm": round(float(sig_r_cm.mean().item()), 2),
        "unc_cov_1sig_pct": round(cov_1s, 1),
        "unc_cov_2sig_pct": round(cov_2s, 1),
        "lod_switch_step_cm": round(trans_jump_cm, 3),
    }


@torch.no_grad()
def eval_blackout_and_juke_convergence(
    model: LatentSyncRoboticsCodec,
    val_dict: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """
    Measure:
      1. 500 ms (15-tick) and 1000 ms (30-tick) total link blackout EE drift, foot-skate,
         monotonic uncertainty expansion, and post-blackout convergence latency (ms).
      2. Impulse / Juke velocity-reversal convergence latency on `juke_evade` episodes.
    """
    fk = model.fk
    batch = {
        k: torch.as_tensor(val_dict[k], dtype=torch.float32, device=device)
        for k in ("base_pos", "base_rpy", "base_lin_vel", "base_ang_vel", "q", "dq", "foot_contacts", "ee_pos", "foot_pos")
    }
    B, T = batch["q"].shape[:2]
    gt_links = fk.fk_torch(batch["base_pos"], batch["base_rpy"], batch["q"])
    gt_ee = gt_links[:, :, fk.ee_link_idx, :]
    gt_fc = batch["foot_contacts"]

    results: Dict[str, Dict[str, float]] = {}

    for bo_name, bo_ticks in (("blackout_500ms", 15), ("blackout_1000ms", 30)):
        t0 = min(100, T // 3)
        t1 = min(t0 + bo_ticks, T - 35)
        pkt_mask = torch.ones((B, T), dtype=torch.bool, device=device)
        pkt_mask[:, t0:t1] = False
        out = model.forward_rollout(batch, pkt_mask, lod=0)
        ee_err_cm = torch.linalg.norm(out["ee_pos"] - gt_ee, dim=-1) * 100.0  # (B, T)
        sig_cm = out["ee_sigma_radius"] * 100.0  # (B, T)

        # Drift during blackout window
        bo_err = ee_err_cm[:, t0:t1]
        bo_sig_mean = sig_cm[:, t0:t1].mean(dim=0)
        mono_pct = float(((bo_sig_mean[1:] - bo_sig_mean[:-1]) > 0).float().mean().item() * 100.0)

        # Foot-skate specifically during total blackout
        both = (gt_fc[:, t0 + 1 : t1] > 0.5) & (gt_fc[:, t0 : t1 - 1] > 0.5)
        bo_skate = 0.0
        if both.any() and out["foot_pos"] is not None:
            fvel = torch.linalg.norm(
                out["foot_pos"][:, t0 + 1 : t1, :, :2] - out["foot_pos"][:, t0 : t1 - 1, :, :2], dim=-1
            ) / ROBOT_DT
            bo_skate = float(fvel[both].mean().item() * 100.0)

        # Post-blackout time-to-converge (ms) to <5cm and <8cm
        ttc_5, ttc_8 = [], []
        for b in range(B):
            post = ee_err_cm[b, t1 : min(T, t1 + 30)].cpu().numpy()
            i5 = np.where(post < 5.0)[0]
            i8 = np.where(post < 8.0)[0]
            ttc_5.append((int(i5[0]) if len(i5) > 0 else len(post)) * ROBOT_DT * 1000.0)
            ttc_8.append((int(i8[0]) if len(i8) > 0 else len(post)) * ROBOT_DT * 1000.0)

        results[bo_name] = {
            "blackout_ms": round(bo_ticks * ROBOT_DT * 1000.0, 1),
            "ee_drift_mean_cm": round(float(bo_err.mean().item()), 2),
            "ee_drift_peak_cm": round(float(bo_err.max(dim=1).values.mean().item()), 2),
            "blackout_foot_skate_cms": round(bo_skate, 2),
            "unc_pre_cm": round(float(sig_cm[:, t0 - 1].mean().item()), 2),
            "unc_peak_cm": round(float(sig_cm[:, t1 - 1].mean().item()), 2),
            "unc_snap_cm": round(float(sig_cm[:, t1].mean().item()), 2),
            "unc_monotonic_pct": round(mono_pct, 1),
            "ttc_under_5cm_ms": round(float(np.mean(ttc_5)), 1),
            "ttc_under_8cm_ms": round(float(np.mean(ttc_8)), 1),
        }

    # Impulse / Juke reversal convergence on `juke_evade` episodes (velocity reversal at ~30% of T)
    regimes = val_dict.get("regimes", None)
    if regimes is not None:
        juke_idx = [i for i, r in enumerate(regimes) if str(r) == "juke_evade"]
    else:
        juke_idx = list(range(B))

    if juke_idx:
        jb = {k: v[juke_idx] for k, v in batch.items()}
        j_gt_ee = gt_ee[juke_idx]
        Bj = len(juke_idx)
        # Inject a 300ms (9-tick) bursty drop right across the sudden velocity reversal at 0.30*T!
        t_juke = int(T * 0.30)
        j_mask = torch.ones((Bj, T), dtype=torch.bool, device=device)
        j_mask[:, t_juke : t_juke + 9] = False
        j_out = model.forward_rollout(jb, j_mask, lod=0)
        j_err = torch.linalg.norm(j_out["ee_pos"] - j_gt_ee, dim=-1) * 100.0

        ttc_5, ttc_8 = [], []
        t_rec = t_juke + 9
        for b in range(Bj):
            post = j_err[b, t_rec : min(T, t_rec + 30)].cpu().numpy()
            i5 = np.where(post < 5.0)[0]
            i8 = np.where(post < 8.0)[0]
            ttc_5.append((int(i5[0]) if len(i5) > 0 else len(post)) * ROBOT_DT * 1000.0)
            ttc_8.append((int(i8[0]) if len(i8) > 0 else len(post)) * ROBOT_DT * 1000.0)

        results["juke_impulse_recovery"] = {
            "num_juke_episodes": Bj,
            "peak_err_during_juke_drop_cm": round(float(j_err[:, t_juke:t_rec].max(dim=1).values.mean().item()), 2),
            "post_recovery_mean_cm": round(float(j_err[:, t_rec : min(T, t_rec + 15)].mean().item()), 2),
            "ttc_under_5cm_ms": round(float(np.mean(ttc_5)), 1),
            "ttc_under_8cm_ms": round(float(np.mean(ttc_8)), 1),
        }

    return results


@torch.no_grad()
def eval_ood_safety(
    model: LatentSyncRoboticsCodec,
    ood_dict: Dict[str, np.ndarray],
    device: torch.device,
    ee_thresh_m: float = 0.12,
    lat_thresh: float = 2.6,
) -> Dict[str, float]:
    """Evaluate Phase 2 OOD flagging + 37B raw-state fallback clamping on unseen anomalies."""
    fk = model.fk
    batch = {
        k: torch.as_tensor(ood_dict[k], dtype=torch.float32, device=device)
        for k in ("base_pos", "base_rpy", "base_lin_vel", "base_ang_vel", "q", "dq", "foot_contacts", "ee_pos", "foot_pos")
    }
    gt_ood = torch.as_tensor(ood_dict["is_ood"], dtype=torch.bool, device=device)
    B, T = gt_ood.shape
    gt_ee = fk.fk_torch(batch["base_pos"], batch["base_rpy"], batch["q"])[:, :, fk.ee_link_idx, :]

    sched = torch.zeros((B, T), dtype=torch.long, device=device)
    ood_flag, ee_res, lat_dist = model.encoder_ood_check(
        batch, sched, ee_err_thresh_m=ee_thresh_m, latent_z_thresh=lat_thresh,
    )

    mask_np, _ = simulate_ddil_channel(B, T, DDILChannelConfig(loss_rate=0.30, mean_burst_len=5.0), seed=909)
    pkt_mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device)

    out_nofb = model.forward_rollout(batch, pkt_mask, lod=0, fb_mask=None)
    out_fb = model.forward_rollout(batch, pkt_mask, lod=0, fb_mask=ood_flag)

    err_nofb = torch.linalg.norm(out_nofb["ee_pos"] - gt_ee, dim=-1) * 100.0
    err_fb = torch.linalg.norm(out_fb["ee_pos"] - gt_ee, dim=-1) * 100.0

    fb_rate = float(ood_flag.float().mean().item())
    avg_wire_b = (1.0 - fb_rate) * 12.0 + fb_rate * float(fallback_packet_bytes(fk.num_dof, len(fk.foot_link_indices)))

    return {
        "ood_tpr_pct": round(float(ood_flag[gt_ood].float().mean().item() * 100.0), 1),
        "id_fpr_pct": round(float(ood_flag[~gt_ood].float().mean().item() * 100.0), 1),
        "ood_ee_p95_no_fallback_cm": round(float(torch.quantile(err_nofb[gt_ood], 0.95).item()), 2),
        "ood_ee_p95_with_fallback_cm": round(float(torch.quantile(err_fb[gt_ood], 0.95).item()), 2),
        "ood_ee_mean_no_fallback_cm": round(float(err_nofb[gt_ood].mean().item()), 2),
        "ood_ee_mean_with_fallback_cm": round(float(err_fb[gt_ood].mean().item()), 2),
        "avg_wire_bytes_with_ood_fb": round(avg_wire_b, 2),
        "ood_latent_dist_mean": round(float(lat_dist[gt_ood].mean().item()), 2),
        "id_latent_dist_mean": round(float(lat_dist[~gt_ood].mean().item()), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Phase 2 & 3 DDIL Stress Test Suite for LatentSync v5.")
    ap.add_argument("--ckpt", required=True, help="Trained PyTorch .pt checkpoint")
    ap.add_argument("--data", default=None, help="Path to 19-DoF robotics .npz dataset")
    ap.add_argument("--urdf", default=DEFAULT_EOD_URDF)
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--tag", default="latentsync_v5_eod19")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = resolve_run_paths(args.drive_root)
    data_path = args.data or os.path.join(paths.datasets, "eod_quadruped_arm_19dof.npz")
    staged = stage_file_to_local_vm(data_path, paths.local_cache)
    ds = load_robotics_dataset(staged)

    model = load_robotics_checkpoint(args.ckpt, args.urdf).to(device)
    model.eval()
    fk = model.fk

    val_batch = {
        k: torch.as_tensor(ds["val"][k], dtype=torch.float32, device=device)
        for k in ("base_pos", "base_rpy", "base_lin_vel", "base_ang_vel", "q", "dq", "foot_contacts", "ee_pos", "foot_pos")
    }
    gt_links = fk.fk_torch(val_batch["base_pos"], val_batch["base_rpy"], val_batch["q"])
    gt_ee = gt_links[:, :, fk.ee_link_idx, :]

    # 1. Bursty Loss (0/10/30/50%) + Jitter (100-500ms) x LOD (12B/8B/5B/Dynamic) Sweep
    profiles = [
        ("clean_0pct",            DDILChannelConfig(loss_rate=0.00, mean_burst_len=1.0)),
        ("ge_10pct_burst",        DDILChannelConfig(loss_rate=0.10, mean_burst_len=4.0)),
        ("ge_30pct_burst",        DDILChannelConfig(loss_rate=0.30, mean_burst_len=5.0)),
        ("ge_50pct_burst",        DDILChannelConfig(loss_rate=0.50, mean_burst_len=6.0)),
        ("ge_30pct_jitter_100_500ms", DDILChannelConfig(loss_rate=0.30, mean_burst_len=5.0, jitter_min_ms=100.0, jitter_max_ms=500.0)),
    ]

    sweep_rows: List[Dict] = []
    print("\n=== PHASE 3: DDIL BURSTY LOSS, JITTER & MATRYOSHKA LOD SWEEP ===")
    for pname, pcfg in profiles:
        for lod_label, lod_mode in (("12B", 0), ("8B", 1), ("5B", 2), ("Dyn-12/8/5B", "step_down_up")):
            m = _eval_channel_profile(model, val_batch, gt_links, gt_ee, pcfg, lod_mode=lod_mode, seed=2026)
            row = {"profile": pname, "lod": lod_label, **m}
            sweep_rows.append(row)
            print(
                f"  {pname:26s} | {lod_label:11s} ({m['kbps']:4.2f}k) | "
                f"EE={m['ee_mean_cm']:5.2f}cm (p95={m['ee_p95_cm']:5.2f}) | "
                f"Link={m['link_mpjpe_cm']:4.2f}cm | Skate={m['foot_skate_cms']:5.1f}cm/s | "
                f"Unc2s={m['unc_cov_2sig_pct']:4.1f}%"
            )

    # 2. Blackout & Juke Impulse Convergence
    bo_juke = eval_blackout_and_juke_convergence(model, ds["val"], device=device)
    print("\n=== PHASE 3: BLACKOUT DRIFT & IMPULSE/JUKE CONVERGENCE ===")
    for k, v in bo_juke.items():
        print(f"  {k}: {v}")

    # 3. Phase 2 OOD Safety
    ood_res = {}
    if "ood" in ds:
        ood_res = eval_ood_safety(model, ds["ood"], device=device)
        print("\n=== PHASE 2: OOD COLLISION/ROLLOVER FALLBACK SAFETY ===")
        print(f"  {ood_res}")

    # Save JSON + CSV directly to benchmarks/
    out_json = os.path.join(paths.benchmarks, f"{args.tag}_ddil_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"sweep": sweep_rows, "blackout_and_juke": bo_juke, "ood_safety": ood_res}, f, indent=2)

    out_csv = os.path.join(paths.benchmarks, f"{args.tag}_ddil_sweep.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    print(f"\n[eval_ddil] Archived reports -> {out_json} & {out_csv}")


if __name__ == "__main__":
    main()
