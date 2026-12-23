"""
Phase 0, 1 & 2: Preemption-Resilient GPU Training Pipeline for LatentSync v5
(19-DoF EOD Quadruped + Arm, Sub-3 kbps Matryoshka FSQ 12B/8B/5B, Calibrated Uncertainty).

Supports:
  - Google Colab + Google Drive persistence (`--drive-root /content/drive/MyDrive/latentsync`)
  - Auto-staging Drive dataset to fast local VM SSD (`/content/latentsync_cache/`)
  - Preemption-safe atomic checkpointing every N epochs + `--resume auto`
  - Ephemeral sweeps: `colab run --gpu L4 src/train_robotics.py --lod 12 8 5 --out /content/drive/MyDrive/latentsync/checkpoints/`
  - End-effector (6x) & 4-foot contact stability (3x + stance slip + BCE) weighted URDF FK loss
  - Calibrated heteroscedastic uncertainty NLL loss (verifying monotonic growth during drops)
  - Automatic ~220 KB SLDCW v4 weight pack export upon completion
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from colab_utils import (
    JSONLRunLogger,
    atomic_torch_save,
    find_latest_checkpoint,
    resolve_run_paths,
    stage_file_to_local_vm,
)
from export_robotics import export_robotics_sldcw
from model_robotics import (
    ROBOTICS_MODEL_CONFIGS,
    LatentSyncRoboticsCodec,
    build_causal_windows_robotics,
    build_robotics_features,
    parameter_audit_robotics,
)
from robotics_dataset import (
    ROBOT_DT,
    build_robotics_corpus,
    load_robotics_dataset,
    save_robotics_dataset,
)
from urdf_fk import DEFAULT_EOD_URDF, URDFKinematics, wrap_angle_torch
from wire_v3 import (
    BYTES_TO_LOD,
    DDILChannelConfig,
    ROBOTICS_LOD_SPECS,
    make_dynamic_lod_schedule,
    simulate_ddil_channel,
)


class GPURoboticsCorpus:
    """Keeps the entire robotics training split resident on GPU for ultra-fast batch sampling."""

    def __init__(self, split_dict: Dict[str, np.ndarray], seq_len: int, device: torch.device):
        self.device = device
        self.seq_len = seq_len
        self.base_pos = torch.as_tensor(split_dict["base_pos"], dtype=torch.float32, device=device)
        self.base_rpy = torch.as_tensor(split_dict["base_rpy"], dtype=torch.float32, device=device)
        self.base_lin_vel = torch.as_tensor(split_dict["base_lin_vel"], dtype=torch.float32, device=device)
        self.base_ang_vel = torch.as_tensor(split_dict["base_ang_vel"], dtype=torch.float32, device=device)
        self.q = torch.as_tensor(split_dict["q"], dtype=torch.float32, device=device)
        self.dq = torch.as_tensor(split_dict["dq"], dtype=torch.float32, device=device)
        self.foot_contacts = torch.as_tensor(split_dict["foot_contacts"], dtype=torch.float32, device=device)
        self.ee_pos = torch.as_tensor(split_dict["ee_pos"], dtype=torch.float32, device=device)
        self.foot_pos = torch.as_tensor(split_dict["foot_pos"], dtype=torch.float32, device=device)

        self.num_ep, self.ep_len = self.q.shape[:2]
        assert self.ep_len >= seq_len, f"Episode len {self.ep_len} < seq_len {seq_len}"
        self.max_start = self.ep_len - seq_len
        self.offsets = torch.arange(seq_len, dtype=torch.long, device=device)

    @torch.no_grad()
    def sample_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        ep_idx = torch.randint(0, self.num_ep, (batch_size,), device=self.device)
        starts = torch.randint(0, self.max_start + 1, (batch_size,), device=self.device)
        t_idx = starts.unsqueeze(1) + self.offsets.unsqueeze(0)  # (B, seq_len)
        e_idx = ep_idx.unsqueeze(1).expand_as(t_idx)

        bp = self.base_pos[e_idx, t_idx].clone()
        br = self.base_rpy[e_idx, t_idx].clone()
        lv = self.base_lin_vel[e_idx, t_idx].clone()
        av = self.base_ang_vel[e_idx, t_idx].clone()
        q = self.q[e_idx, t_idx].clone()
        dq = self.dq[e_idx, t_idx].clone()
        fc = self.foot_contacts[e_idx, t_idx].clone()
        ee = self.ee_pos[e_idx, t_idx].clone()
        fp = self.foot_pos[e_idx, t_idx].clone()

        # Random world XY translation shift (tests infinite modular anchor wrap invariance!)
        shift_xy = torch.empty((batch_size, 1, 2), device=self.device).uniform_(-25.0, 25.0)
        bp[..., :2] = bp[..., :2] + shift_xy
        ee[..., :2] = ee[..., :2] + shift_xy
        fp[..., :2] = fp[..., :2] + shift_xy.unsqueeze(2)

        return {
            "base_pos": bp,
            "base_rpy": br,
            "base_lin_vel": lv,
            "base_ang_vel": av,
            "q": q,
            "dq": dq,
            "foot_contacts": fc,
            "ee_pos": ee,
            "foot_pos": fp,
        }


def compute_robotics_loss(
    model: LatentSyncRoboticsCodec,
    pred: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    link_weights: torch.Tensor,
    nll_weight: float = 0.08,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    End-Effector & Ground-Contact Weighted Robotics Loss + Calibrated Uncertainty NLL.
    """
    fk = model.fk
    gt_bp = batch["base_pos"]
    gt_br = batch["base_rpy"]
    gt_q = batch["q"]
    gt_fc = batch["foot_contacts"]
    gt_links = fk.fk_torch(gt_bp, gt_br, gt_q)
    gt_ee = gt_links[:, :, fk.ee_link_idx, :]

    p_links = pred["link_pos"]
    p_ee = pred["ee_pos"]
    p_bp = pred["base_pos"]
    p_br = pred["base_rpy"]
    p_q = pred["q"]

    # 1. Weighted whole-body link 3D position loss (EE=6x, feet=3x, wrists=2x, body=1x)
    link_err = torch.linalg.norm(p_links - gt_links, dim=-1)  # (B, T, L)
    loss_links = (link_err * link_weights.view(1, 1, -1)).mean()

    # 2. Dedicated high-priority End-Effector 3D position & velocity loss
    ee_diff = p_ee - gt_ee
    loss_ee_pos = torch.sqrt((ee_diff * ee_diff).sum(dim=-1) + 1e-8).mean()
    ee_vel_p = (p_ee[:, 1:] - p_ee[:, :-1]) / ROBOT_DT
    ee_vel_g = (gt_ee[:, 1:] - gt_ee[:, :-1]) / ROBOT_DT
    loss_ee_vel = F.smooth_l1_loss(ee_vel_p, ee_vel_g)

    # 3. Joint angle loss (extra weight on arm + gripper DoFs 12..18!)
    q_w = torch.ones(fk.num_dof, device=gt_q.device, dtype=gt_q.dtype)
    if fk.num_dof >= 19:
        q_w[12:18] = 2.0  # 6-DoF EOD arm
        q_w[18] = 3.0     # gripper jaw opening
    q_err = torch.abs(p_q - gt_q)
    loss_q = (q_err * q_w.view(1, 1, -1)).mean()

    # 4. Base pose & body velocity loss
    loss_base_pos = F.smooth_l1_loss(p_bp, gt_bp)
    d_rpy = wrap_angle_torch(p_br - gt_br)
    loss_base_rpy = F.smooth_l1_loss(d_rpy, torch.zeros_like(d_rpy))
    loss_vel = (
        F.smooth_l1_loss(pred["base_lin_vel"], batch["base_lin_vel"])
        + 0.5 * F.smooth_l1_loss(pred["base_ang_vel"], batch["base_ang_vel"])
    )

    # 5. Ground Contact Intent BCE + Stance Foot-Slip Penalty
    loss_contact = torch.tensor(0.0, device=gt_q.device)
    loss_slip = torch.tensor(0.0, device=gt_q.device)
    if model.num_feet > 0 and pred["foot_pos"] is not None:
        loss_contact = F.binary_cross_entropy_with_logits(pred["contact_logits"], gt_fc)
        p_fp = pred["foot_pos"]  # (B, T, 4, 3)
        stance_pair = (gt_fc[:, 1:] > 0.5) & (gt_fc[:, :-1] > 0.5)
        if stance_pair.any():
            foot_vel_xy = torch.linalg.norm(p_fp[:, 1:, :, :2] - p_fp[:, :-1, :, :2], dim=-1) / ROBOT_DT
            loss_slip = foot_vel_xy[stance_pair].mean()

    # 6. Calibrated Heteroscedastic Uncertainty Gaussian NLL Loss (detach pose error so
    #    uncertainty learns honest calibration without distorting pose gradients!)
    ee_abs_err = torch.abs(p_ee - gt_ee).detach()
    ee_sig = pred["ee_sigma"]
    nll_ee = 0.5 * ((ee_abs_err / ee_sig) ** 2 + 2.0 * torch.log(ee_sig)).mean()

    q_abs_err = torch.abs(p_q - gt_q).detach()
    q_sig = pred["q_sigma"]
    nll_q = 0.5 * ((q_abs_err / q_sig) ** 2 + 2.0 * torch.log(q_sig)).mean()

    bxy_err = torch.linalg.norm(p_bp[..., :2] - gt_bp[..., :2], dim=-1, keepdim=True).detach()
    bxy_sig = pred["base_xy_sigma"]
    nll_bxy = 0.5 * ((bxy_err / bxy_sig) ** 2 + 2.0 * torch.log(bxy_sig)).mean()

    loss_unc = nll_ee + 0.5 * nll_q + 0.5 * nll_bxy

    total = (
        6.0 * loss_ee_pos
        + 0.35 * loss_ee_vel
        + 3.0 * loss_links
        + 1.5 * loss_q
        + 2.0 * loss_base_pos
        + 1.5 * loss_base_rpy
        + 0.5 * loss_vel
        + 0.40 * loss_contact
        + 0.30 * loss_slip
        + nll_weight * loss_unc
    )

    stats = {
        "loss": float(total.item()),
        "ee_cm": float(loss_ee_pos.item() * 100.0),
        "link_cm": float(link_err.mean().item() * 100.0),
        "q_deg": float(math.degrees(q_err.mean().item())),
        "slip_cms": float(loss_slip.item() * 100.0),
        "nll": float(loss_unc.item()),
    }
    return total, stats


@torch.no_grad()
def evaluate_robotics_validation(
    model: LatentSyncRoboticsCodec,
    val_dict: Dict[str, np.ndarray],
    ood_dict: Optional[Dict[str, np.ndarray]],
    device: torch.device,
    loss_rate: float = 0.30,
    seed: int = 101,
) -> Dict[str, float]:
    """
    Evaluate across LOD-0 (12B), LOD-1 (8B), LOD-2 (5B), and Dynamic Mid-Stream Switching
    under 30% Gilbert-Elliott bursty loss + 500ms blackout uncertainty verification + OOD check.
    """
    model.eval()
    fk = model.fk
    batch = {
        k: torch.as_tensor(val_dict[k], dtype=torch.float32, device=device)
        for k in ("base_pos", "base_rpy", "base_lin_vel", "base_ang_vel", "q", "dq", "foot_contacts", "ee_pos", "foot_pos")
    }
    B, T = batch["q"].shape[:2]
    gt_links = fk.fk_torch(batch["base_pos"], batch["base_rpy"], batch["q"])
    gt_ee = gt_links[:, :, fk.ee_link_idx, :]
    gt_fc = batch["foot_contacts"]

    ch_cfg = DDILChannelConfig(loss_rate=loss_rate, mean_burst_len=5.0)
    mask_np, _ = simulate_ddil_channel(B, T, ch_cfg, seed=seed)
    pkt_mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device)

    metrics: Dict[str, float] = {}
    for label, lod_val in (("12B", 0), ("8B", 1), ("5B", 2), ("dyn", -1)):
        if lod_val >= 0:
            sched = torch.full((B, T), lod_val, dtype=torch.long, device=device)
        else:
            sched = torch.as_tensor(make_dynamic_lod_schedule(B, T, mode="step_down_up", seed=seed), dtype=torch.long, device=device)

        out = model.forward_rollout(batch, pkt_mask, lod_schedule=sched)
        ee_err = torch.linalg.norm(out["ee_pos"] - gt_ee, dim=-1) * 100.0  # cm
        link_err = torch.linalg.norm(out["link_pos"] - gt_links, dim=-1) * 100.0  # cm
        q_mae_deg = torch.rad2deg(torch.abs(out["q"] - batch["q"])).mean()

        metrics[f"{label}_ee_cm"] = float(ee_err.mean().item())
        metrics[f"{label}_ee_p95_cm"] = float(torch.quantile(ee_err.reshape(-1), 0.95).item())
        metrics[f"{label}_link_cm"] = float(link_err.mean().item())
        metrics[f"{label}_q_deg"] = float(q_mae_deg.item())

        if label == "12B":
            # Foot contact accuracy & stance foot-skate
            c_pred = (torch.sigmoid(out["contact_logits"]) >= 0.5).float()
            metrics["contact_acc_pct"] = float((c_pred == gt_fc).float().mean().item() * 100.0)
            both = (gt_fc[:, 1:] > 0.5) & (gt_fc[:, :-1] > 0.5)
            if both.any() and out["foot_pos"] is not None:
                fvel = torch.linalg.norm(out["foot_pos"][:, 1:, :, :2] - out["foot_pos"][:, :-1, :, :2], dim=-1) / ROBOT_DT
                metrics["foot_skate_cms"] = float(fvel[both].mean().item() * 100.0)

            # Calibration: fraction of frames where true EE error <= 2 * predicted EE sigma radius
            ee_err_m = ee_err / 100.0
            sig_r = out["ee_sigma_radius"]
            metrics["unc_cov_2sig_pct"] = float((ee_err_m <= 2.0 * sig_r).float().mean().item() * 100.0)
            metrics["unc_mean_sig_cm"] = float(sig_r.mean().item() * 100.0)

    # Verify monotonic uncertainty growth during a 500ms (15-tick) total blackout!
    t_b0 = min(60, T // 3)
    t_b1 = min(t_b0 + 15, T - 5)
    bo_mask = torch.ones((B, T), dtype=torch.bool, device=device)
    bo_mask[:, t_b0:t_b1] = False
    out_bo = model.forward_rollout(batch, bo_mask, lod=0)
    sig_bo = out_bo["ee_sigma_radius"].mean(dim=0)  # (T,)
    bo_diffs = sig_bo[t_b0 + 1 : t_b1] - sig_bo[t_b0 : t_b1 - 1]
    metrics["unc_bo_monotonic_pct"] = float((bo_diffs > 0).float().mean().item() * 100.0)
    metrics["unc_bo_start_cm"] = float(sig_bo[t_b0 - 1].item() * 100.0)
    metrics["unc_bo_peak_cm"] = float(sig_bo[t_b1 - 1].item() * 100.0)
    metrics["unc_bo_snap_cm"] = float(sig_bo[t_b1].item() * 100.0)

    # OOD residual + latent distance check on held-out OOD anomaly episodes
    if ood_dict is not None and len(ood_dict["q"]) > 0:
        ood_b = {
            k: torch.as_tensor(ood_dict[k], dtype=torch.float32, device=device)
            for k in ("base_pos", "base_rpy", "base_lin_vel", "base_ang_vel", "q", "dq", "foot_contacts", "ee_pos")
        }
        gt_ood = torch.as_tensor(ood_dict["is_ood"], dtype=torch.bool, device=device)
        sched_o = torch.zeros(ood_b["q"].shape[:2], dtype=torch.long, device=device)
        flag_o, ee_res_o, lat_d_o = model.encoder_ood_check(ood_b, sched_o)
        if gt_ood.any() and (~gt_ood).any():
            metrics["ood_tpr_pct"] = float(flag_o[gt_ood].float().mean().item() * 100.0)
            metrics["ood_fpr_pct"] = float(flag_o[~gt_ood].float().mean().item() * 100.0)
            metrics["ood_ee_res_cm"] = float(ee_res_o[gt_ood].mean().item() * 100.0)
            metrics["id_ee_res_cm"] = float(ee_res_o[~gt_ood].mean().item() * 100.0)

    model.train()
    return metrics


def parse_lods(lod_args: List[int]) -> List[int]:
    lods = []
    for v in lod_args:
        if v in BYTES_TO_LOD:
            lods.append(BYTES_TO_LOD[v])
        elif v in ROBOTICS_LOD_SPECS:
            lods.append(v)
        else:
            raise ValueError(f"Unsupported LOD spec {v}; use byte sizes (12, 8, 5) or indices (0, 1, 2).")
    return sorted(set(lods))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train LatentSync v5 Robotics Codec (Colab/Drive + Local).")
    ap.add_argument("--config", choices=list(ROBOTICS_MODEL_CONFIGS.keys()), default="compact")
    ap.add_argument("--urdf", default=DEFAULT_EOD_URDF)
    ap.add_argument("--drive-root", default=None, help="Override Drive root (default: /content/drive/MyDrive/latentsync)")
    ap.add_argument("--data", default=None, help="Path to .npz dataset (auto-resolved from Drive/local if omitted)")
    ap.add_argument("--out", default=None, help="Checkpoint output directory (defaults to Drive/local checkpoints/)")
    ap.add_argument("--run-name", default="latentsync_v5_eod19")
    ap.add_argument("--lod", type=int, nargs="+", default=[12, 8, 5], help="Matryoshka byte tiers (e.g. 12 8 5)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--steps-per-epoch", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None, help="Rollout window length in ticks (90 = 3.0s @ 30 Hz)")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--checkpoint-every", type=int, default=None)
    ap.add_argument("--resume", default="auto", help="'auto', 'none', or path to checkpoint .pt")
    ap.add_argument("--export-precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--smoke", action="store_true", help="Quick 2-epoch local sanity run")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke:
        args.epochs = 2 if args.epochs is None else args.epochs
        args.steps_per_epoch = 8 if args.steps_per_epoch is None else args.steps_per_epoch
        args.batch_size = 8 if args.batch_size is None else args.batch_size
        args.seq_len = 60 if args.seq_len is None else args.seq_len
        args.checkpoint_every = 1 if args.checkpoint_every is None else args.checkpoint_every
    else:
        args.epochs = 60 if args.epochs is None else args.epochs
        args.steps_per_epoch = 80 if args.steps_per_epoch is None else args.steps_per_epoch
        args.batch_size = 48 if args.batch_size is None else args.batch_size
        args.seq_len = 90 if args.seq_len is None else args.seq_len
        args.checkpoint_every = 5 if args.checkpoint_every is None else args.checkpoint_every

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = resolve_run_paths(args.drive_root)
    ckpt_dir = args.out if args.out else paths.checkpoints
    os.makedirs(ckpt_dir, exist_ok=True)

    active_lods = parse_lods(args.lod)
    fk = URDFKinematics.from_urdf(args.urdf)

    # Resolve & stage dataset (auto-generate small smoke dataset locally if none exists yet)
    data_path = args.data or os.path.join(paths.datasets, "eod_quadruped_arm_19dof.npz")
    if not os.path.isfile(data_path):
        print(f"[train] Dataset not found at {data_path}; generating {'smoke' if args.smoke else 'standard'} corpus...")
        splits = build_robotics_corpus(
            fk=fk,
            train_episodes_per_regime=3 if args.smoke else 24,
            val_episodes_per_regime=1 if args.smoke else 6,
            ood_episodes=2 if args.smoke else 12,
            episode_len=120 if args.smoke else 360,
            base_seed=2026,
        )
        save_robotics_dataset(splits, data_path)

    staged_data = stage_file_to_local_vm(data_path, paths.local_cache)
    ds = load_robotics_dataset(staged_data)
    corpus = GPURoboticsCorpus(ds["train"], seq_len=args.seq_len, device=device)

    model_cfg = dict(ROBOTICS_MODEL_CONFIGS[args.config])
    model = LatentSyncRoboticsCodec(fk, **model_cfg).to(device)
    pa = parameter_audit_robotics(model)
    link_weights = torch.tensor(fk.build_link_loss_weights(ee_weight=6.0, foot_weight=3.0), device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)

    start_epoch = 1
    best_ee_cm = float("inf")
    resume_path: Optional[str] = None
    if args.resume == "auto":
        resume_path = find_latest_checkpoint(ckpt_dir, args.run_name)
    elif args.resume != "none" and os.path.isfile(args.resume):
        resume_path = args.resume

    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_ee_cm = float(ckpt.get("best_ee_cm", float("inf")))
        print(f"[train] Auto-resumed from {resume_path} (epoch {start_epoch - 1}, best 12B EE={best_ee_cm:.2f} cm)")

    run_logger = JSONLRunLogger(os.path.join(paths.benchmarks, f"{args.run_name}_train.jsonl"))
    csv_path = os.path.join(paths.benchmarks, f"{args.run_name}_summary.csv")
    print(
        f"[train] LatentSync v5 Robotics | device={device} | store={'Drive' if paths.using_drive else 'Local'} | "
        f"config={args.config} ({pa['total']:,} params, fp16={pa['bytes_fp16']/1024:.1f} KB) | "
        f"LODs={[ROBOTICS_LOD_SPECS[l].name for l in active_lods]}"
    )

    t_global = time.time()
    rng = np.random.default_rng(args.seed)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.time()
        acc: Dict[str, float] = {}

        # Curriculum: gently ramp DDIL bursty packet loss from 15% up to 45% + occasional blackouts
        prog = min(1.0, epoch / max(1, int(args.epochs * 0.4)))
        max_loss = 0.20 + 0.30 * prog

        for step in range(args.steps_per_epoch):
            batch = corpus.sample_batch(args.batch_size)
            B, T = args.batch_size, args.seq_len

            # Sample per-batch DDIL bursty loss & occasional 300-600ms hard blackout
            loss_r = float(rng.uniform(0.0, max_loss))
            bo_win = None
            if rng.random() < 0.35:
                bo_len = int(rng.integers(9, min(20, T // 3)))
                bo_s = int(rng.integers(10, T - bo_len - 5))
                bo_win = (bo_s, bo_s + bo_len)
            mask_np, _ = simulate_ddil_channel(
                B, T, DDILChannelConfig(loss_rate=loss_r, mean_burst_len=float(rng.uniform(2.5, 6.5)), blackout_window=bo_win),
                seed=int(rng.integers(0, 10**9)),
            )
            pkt_mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device)

            # Sample Matryoshka LODs: 70% fixed tier from active_lods, 30% dynamic mid-stream switching!
            if len(active_lods) > 1 and rng.random() < 0.30:
                sched_np = make_dynamic_lod_schedule(B, T, mode="random_switches", seed=int(rng.integers(0, 10**9)))
                # Restrict to active_lods
                sched_np = np.vectorize(lambda x: active_lods[x % len(active_lods)])(sched_np)
                lod_sched = torch.as_tensor(sched_np, dtype=torch.long, device=device)
            else:
                pick = rng.choice(active_lods, size=(B, 1))
                lod_sched = torch.as_tensor(np.repeat(pick, T, axis=1), dtype=torch.long, device=device)

            # Occasional OOD fallback packet injection during training so `fb_net` learns crisp handover!
            fb_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
            if rng.random() < 0.25:
                fb_t = int(rng.integers(5, T - 5))
                fb_mask[:, fb_t] = True
                pkt_mask[:, fb_t] = True

            optimizer.zero_grad(set_to_none=True)
            pred = model.forward_rollout(batch, pkt_mask, lod_schedule=lod_sched, fb_mask=fb_mask)
            loss, stats = compute_robotics_loss(model, pred, batch, link_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            for k, v in stats.items():
                acc[k] = acc.get(k, 0.0) + v / args.steps_per_epoch

        scheduler.step()
        val_m = evaluate_robotics_validation(model, ds["val"], ds.get("ood"), device=device)
        elapsed = time.time() - t_ep

        is_best = val_m["12B_ee_cm"] < best_ee_cm
        if is_best:
            best_ee_cm = val_m["12B_ee_cm"]

        rec = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "elapsed_s": round(elapsed, 2),
            "train": {k: round(v, 4) for k, v in acc.items()},
            "val": {k: round(v, 4) for k, v in val_m.items()},
        }
        run_logger.log(rec)

        print(
            f"Ep {epoch:03d}/{args.epochs:03d} ({elapsed:4.1f}s) | "
            f"Tr EE={acc['ee_cm']:5.2f}cm | "
            f"Val@30%loss EE: 12B={val_m['12B_ee_cm']:5.2f}cm 8B={val_m['8B_ee_cm']:5.2f}cm "
            f"5B={val_m['5B_ee_cm']:5.2f}cm Dyn={val_m['dyn_ee_cm']:5.2f}cm | "
            f"Skate={val_m.get('foot_skate_cms', 0.0):4.1f}cm/s | "
            f"Contact={val_m.get('contact_acc_pct', 0.0):4.1f}% | "
            f"Unc2s={val_m.get('unc_cov_2sig_pct', 0.0):4.1f}% "
            f"(BO {val_m['unc_bo_start_cm']:.1f}->{val_m['unc_bo_peak_cm']:.1f}->{val_m['unc_bo_snap_cm']:.1f}cm)"
            + (" *BEST*" if is_best else "")
        )

        ckpt_payload = {
            "epoch": epoch,
            "run_name": args.run_name,
            "config_name": args.config,
            "model_config": model.config_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_ee_cm": best_ee_cm,
            "val_metrics": val_m,
            "urdf_robot_name": fk.robot_name,
        }
        if is_best:
            atomic_torch_save(ckpt_payload, os.path.join(ckpt_dir, f"{args.run_name}_best.pt"))
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            atomic_torch_save(ckpt_payload, os.path.join(ckpt_dir, f"{args.run_name}_latest.pt"))

    # Write final summary CSV row & export ~220 KB packed SLDCW v4 weights from best checkpoint!
    best_pt = os.path.join(ckpt_dir, f"{args.run_name}_best.pt")
    if os.path.isfile(best_pt):
        best_ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
        model.cpu().load_state_dict(best_ckpt["model_state"])
        model.eval()
        export_path = os.path.join(paths.exports, f"{args.run_name}_{args.config}_{args.export_precision}.sldcw")
        nbytes = export_robotics_sldcw(model, export_path, precision=args.export_precision)
        print(f"[train] Exported final packed weights ({nbytes / 1024.0:.1f} KB) -> {export_path}")

        vm = best_ckpt["val_metrics"]
        write_hdr = not os.path.isfile(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            cols = ["run_name", "config", "epochs", "packed_kb", "12B_ee_cm", "8B_ee_cm", "5B_ee_cm", "dyn_ee_cm",
                    "12B_link_cm", "foot_skate_cms", "contact_acc_pct", "unc_cov_2sig_pct", "unc_bo_monotonic_pct", "ood_tpr_pct", "ood_fpr_pct"]
            w = csv.DictWriter(f, fieldnames=cols)
            if write_hdr:
                w.writeheader()
            w.writerow({
                "run_name": args.run_name,
                "config": args.config,
                "epochs": args.epochs,
                "packed_kb": round(nbytes / 1024.0, 1),
                **{k: round(vm.get(k, 0.0), 3) for k in cols[4:]},
            })

    print(f"[train] Done in {time.time() - t_global:.1f}s | Best 12B EE@30%loss = {best_ee_cm:.2f} cm")


if __name__ == "__main__":
    main()
