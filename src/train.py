"""
Fast GPU Channel-Aware Multi-LOD Training Pipeline for SLDC & Stateless FSQ-AE Ablation.

Trains both models on the exact same 3D articulated dataset (RTX 4090 CUDA):
  - SLDC (Semantic Latent Dynamics Codec):
      * Single-pass batched Matryoshka Multi-LOD training (50% LOD0-12B, 25% LOD1-8B, 25% LOD2-5B)
      * Vectorized channel-aware dropout: clean links, 20-50% Gilbert-Elliott bursty loss,
        low tick rates (15/10/7.5/6 Hz), and 330-800ms hard blackouts.
      * End-to-end differentiable training through FSQ STE, exact anchor quantization,
        client Neural Kalman Dynamics rollout, and 17-joint 3D Forward Kinematics.
  - StatelessFSQCodec (Fair same-bitrate 12B ablation without dynamics core).
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from baselines import compute_metrics
from channel import generate_packet_mask
from model import SemanticLatentDynamicsCodec, StatelessFSQCodec
from sim_world import (
    ANGLE_SCALE,
    DT,
    forward_kinematics_torch,
    generate_dataset,
)

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")


def sample_training_masks_fast(B: int, T: int, rng: np.random.Generator) -> np.ndarray:
    """
    Fast vectorized diverse channel mask generator (B, T) covering:
      - Clean & light IID (30Hz)
      - 20-50% Gilbert-Elliott bursty loss (30Hz)
      - Low keyframe rate (15/10/7.5/6 Hz) + 0-35% bursty loss
      - Explicit 10-24 tick (333-800ms) hard blackout windows
    """
    masks = np.ones((B, T), dtype=bool)
    regimes = rng.random(B)

    # Assign strides per episode
    strides = np.ones(B, dtype=np.int32)
    low_rate = (regimes >= 0.52) & (regimes < 0.80)
    strides[low_rate] = rng.choice([2, 3, 4, 5], size=int(low_rate.sum()))
    blackout_ep = regimes >= 0.80
    strides[blackout_ep] = rng.choice([1, 2, 3], size=int(blackout_ep.sum()))

    # Apply tick-rate stride mask
    t_idx = np.arange(T)[None, :]
    masks &= (t_idx % strides[:, None] == 0)

    # Vectorized Gilbert-Elliott Markov chain across all B episodes simultaneously!
    loss_rates = np.zeros(B, dtype=np.float32)
    light = regimes < 0.18
    loss_rates[light] = np.where(rng.random(int(light.sum())) < 0.5, 0.0, rng.uniform(0.05, 0.15, int(light.sum())))
    bursty = (regimes >= 0.18) & (regimes < 0.52)
    loss_rates[bursty] = rng.uniform(0.20, 0.50, int(bursty.sum()))
    loss_rates[low_rate] = rng.uniform(0.0, 0.35, int(low_rate.sum()))
    loss_rates[blackout_ep] = 0.15

    mean_bursts = rng.uniform(3.0, 9.5, B).astype(np.float32)
    mean_bursts[light] = 1.2
    eff_burst = np.maximum(1.2, mean_bursts / strides)
    p_b2g = np.minimum(1.0, 1.0 / eff_burst)
    p_g2b = np.where(loss_rates > 1e-4, np.minimum(0.95, p_b2g * loss_rates / np.maximum(0.05, 1.0 - loss_rates)), 0.0)

    u_rand = rng.random((B, T))
    in_bad = np.zeros(B, dtype=bool)
    for t in range(1, T):
        is_send = masks[:, t]
        to_good = in_bad & (u_rand[:, t] < p_b2g)
        to_bad = (~in_bad) & (u_rand[:, t] < p_g2b)
        next_bad = np.where(in_bad, ~to_good, to_bad)
        in_bad = np.where(is_send, next_bad, in_bad)
        masks[:, t] = is_send & (~in_bad)

    # Inject explicit long blackouts on 20% of episodes
    bo_indices = np.where(blackout_ep)[0]
    for i in bo_indices:
        blen = int(rng.integers(10, min(25, T // 2)))
        t0 = int(rng.integers(8, T - blen - 5))
        masks[i, t0:t0 + blen] = False

    masks[:, 0] = True
    return masks


def compute_sldc_loss(
    pred: Dict[str, torch.Tensor],
    gt_batch: Dict[str, torch.Tensor],
    gt_joints: torch.Tensor,
    ang_scale: torch.Tensor,
    sample_weights: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    pj = pred["joints"]  # (B, T, 17, 3)
    sw = sample_weights  # (B,)

    # 1. World 3D Joint Euclidean Error
    world_diff = pj - gt_joints
    world_dist = torch.sqrt((world_diff * world_diff).sum(dim=-1) + 1e-6).mean(dim=(1, 2))  # (B,)
    loss_world = (world_dist * sw).mean()

    # 2. Root-XZ-aligned Local Articulated Pose Error
    pj_loc = pj.clone()
    gj_loc = gt_joints.clone()
    pj_loc[..., 0] = pj_loc[..., 0] - pred["root_x"].unsqueeze(-1)
    pj_loc[..., 2] = pj_loc[..., 2] - pred["root_z"].unsqueeze(-1)
    gj_loc[..., 0] = gj_loc[..., 0] - gt_batch["root_x"].unsqueeze(-1)
    gj_loc[..., 2] = gj_loc[..., 2] - gt_batch["root_z"].unsqueeze(-1)
    pose_dist = torch.sqrt(((pj_loc - gj_loc) ** 2).sum(dim=-1) + 1e-6).mean(dim=(1, 2))
    loss_pose = (pose_dist * sw).mean()

    # 3. Direct Joint Angle supervision
    ang_err = F.smooth_l1_loss(pred["angles"] / ang_scale, gt_batch["angles"] / ang_scale, reduction="none").mean(dim=(1, 2))
    loss_ang = (ang_err * sw).mean()

    # 4. Prior Local Velocity Head supervision
    vel_err = (
        F.smooth_l1_loss(pred["v_fwd"], gt_batch["v_fwd"], reduction="none").mean(dim=1)
        + F.smooth_l1_loss(pred["v_lat"], gt_batch["v_lat"], reduction="none").mean(dim=1)
        + 1.5 * F.smooth_l1_loss(pred["v_yaw"], gt_batch["v_yaw"], reduction="none").mean(dim=1)
    )
    loss_vel_head = (vel_err * sw).mean()

    # 5. 3D Joint Velocity Consistency
    pv = (pj[:, 1:] - pj[:, :-1]) / DT
    gv = (gt_joints[:, 1:] - gt_joints[:, :-1]) / DT
    jvel_err = torch.sqrt(((pv - gv) ** 2).sum(dim=-1) + 1e-6).mean(dim=(1, 2))
    loss_jvel = (jvel_err * sw).mean()

    # 6. 3D Joint Acceleration Smoothness
    pa = (pv[:, 1:] - pv[:, :-1]) / DT
    ga = (gv[:, 1:] - gv[:, :-1]) / DT
    jacc_err = F.smooth_l1_loss(pa, ga, beta=2.0, reduction="none").mean(dim=(1, 2, 3))
    loss_jacc = (jacc_err * sw).mean()

    total = (
        2.6 * loss_world
        + 3.6 * loss_pose
        + 0.6 * loss_ang
        + 0.9 * loss_vel_head
        + 0.45 * loss_jvel
        + 0.04 * loss_jacc
    )
    stats = {
        "world_cm": float(world_dist.mean().item() * 100.0),
        "pose_cm": float(pose_dist.mean().item() * 100.0),
    }
    return total, stats


def _to_gpu_dict(ds: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    keys = ["root_x", "root_z", "root_y", "root_yaw", "angles", "v_fwd", "v_lat", "v_yaw"]
    return {k: torch.as_tensor(ds[k], dtype=torch.float32, device=device) for k in keys}


def train_stateless_ablation(
    train_gpu: Dict[str, torch.Tensor],
    val_ds: Dict[str, np.ndarray],
    device: torch.device,
    steps: int = 1200,
    batch_size: int = 128,
) -> StatelessFSQCodec:
    print("\n=== Training Fair Ablation: Stateless FSQ-AE (12 B/pkt, no dynamics) ===")
    model = StatelessFSQCodec().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    ang_scale = torch.tensor(ANGLE_SCALE, device=device, dtype=torch.float32)

    N, T_full = train_gpu["root_x"].shape
    rng = np.random.default_rng(101)
    t0 = time.time()

    for step in range(1, steps + 1):
        idx = torch.as_tensor(rng.integers(0, N, size=batch_size), device=device)
        t_start = int(rng.integers(0, T_full - 32))
        batch = {k: v[idx, t_start:t_start + 32] for k, v in train_gpu.items()}
        with torch.no_grad():
            gt_j = forward_kinematics_torch(
                batch["root_x"], batch["root_z"], batch["root_y"], batch["root_yaw"], batch["angles"]
            )

        out = model.forward_single_frame_train(batch)
        loss_j = torch.sqrt(((out["joints"] - gt_j) ** 2).sum(dim=-1) + 1e-6).mean()
        loss_a = F.smooth_l1_loss(out["angles"] / ang_scale, batch["angles"] / ang_scale)
        loss_v = (
            F.smooth_l1_loss(out["v_fwd"], batch["v_fwd"])
            + F.smooth_l1_loss(out["v_lat"], batch["v_lat"])
            + 1.5 * F.smooth_l1_loss(out["v_yaw"], batch["v_yaw"])
        )
        loss = 4.0 * loss_j + 0.8 * loss_a + 1.0 * loss_v

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 400 == 0 or step == steps:
            print(f"  [Stateless-FSQ step {step:4d}/{steps}] joint_err={loss_j.item()*100:.2f}cm "
                  f"vel_loss={loss_v.item():.4f} ({time.time()-t0:.1f}s)")

    model.eval()
    val_gpu = _to_gpu_dict(val_ds, device)
    val_mask = torch.as_tensor(
        generate_packet_mask(val_ds["root_x"].shape[0], val_ds["root_x"].shape[1],
                             loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, seed=42),
        device=device,
    )
    res_np = {k: v.cpu().numpy() for k, v in model.evaluate_rollout(val_gpu, val_mask, lod=0).items()}
    m = compute_metrics(val_ds, res_np)
    print(f"  -> Val 30% GE Bursty Loss: MPJPE={m['mpjpe_cm']:.2f}cm | Pose={m['pose_err_cm']:.2f}cm | JerkRatio={m['jerk_ratio']:.2f}x")
    return model


def train_sldc(
    train_gpu: Dict[str, torch.Tensor],
    val_ds: Dict[str, np.ndarray],
    device: torch.device,
    steps: int = 1800,
    batch_size: int = 192,
    seq_len: int = 56,
) -> Tuple[SemanticLatentDynamicsCodec, list]:
    print(f"\n=== Training SLDC (Single-Pass Multi-LOD Channel-Aware, B={batch_size}, T={seq_len}, steps={steps}) ===")
    model = SemanticLatentDynamicsCodec(hidden_dim=96).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    ang_scale = torch.tensor(ANGLE_SCALE, device=device, dtype=torch.float32)

    N, T_full = train_gpu["root_x"].shape
    rng = np.random.default_rng(2026)

    # Fixed balanced Matryoshka LOD assignments & sample weights across batch
    b0 = batch_size // 2
    b1 = batch_size // 4
    b2 = batch_size - b0 - b1
    lod_ids = torch.cat([
        torch.zeros(b0, dtype=torch.long),
        torch.ones(b1, dtype=torch.long),
        torch.full((b2,), 2, dtype=torch.long),
    ]).to(device)
    sample_weights = torch.cat([
        torch.full((b0,), 1.15),
        torch.full((b1,), 0.90),
        torch.full((b2,), 0.80),
    ]).to(device)

    val_gpu = _to_gpu_dict(val_ds, device)
    val_mask_clean = torch.ones(val_ds["root_x"].shape, dtype=torch.bool, device=device)
    val_mask_ge30 = torch.as_tensor(
        generate_packet_mask(val_ds["root_x"].shape[0], val_ds["root_x"].shape[1],
                             loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, seed=42),
        device=device,
    )
    val_mask_10hz_ge30 = torch.as_tensor(
        generate_packet_mask(val_ds["root_x"].shape[0], val_ds["root_x"].shape[1],
                             loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, send_stride=3, seed=43),
        device=device,
    )

    history = []
    best_val = 1e9
    best_state = None
    t0 = time.time()

    for step in range(1, steps + 1):
        model.train()
        idx = torch.as_tensor(rng.integers(0, N, size=batch_size), device=device)
        t_start = int(rng.integers(0, T_full - seq_len))
        batch = {k: v[idx, t_start:t_start + seq_len] for k, v in train_gpu.items()}

        with torch.no_grad():
            gt_joints = forward_kinematics_torch(
                batch["root_x"], batch["root_z"], batch["root_y"], batch["root_yaw"], batch["angles"]
            )

        masks_t = torch.as_tensor(sample_training_masks_fast(batch_size, seq_len, rng), device=device, dtype=torch.bool)
        pred = model.forward_mixed_lods(batch, masks_t, lod_ids=lod_ids, smooth_blend=True)
        loss, stats = compute_sldc_loss(pred, batch, gt_joints, ang_scale, sample_weights)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                r_clean = {k: v.cpu().numpy() for k, v in model(val_gpu, val_mask_clean, lod=0).items() if k != "z_seq"}
                r_ge30 = {k: v.cpu().numpy() for k, v in model(val_gpu, val_mask_ge30, lod=0).items() if k != "z_seq"}
                r_10hz = {k: v.cpu().numpy() for k, v in model(val_gpu, val_mask_10hz_ge30, lod=0).items() if k != "z_seq"}
                r_lod1 = {k: v.cpu().numpy() for k, v in model(val_gpu, val_mask_10hz_ge30, lod=1).items() if k != "z_seq"}
                r_lod2 = {k: v.cpu().numpy() for k, v in model(val_gpu, val_mask_10hz_ge30, lod=2).items() if k != "z_seq"}

            m_clean = compute_metrics(val_ds, r_clean)
            m_ge30 = compute_metrics(val_ds, r_ge30)
            m_10hz = compute_metrics(val_ds, r_10hz)
            m_lod1 = compute_metrics(val_ds, r_lod1)
            m_lod2 = compute_metrics(val_ds, r_lod2)

            score = m_ge30["mpjpe_cm"] + 0.5 * m_10hz["mpjpe_cm"] + 0.25 * m_lod2["mpjpe_cm"]
            if score < best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            elapsed = time.time() - t0
            print(
                f"  [Step {step:4d}/{steps} | {elapsed:5.1f}s] "
                f"Clean={m_clean['mpjpe_cm']:4.2f}cm | "
                f"30Hz+30%GE={m_ge30['mpjpe_cm']:4.2f}cm (Pose={m_ge30['pose_err_cm']:4.2f}, Jerk={m_ge30['jerk_ratio']:.2f}x) | "
                f"10Hz+30%GE: LOD0={m_10hz['mpjpe_cm']:4.2f}cm LOD1={m_lod1['mpjpe_cm']:4.2f}cm LOD2={m_lod2['mpjpe_cm']:4.2f}cm"
            )
            history.append({
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "train_world_cm": round(stats["world_cm"], 2),
                "val_clean_cm": round(m_clean["mpjpe_cm"], 2),
                "val_ge30_cm": round(m_ge30["mpjpe_cm"], 2),
                "val_ge30_pose_cm": round(m_ge30["pose_err_cm"], 2),
                "val_ge30_jerk_ratio": round(m_ge30["jerk_ratio"], 3),
                "val_10hz_lod0_cm": round(m_10hz["mpjpe_cm"], 2),
                "val_10hz_lod1_cm": round(m_lod1["mpjpe_cm"], 2),
                "val_10hz_lod2_cm": round(m_lod2["mpjpe_cm"], 2),
            })

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    t_gen = time.time()
    print("Generating 3D articulated training (2,400 eps x 150 ticks = 360k frames) & validation (128 eps x 180 ticks) sets...")
    train_ds = generate_dataset(num_episodes=2400, episode_len=150, base_seed=10000, compute_joints=False)
    val_ds = generate_dataset(num_episodes=128, episode_len=180, base_seed=50000, compute_joints=True)
    print(f"Dataset generated in {time.time() - t_gen:.1f}s")

    train_gpu = _to_gpu_dict(train_ds, device)

    stateless_path = os.path.join(ARTIFACTS_DIR, "stateless_fsq.pt")
    if os.path.exists(stateless_path):
        print(f"Found existing {stateless_path}, skipping Stateless-FSQ re-training.")
    else:
        stateless_model = train_stateless_ablation(train_gpu, val_ds, device, steps=1200, batch_size=128)
        torch.save(stateless_model.state_dict(), stateless_path)

    sldc_model, history = train_sldc(train_gpu, val_ds, device, steps=1800, batch_size=192, seq_len=56)
    torch.save(sldc_model.state_dict(), os.path.join(ARTIFACTS_DIR, "sldc_model.pt"))

    with open(os.path.join(ARTIFACTS_DIR, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved checkpoints & training history to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
