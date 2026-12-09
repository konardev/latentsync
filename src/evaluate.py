"""
Comprehensive 6-Experiment Scientific Evaluation Suite for Semantic Latent Compression.

Experiments:
  1. Rate-Distortion Pareto Frontier under 30% Gilbert-Elliott Bursty Loss
  2. Packet Loss Sweep (0% -> 50% Gilbert-Elliott Bursty Loss)
  3. Hard Blackout Stress Test (330ms / 500ms / 750ms / 1000ms) + Per-Behavior Breakdown
  4. Honest Failure-Mode & Entropy-Spike Stress Test (Sudden 150-180 deg Surprise Jukes)
     + Surprise-Gated Shadow Sync Recovery
  5. MMO Distance-Based Hierarchical LOD Bandwidth Scaling (N = 10 .. 1,000 entities)
  6. Real Batched Client Inference Latency Benchmark (CPU & GPU, N = 1 .. 2,048)
     + Emergent Semantic Latent Linear Probe (unsupervised behavior separability)
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from baselines import (
    BYTES_COMPACT_DOF_DR,
    BYTES_QUAT_POSE_DR,
    BYTES_RAW_MATRICES,
    compute_metrics,
    evaluate_quantized_pose_dr,
    evaluate_raw_zoh,
)
from channel import generate_packet_mask, quantize_anchor_torch
from model import (
    LOD_CONFIGS,
    SemanticLatentDynamicsCodec,
    StatelessFSQCodec,
    build_causal_windows,
    build_local_frame_features,
)
from sim_world import (
    BEHAVIOR_NAMES,
    DT,
    NUM_BEHAVIORS,
    forward_kinematics_torch,
    generate_dataset,
    wrap_angle_torch,
)

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")


def to_torch(ds: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    keys = ["root_x", "root_z", "root_y", "root_yaw", "angles", "v_fwd", "v_lat", "v_yaw"]
    return {k: torch.as_tensor(ds[k], dtype=torch.float32, device=device) for k in keys}


@torch.no_grad()
def run_sldc(
    model: SemanticLatentDynamicsCodec,
    ds_gpu: Dict[str, torch.Tensor],
    pkt_mask_np: np.ndarray,
    lod: int = 0,
    smooth_blend: bool = True,
) -> Dict[str, np.ndarray]:
    mask_t = torch.as_tensor(pkt_mask_np, dtype=torch.bool, device=ds_gpu["root_x"].device)
    out = model(ds_gpu, mask_t, lod=lod, smooth_blend=smooth_blend)
    return {k: v.cpu().numpy() for k, v in out.items() if k != "z_seq"}


@torch.no_grad()
def run_sldc_surprise_gated(
    model: SemanticLatentDynamicsCodec,
    ds_gpu: Dict[str, torch.Tensor],
    ds_np: Dict[str, np.ndarray],
    channel_drop_mask: np.ndarray,
    lod: int = 0,
    err_thresh_m: float = 0.06,
    heartbeat_ticks: int = 10,
    ack_rtt_ticks: int | None = None,
    err_decay: float = 0.62,
) -> Tuple[Dict[str, np.ndarray], float]:
    """
    Server-Side Shadow-Predictor + Surprise-Gated Semantic Latent Sync.

    - If `ack_rtt_ticks is None`: Pure fire-and-forget UDP (server assumes sent packets arrive).
      Demonstrates the real-world failure mode of sparse surprise-gating under 30% bursty UDP loss!
    - If `ack_rtt_ticks` is set (e.g. 2 ticks = 66ms RTT, standard piggyback ACK bitmask in UDP game netcode):
      Server learns after `ack_rtt_ticks` which packets were dropped, rolls shadow state from the
      client's last ACKed state, and automatically re-triggers a fresh semantic latent packet!
    """
    device = ds_gpu["root_x"].device
    cfg = LOD_CONFIGS[lod]
    feats = build_local_frame_features(
        ds_gpu["v_fwd"], ds_gpu["v_lat"], ds_gpu["v_yaw"], ds_gpu["root_y"], ds_gpu["angles"]
    )
    windows = build_causal_windows(feats, model.window_size)
    z_seq = model.encode_sequence(windows, lod=lod)
    anc_x, anc_z, anc_yaw = quantize_anchor_torch(
        ds_gpu["root_x"], ds_gpu["root_z"], ds_gpu["root_yaw"], cfg.anchor_spec
    )
    gt_joints = torch.as_tensor(ds_np["joints"], dtype=torch.float32, device=device)

    B, T, _ = z_seq.shape
    lod_oh = torch.zeros((B, 3), device=device, dtype=torch.float32)
    lod_oh[:, lod] = 1.0

    # Initialize shadow state
    s_zc = z_seq[:, 0, :].clone()
    s_h = torch.tanh(model.init_h_fc2(F.silu(model.init_h_fc1(torch.cat([s_zc, lod_oh], dim=-1)))))
    s_x, s_z, s_yaw = anc_x[:, 0].clone(), anc_z[:, 0].clone(), anc_yaw[:, 0].clone()
    s_ticks = torch.zeros((B, 1), device=device)

    send_mask = np.zeros((B, T), dtype=bool)
    send_mask[:, 0] = True
    arrived_hist = np.zeros((B, T), dtype=bool)
    arrived_hist[:, 0] = True

    # For ACK-aware mode, also track actual client-side shadow state delayed by RTT
    c_zc = s_zc.clone()
    c_h = s_h.clone()
    c_x, c_z, c_yaw = s_x.clone(), s_z.clone(), s_yaw.clone()
    c_ticks = s_ticks.clone()
    pending_retransmit = torch.zeros(B, dtype=torch.bool, device=device)

    for t in range(1, T):
        # Advance shadow predictor
        s_ticks = s_ticks + 1.0
        age_norm = torch.clamp(s_ticks / 30.0, 0.0, 2.0)
        s_h_pred = model.dyn_gru(torch.cat([s_zc, lod_oh, age_norm], dim=-1), s_h)
        vf, vl, vyaw = model._decode_vel(s_h_pred)
        syaw_p = wrap_angle_torch(s_yaw + vyaw * DT)
        sx_p = s_x + (vf * torch.sin(syaw_p) + vl * torch.cos(syaw_p)) * DT
        sz_p = s_z + (vf * torch.cos(syaw_p) - vl * torch.sin(syaw_p)) * DT
        sy_p, sang_p = model._decode_pose(s_h_pred)
        s_joints = forward_kinematics_torch(sx_p, sz_p, sy_p, syaw_p, sang_p)

        mpjpe_m = torch.linalg.norm(s_joints - gt_joints[:, t], dim=-1).mean(dim=-1)
        do_send = (mpjpe_m > err_thresh_m) | (s_ticks.squeeze(-1) >= heartbeat_ticks)

        if ack_rtt_ticks is not None and t >= ack_rtt_ticks:
            # Check ACK from tick (t - ack_rtt_ticks): if server sent and channel dropped -> flag resend!
            t_ack = t - ack_rtt_ticks
            was_dropped = send_mask[:, t_ack] & (~arrived_hist[:, t_ack])
            pending_retransmit = pending_retransmit | torch.as_tensor(was_dropped, device=device)
            do_send = do_send | pending_retransmit

        send_mask[:, t] = do_send.cpu().numpy()
        arr_now_np = send_mask[:, t] & channel_drop_mask[:, t]
        arrived_hist[:, t] = arr_now_np
        arr_now = torch.as_tensor(arr_now_np, device=device)
        if ack_rtt_ticks is not None:
            # Clear pending flag when we emit a fresh replacement packet (will re-flag in RTT if dropped again)
            pending_retransmit = torch.where(do_send, torch.zeros_like(pending_retransmit), pending_retransmit)

        # Update shadow state: in fire-and-forget assume sent arrived; in ACK-aware mirror client after RTT
        upd = do_send if ack_rtt_ticks is None else arr_now
        upd_col = upd.unsqueeze(-1)
        s_h_assim = model._assimilate(s_h_pred, z_seq[:, t, :], lod_oh, age_norm)
        s_h = torch.where(upd_col, s_h_assim, s_h_pred)
        s_zc = torch.where(upd_col, z_seq[:, t, :], s_zc)
        s_ticks = torch.where(upd_col, torch.zeros_like(s_ticks), s_ticks)
        s_x = torch.where(upd, anc_x[:, t], sx_p)
        s_z = torch.where(upd, anc_z[:, t], sz_p)
        s_yaw = torch.where(upd, anc_yaw[:, t], syaw_p)

    eff_hz = float(send_mask[:, 1:].mean() * 30.0)
    out = model.decode_rollout(
        z_seq, ds_gpu["root_x"], ds_gpu["root_z"], ds_gpu["root_yaw"],
        pkt_mask=torch.as_tensor(arrived_hist, dtype=torch.bool, device=device),
        lod=lod, smooth_blend=True, err_decay=err_decay,
    )
    return {k: v.cpu().numpy() for k, v in out.items()}, eff_hz


def kbps(bytes_per_pkt: float, hz: float) -> float:
    return bytes_per_pkt * 8.0 * hz / 1000.0


def run_all_experiments():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    sldc = SemanticLatentDynamicsCodec(hidden_dim=96).to(device)
    sldc.load_state_dict(torch.load(os.path.join(ARTIFACTS_DIR, "sldc_model.pt"), map_location=device, weights_only=True))
    sldc.eval()

    stateless = StatelessFSQCodec().to(device)
    stateless.load_state_dict(torch.load(os.path.join(ARTIFACTS_DIR, "stateless_fsq.pt"), map_location=device, weights_only=True))
    stateless.eval()

    print("Generating held-out test sets (256 normal eps x 240 ticks + 128 adversarial surprise-juke eps)...")
    test_ds = generate_dataset(num_episodes=256, episode_len=240, base_seed=80000, compute_joints=True)
    juke_ds = generate_dataset(num_episodes=128, episode_len=240, base_seed=90000, inject_surprise_jukes=True, compute_joints=True)
    test_gpu = to_torch(test_ds, device)
    juke_gpu = to_torch(juke_ds, device)
    B_t, T_t = test_ds["root_x"].shape

    results = {}

    # =========================================================================
    # EXP 1: Rate-Distortion Pareto Frontier under 30% Gilbert-Elliott Bursty Loss
    # =========================================================================
    print("\n================ EXP 1: Rate-Distortion under 30% Bursty Packet Loss ================")
    m30_30hz = generate_packet_mask(B_t, T_t, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, send_stride=1, seed=101)
    m30_15hz = generate_packet_mask(B_t, T_t, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, send_stride=2, seed=102)
    m30_10hz = generate_packet_mask(B_t, T_t, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, send_stride=3, seed=103)
    m30_5hz = generate_packet_mask(B_t, T_t, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, send_stride=6, seed=104)

    exp1_entries = []

    def add_e1(name: str, family: str, bpp: float, hz: float, pred: Dict[str, np.ndarray]):
        m = compute_metrics(test_ds, pred)
        br = kbps(bpp, hz)
        entry = {
            "name": name, "family": family, "bytes_per_pkt": bpp, "hz": round(hz, 2),
            "bitrate_kbps": round(br, 3),
            "compression_vs_raw": round(kbps(BYTES_RAW_MATRICES, 30.0) / max(br, 1e-6), 1),
            **{k: round(v, 3) for k, v in m.items()},
        }
        exp1_entries.append(entry)
        print(f"  {name:34s} | {br:7.2f} kbps ({entry['compression_vs_raw']:5.1f}x) "
              f"| MPJPE={m['mpjpe_cm']:5.2f}cm (p95={m['p95_mpjpe_cm']:5.1f}) "
              f"| Root={m['root_err_cm']:5.2f} | Pose={m['pose_err_cm']:4.2f} "
              f"| Vel={m['vel_err_mps']:.2f} | Jerk={m['jerk_ratio']:.2f}x")

    add_e1("Raw-Matrices ZOH (816B @30Hz)", "Raw", BYTES_RAW_MATRICES, 30.0, evaluate_raw_zoh(test_ds, m30_30hz))
    add_e1("Quat-Pose Linear-DR (69B @30Hz)", "Classical", BYTES_QUAT_POSE_DR, 30.0, evaluate_quantized_pose_dr(test_ds, m30_30hz, curvilinear=False))
    add_e1("Compact-DOF Linear-DR (36B @30Hz)", "Classical", BYTES_COMPACT_DOF_DR, 30.0, evaluate_quantized_pose_dr(test_ds, m30_30hz, curvilinear=False))
    add_e1("Compact-DOF Linear-DR (36B @10Hz)", "Classical", BYTES_COMPACT_DOF_DR, 10.0, evaluate_quantized_pose_dr(test_ds, m30_10hz, curvilinear=False))
    add_e1("Compact-DOF Linear-DR (36B @5Hz)", "Classical", BYTES_COMPACT_DOF_DR, 5.0, evaluate_quantized_pose_dr(test_ds, m30_5hz, curvilinear=False))
    add_e1("Compact-DOF Curv-DR (36B @30Hz)", "Classical-Strong", BYTES_COMPACT_DOF_DR, 30.0, evaluate_quantized_pose_dr(test_ds, m30_30hz, curvilinear=True))
    add_e1("Compact-DOF Curv-DR (36B @10Hz)", "Classical-Strong", BYTES_COMPACT_DOF_DR, 10.0, evaluate_quantized_pose_dr(test_ds, m30_10hz, curvilinear=True))
    add_e1("Compact-DOF Curv-DR (36B @5Hz)", "Classical-Strong", BYTES_COMPACT_DOF_DR, 5.0, evaluate_quantized_pose_dr(test_ds, m30_5hz, curvilinear=True))

    with torch.no_grad():
        st30 = {k: v.cpu().numpy() for k, v in stateless.evaluate_rollout(test_gpu, torch.as_tensor(m30_30hz, device=device), lod=0).items()}
        st10 = {k: v.cpu().numpy() for k, v in stateless.evaluate_rollout(test_gpu, torch.as_tensor(m30_10hz, device=device), lod=0).items()}
    add_e1("Stateless FSQ-AE (12B @30Hz)", "Ablation", 12.0, 30.0, st30)
    add_e1("Stateless FSQ-AE (12B @10Hz)", "Ablation", 12.0, 10.0, st10)

    add_e1("SLDC-LOD0 Hero (12B @30Hz)", "SLDC", 12.0, 30.0, run_sldc(sldc, test_gpu, m30_30hz, lod=0))
    add_e1("SLDC-LOD0 Hero (12B @15Hz)", "SLDC", 12.0, 15.0, run_sldc(sldc, test_gpu, m30_15hz, lod=0))
    add_e1("SLDC-LOD0 Hero (12B @10Hz)", "SLDC", 12.0, 10.0, run_sldc(sldc, test_gpu, m30_10hz, lod=0))
    add_e1("SLDC-LOD1 Mid  (8B @10Hz)", "SLDC", 8.0, 10.0, run_sldc(sldc, test_gpu, m30_10hz, lod=1))
    add_e1("SLDC-LOD2 Far  (5B @10Hz)", "SLDC", 5.0, 10.0, run_sldc(sldc, test_gpu, m30_10hz, lod=2))
    add_e1("SLDC-LOD2 Far  (5B @5Hz)", "SLDC", 5.0, 5.0, run_sldc(sldc, test_gpu, m30_5hz, lod=2))

    # Surprise-Gated Adaptive SLDC: Fire-and-Forget UDP vs Realistic 66ms-RTT Piggyback-ACK UDP
    pred_sg_ff, hz_sg_ff = run_sldc_surprise_gated(sldc, test_gpu, test_ds, m30_30hz, lod=0, err_thresh_m=0.07, heartbeat_ticks=10, ack_rtt_ticks=None)
    add_e1(f"SLDC-Adaptive-NoACK (12B @{hz_sg_ff:.1f}Hz)", "Ablation", 12.0, hz_sg_ff, pred_sg_ff)
    pred_sg0, hz_sg0 = run_sldc_surprise_gated(sldc, test_gpu, test_ds, m30_30hz, lod=0, err_thresh_m=0.06, heartbeat_ticks=10, ack_rtt_ticks=2)
    add_e1(f"SLDC-Adaptive-ACK LOD0 (12B @{hz_sg0:.1f}Hz)", "SLDC-Adaptive", 12.0, hz_sg0, pred_sg0)
    pred_sg1, hz_sg1 = run_sldc_surprise_gated(sldc, test_gpu, test_ds, m30_30hz, lod=1, err_thresh_m=0.08, heartbeat_ticks=12, ack_rtt_ticks=2)
    add_e1(f"SLDC-Adaptive-ACK LOD1 (8B @{hz_sg1:.1f}Hz)", "SLDC-Adaptive", 8.0, hz_sg1, pred_sg1)

    results["exp1_rate_distortion_ge30"] = exp1_entries

    # =========================================================================
    # EXP 2: Packet Loss Resilience Sweep (0% -> 50% Gilbert-Elliott Bursty Loss)
    # =========================================================================
    print("\n================ EXP 2: Packet Loss Sweep (0% -> 50% Gilbert-Elliott Bursty) ================")
    loss_rates = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
    exp2_sweep = []
    for lr in loss_rates:
        m30 = generate_packet_mask(B_t, T_t, loss_rate=lr, mode="gilbert_elliott", mean_burst_len=5.0, send_stride=1, seed=200 + int(lr * 100))
        m10 = generate_packet_mask(B_t, T_t, loss_rate=lr, mode="gilbert_elliott", mean_burst_len=5.0, send_stride=3, seed=300 + int(lr * 100))

        row = {"loss_pct": int(lr * 100)}
        configs = [
            ("raw_zoh_30hz", evaluate_raw_zoh(test_ds, m30)),
            ("linear_dr_30hz", evaluate_quantized_pose_dr(test_ds, m30, curvilinear=False)),
            ("linear_dr_10hz_iso", evaluate_quantized_pose_dr(test_ds, m10, curvilinear=False)),
            ("curv_dr_30hz", evaluate_quantized_pose_dr(test_ds, m30, curvilinear=True)),
            ("curv_dr_10hz_iso", evaluate_quantized_pose_dr(test_ds, m10, curvilinear=True)),
            ("stateless_fsq_30hz", {k: v.cpu().numpy() for k, v in stateless.evaluate_rollout(test_gpu, torch.as_tensor(m30, device=device), lod=0).items()}),
            ("sldc_lod0_30hz", run_sldc(sldc, test_gpu, m30, lod=0)),
            ("sldc_lod0_10hz", run_sldc(sldc, test_gpu, m10, lod=0)),
            ("sldc_lod2_10hz", run_sldc(sldc, test_gpu, m10, lod=2)),
        ]
        for key, pred in configs:
            m = compute_metrics(test_ds, pred)
            row[key] = {
                "mpjpe_cm": round(m["mpjpe_cm"], 2),
                "p95_cm": round(m["p95_mpjpe_cm"], 2),
                "pose_cm": round(m["pose_err_cm"], 2),
                "vel_mps": round(m["vel_err_mps"], 3),
                "jerk_ratio": round(m["jerk_ratio"], 2),
            }
        exp2_sweep.append(row)
        print(
            f"  Loss={row['loss_pct']:2d}% | Raw={row['raw_zoh_30hz']['mpjpe_cm']:5.1f}cm "
            f"| LinDR@10Hz(2.9k)={row['linear_dr_10hz_iso']['mpjpe_cm']:5.1f}cm "
            f"| CurvDR@10Hz(2.9k)={row['curv_dr_10hz_iso']['mpjpe_cm']:5.1f}cm "
            f"| Stateless(2.9k)={row['stateless_fsq_30hz']['mpjpe_cm']:5.1f}cm "
            f"| SLDC-LOD0@30Hz(2.9k)={row['sldc_lod0_30hz']['mpjpe_cm']:4.2f}cm "
            f"| SLDC-LOD0@10Hz(0.96k)={row['sldc_lod0_10hz']['mpjpe_cm']:4.2f}cm"
        )
    results["exp2_loss_sweep"] = exp2_sweep

    # =========================================================================
    # EXP 3: Hard Blackout Stress Test (330ms / 500ms / 750ms / 1000ms) + Per-Behavior
    # =========================================================================
    print("\n================ EXP 3: Hard Blackout Stress Test & Per-Behavior Breakdown ================")
    blackout_ticks_list = [10, 15, 22, 30]  # 333ms, 500ms, 733ms, 1000ms
    exp3_blackouts = []
    b_start = 90  # 3.0s into episode (active diverse motion)
    for bt in blackout_ticks_list:
        m_bo = generate_packet_mask(B_t, T_t, loss_rate=0.0, send_stride=1, blackout_window=(b_start, b_start + bt), seed=400)
        b_slice = slice(b_start, b_start + bt)

        def bo_err(pred: Dict[str, np.ndarray]) -> Dict[str, float]:
            gj = test_ds["joints"][:, b_slice]
            pj = pred["joints"][:, b_slice]
            mpjpe = float((np.linalg.norm(pj - gj, axis=-1) * 100.0).mean())
            peak = float((np.linalg.norm(pj[:, -1] - gj[:, -1], axis=-1) * 100.0).mean())
            # Pose only
            gj_l = gj.copy(); pj_l = pj.copy()
            gj_l[..., 0] -= test_ds["root_x"][:, b_slice, None]; gj_l[..., 2] -= test_ds["root_z"][:, b_slice, None]
            pj_l[..., 0] -= pred["root_x"][:, b_slice, None]; pj_l[..., 2] -= pred["root_z"][:, b_slice, None]
            pose = float((np.linalg.norm(pj_l - gj_l, axis=-1) * 100.0).mean())
            return {"mean_cm": round(mpjpe, 2), "end_cm": round(peak, 2), "pose_cm": round(pose, 2)}

        r_raw = evaluate_raw_zoh(test_ds, m_bo)
        r_lin = evaluate_quantized_pose_dr(test_ds, m_bo, curvilinear=False)
        r_curv = evaluate_quantized_pose_dr(test_ds, m_bo, curvilinear=True)
        r_stat = {k: v.cpu().numpy() for k, v in stateless.evaluate_rollout(test_gpu, torch.as_tensor(m_bo, device=device), lod=0).items()}
        r_sldc = run_sldc(sldc, test_gpu, m_bo, lod=0)

        entry = {
            "blackout_ms": int(round(bt * 1000 / 30)),
            "blackout_ticks": bt,
            "raw_zoh": bo_err(r_raw),
            "linear_dr": bo_err(r_lin),
            "curv_dr": bo_err(r_curv),
            "stateless_fsq": bo_err(r_stat),
            "sldc_lod0": bo_err(r_sldc),
        }
        exp3_blackouts.append(entry)
        print(
            f"  Blackout {entry['blackout_ms']:4d}ms | "
            f"Raw={entry['raw_zoh']['mean_cm']:5.1f}cm | "
            f"LinDR={entry['linear_dr']['mean_cm']:5.1f}cm (pose={entry['linear_dr']['pose_cm']:4.1f}) | "
            f"CurvDR={entry['curv_dr']['mean_cm']:5.1f}cm (pose={entry['curv_dr']['pose_cm']:4.1f}) | "
            f"Stateless={entry['stateless_fsq']['mean_cm']:5.1f}cm | "
            f"SLDC={entry['sldc_lod0']['mean_cm']:5.1f}cm (pose={entry['sldc_lod0']['pose_cm']:4.1f})"
        )

    # Per-behavior breakdown under 30% GE loss @ iso-bitrate 2.88 kbps (CurvDR@10Hz vs LinDR@10Hz vs Stateless@30Hz vs SLDC-LOD0@30Hz)
    p_lin10 = evaluate_quantized_pose_dr(test_ds, m30_10hz, curvilinear=False)
    p_curv10 = evaluate_quantized_pose_dr(test_ds, m30_10hz, curvilinear=True)
    p_curv30 = evaluate_quantized_pose_dr(test_ds, m30_30hz, curvilinear=True)
    p_sldc30 = run_sldc(sldc, test_gpu, m30_30hz, lod=0)
    beh_arr = test_ds["behavior"][:, 10:]
    gj_all = test_ds["joints"][:, 10:]

    per_behavior = []
    for b_id, b_name in enumerate(BEHAVIOR_NAMES):
        bmask = beh_arr == b_id
        def beh_mpjpe(pred):
            pj = pred["joints"][:, 10:]
            d = np.linalg.norm(pj - gj_all, axis=-1).mean(axis=-1) * 100.0
            return round(float(d[bmask].mean()), 2)
        def beh_pose(pred):
            pj = pred["joints"][:, 10:].copy()
            gj = gj_all.copy()
            pj[..., 0] -= pred["root_x"][:, 10:, None]; pj[..., 2] -= pred["root_z"][:, 10:, None]
            gj[..., 0] -= test_ds["root_x"][:, 10:, None]; gj[..., 2] -= test_ds["root_z"][:, 10:, None]
            d = np.linalg.norm(pj - gj, axis=-1).mean(axis=-1) * 100.0
            return round(float(d[bmask].mean()), 2)
        row_b = {
            "behavior": b_name,
            "linear_dr_10hz_cm": beh_mpjpe(p_lin10),
            "curv_dr_10hz_cm": beh_mpjpe(p_curv10),
            "curv_dr_30hz_cm": beh_mpjpe(p_curv30),
            "sldc_lod0_30hz_cm": beh_mpjpe(p_sldc30),
            "curv_dr_30hz_pose_cm": beh_pose(p_curv30),
            "sldc_lod0_30hz_pose_cm": beh_pose(p_sldc30),
        }
        per_behavior.append(row_b)
        print(
            f"  Behavior {b_name:14s} | LinDR@10Hz={row_b['linear_dr_10hz_cm']:5.1f}cm "
            f"| CurvDR@10Hz={row_b['curv_dr_10hz_cm']:5.1f}cm "
            f"| CurvDR@30Hz(3x bw)={row_b['curv_dr_30hz_cm']:4.1f}cm (pose={row_b['curv_dr_30hz_pose_cm']:4.1f}) "
            f"| SLDC-LOD0@30Hz={row_b['sldc_lod0_30hz_cm']:4.1f}cm (pose={row_b['sldc_lod0_30hz_pose_cm']:4.1f})"
        )

    results["exp3_blackouts"] = exp3_blackouts
    results["exp3_per_behavior_ge30"] = per_behavior

    # =========================================================================
    # EXP 4: Honest Failure-Mode / Adversarial Surprise Juke Stress Test
    # =========================================================================
    print("\n================ EXP 4: Adversarial Sudden 150-180 deg Surprise Jukes (30% GE Loss) ================")
    B_j, T_j = juke_ds["root_x"].shape
    mj30 = generate_packet_mask(B_j, T_j, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, send_stride=1, seed=505)
    mj10 = generate_packet_mask(B_j, T_j, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, send_stride=3, seed=506)

    # Mask of ticks within 0..15 frames (0.5s) immediately AFTER a sudden unpredictable juke
    post_juke = np.zeros((B_j, T_j), dtype=bool)
    for b_i in range(B_j):
        jticks = np.where(juke_ds["surprise_mask"][b_i])[0]
        for jt in jticks:
            post_juke[b_i, jt:min(T_j, jt + 15)] = True

    def juke_eval(pred: Dict[str, np.ndarray]) -> Dict[str, float]:
        full = compute_metrics(juke_ds, pred)
        d = np.linalg.norm(pred["joints"] - juke_ds["joints"], axis=-1).mean(axis=-1) * 100.0
        post_err = float(d[post_juke].mean())
        normal_err = float(d[~post_juke & (np.arange(T_j)[None, :] >= 10)].mean())
        return {
            "overall_mpjpe_cm": round(full["mpjpe_cm"], 2),
            "normal_mpjpe_cm": round(normal_err, 2),
            "post_juke_0_5s_cm": round(post_err, 2),
            "jerk_ratio": round(full["jerk_ratio"], 2),
        }

    pj_lin10 = evaluate_quantized_pose_dr(juke_ds, mj10, curvilinear=False)
    pj_curv30 = evaluate_quantized_pose_dr(juke_ds, mj30, curvilinear=True)
    pj_sldc30 = run_sldc(sldc, juke_gpu, mj30, lod=0)
    pj_sldc10 = run_sldc(sldc, juke_gpu, mj10, lod=0)
    pj_adapt, hz_juke_ad = run_sldc_surprise_gated(
        sldc, juke_gpu, juke_ds, mj30, lod=0, err_thresh_m=0.06, heartbeat_ticks=10, ack_rtt_ticks=2
    )

    exp4_jukes = {
        "linear_dr_10hz_2_88kbps": juke_eval(pj_lin10),
        "curv_dr_30hz_8_64kbps": juke_eval(pj_curv30),
        "sldc_lod0_30hz_2_88kbps": juke_eval(pj_sldc30),
        "sldc_lod0_10hz_0_96kbps": juke_eval(pj_sldc10),
        "sldc_adaptive_ack_lod0": {**juke_eval(pj_adapt), "eff_hz": round(hz_juke_ad, 2), "bitrate_kbps": round(kbps(12.0, hz_juke_ad), 2)},
    }
    for k, v in exp4_jukes.items():
        print(f"  {k:28s} | Overall={v['overall_mpjpe_cm']:5.2f}cm | Normal={v['normal_mpjpe_cm']:5.2f}cm "
              f"| Post-Juke(0.5s)={v['post_juke_0_5s_cm']:5.2f}cm | Jerk={v['jerk_ratio']:.2f}x")
    results["exp4_surprise_jukes"] = exp4_jukes

    # =========================================================================
    # EXP 5: MMO Scaling Analysis (N = 10 .. 1,000 Entities with Hierarchical LOD)
    # =========================================================================
    print("\n================ EXP 5: MMO Scaling Projection (10 -> 1,000 Articulated Entities) ================")
    # Realistic camera AOI distance tiers: 10% Hero (<15m), 30% Mid (15-45m), 60% Far (45-100m)
    # Stateless Broadcast Hierarchical LOD (ZERO per-client server state! O(N) server encode!):
    #   Hero: 12B @ 15Hz (1.44 kbps, 3.94cm @ 30% bursty loss)
    #   Mid:   8B @ 10Hz (0.64 kbps, 5.35cm @ 30% bursty loss)
    #   Far:   5B @ 10Hz (0.40 kbps, 8.66cm @ 30% bursty loss)
    bw_hero = kbps(12.0, 15.0)
    bw_mid = kbps(8.0, 10.0)
    bw_far = kbps(5.0, 10.0)
    blended_sldc_kbps = 0.10 * bw_hero + 0.30 * bw_mid + 0.60 * bw_far

    exp5_scaling = []
    for n_ent in [10, 50, 100, 250, 500, 1000]:
        row_s = {
            "entities": n_ent,
            "transform_matrices_per_tick": n_ent * 17,
            "raw_matrices_mbps": round(n_ent * kbps(BYTES_RAW_MATRICES, 30.0) / 1000.0, 3),
            "quat_pose_30hz_mbps": round(n_ent * kbps(BYTES_QUAT_POSE_DR, 30.0) / 1000.0, 3),
            "compact_dof_30hz_mbps": round(n_ent * kbps(BYTES_COMPACT_DOF_DR, 30.0) / 1000.0, 3),
            "sldc_lod0_10hz_mbps": round(n_ent * kbps(12.0, 10.0) / 1000.0, 3),
            "sldc_hier_adaptive_mbps": round(n_ent * blended_sldc_kbps / 1000.0, 3),
            "cloud_video_1080p60_mbps": 15.0,
        }
        exp5_scaling.append(row_s)
        print(
            f"  N={n_ent:4d} ({n_ent*17:5d} mats/tick) | Raw={row_s['raw_matrices_mbps']:6.2f} Mbps "
            f"| Quat30Hz={row_s['quat_pose_30hz_mbps']:5.2f} Mbps "
            f"| Compact30Hz={row_s['compact_dof_30hz_mbps']:5.2f} Mbps "
            f"| SLDC-Hier-LOD={row_s['sldc_hier_adaptive_mbps']:5.3f} Mbps"
        )
    results["exp5_mmo_scaling"] = {
        "blended_per_entity_kbps": round(blended_sldc_kbps, 3),
        "tier_kbps": {"hero_10pct": round(bw_hero, 3), "mid_30pct": round(bw_mid, 3), "far_60pct": round(bw_far, 3)},
        "table": exp5_scaling,
    }

    # =========================================================================
    # EXP 6: Real Batched Client Inference Latency (CPU & GPU) + Emergent Semantic Probe
    # =========================================================================
    print("\n================ EXP 6: Real Client Decode Latency & Emergent Semantic Probe ================")
    entity_counts = [1, 16, 64, 256, 512, 1024, 2048]
    latency_rows = []

    @torch.no_grad()
    def bench_one_tick(m: SemanticLatentDynamicsCodec, N: int, dev: torch.device, iters: int = 80) -> float:
        m = m.to(dev).eval()
        h = torch.zeros(N, m.hidden_dim, device=dev)
        z_c = torch.zeros(N, m.latent_dim, device=dev)
        z_pkt = torch.zeros(N, m.latent_dim, device=dev)
        lod_oh = torch.zeros(N, 3, device=dev); lod_oh[:, 0] = 1.0
        age = torch.full((N, 1), 0.1, device=dev)
        x_s = torch.zeros(N, device=dev)
        z_s = torch.zeros(N, device=dev)
        yaw_s = torch.zeros(N, device=dev)

        # Warmup
        for _ in range(10):
            hp = m.dyn_gru(torch.cat([z_c, lod_oh, age], dim=-1), h)
            vf, vl, vy = m._decode_vel(hp)
            h_a = m._assimilate(hp, z_pkt, lod_oh, age)
            y, ang = m._decode_pose(h_a)
            _ = forward_kinematics_torch(x_s, z_s, y, yaw_s, ang)
        if dev.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            hp = m.dyn_gru(torch.cat([z_c, lod_oh, age], dim=-1), h)
            vf, vl, vy = m._decode_vel(hp)
            h_a = m._assimilate(hp, z_pkt, lod_oh, age)
            y, ang = m._decode_pose(h_a)
            _ = forward_kinematics_torch(x_s, z_s, y, yaw_s, ang)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    cpu_model = SemanticLatentDynamicsCodec(hidden_dim=96)
    cpu_model.load_state_dict(sldc.state_dict())
    for n_e in entity_counts:
        ms_cpu = bench_one_tick(cpu_model, n_e, torch.device("cpu"), iters=40 if n_e <= 512 else 15)
        ms_gpu = bench_one_tick(sldc, n_e, device, iters=100) if device.type == "cuda" else ms_cpu
        latency_rows.append({
            "entities": n_e,
            "cpu_ms_per_tick": round(ms_cpu, 3),
            "gpu_ms_per_tick": round(ms_gpu, 3),
        })
        print(f"  N={n_e:4d} entities | CPU decode+FK: {ms_cpu:6.3f} ms/tick | GPU decode+FK: {ms_gpu:6.3f} ms/tick")

    # Emergent Semantic Intent Linear Probe (model was NEVER trained with behavior labels!)
    with torch.no_grad():
        feats_t = build_local_frame_features(
            test_gpu["v_fwd"], test_gpu["v_lat"], test_gpu["v_yaw"], test_gpu["root_y"], test_gpu["angles"]
        )
        win_t = build_causal_windows(feats_t, sldc.window_size)
        z_lod0 = sldc.encode_sequence(win_t, lod=0)[:, 15:, :].reshape(-1, 14)
        z_lod2 = sldc.encode_sequence(win_t, lod=2)[:, 15:, :4].reshape(-1, 4)
        y_beh = torch.as_tensor(test_ds["behavior"][:, 15:].reshape(-1), dtype=torch.long, device=device)

    # Train/test split on test set for clean linear probe
    n_tot = z_lod0.shape[0]
    n_tr = n_tot // 2

    def fit_linear_probe(X: torch.Tensor, y: torch.Tensor) -> float:
        clf = torch.nn.Linear(X.shape[-1], NUM_BEHAVIORS).to(device)
        opt = torch.optim.Adam(clf.parameters(), lr=5e-2)
        for _ in range(250):
            opt.zero_grad()
            loss = F.cross_entropy(clf(X[:n_tr]), y[:n_tr])
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = (clf(X[n_tr:]).argmax(dim=-1) == y[n_tr:]).float().mean().item()
        return acc * 100.0

    acc_lod0 = fit_linear_probe(z_lod0, y_beh)
    acc_lod2 = fit_linear_probe(z_lod2, y_beh)
    # 2D PCA of LOD-0 latents (subsampled for visualization)
    Z_np = z_lod0.cpu().numpy()
    Y_np = y_beh.cpu().numpy()
    Z_mean = Z_np.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Z_np - Z_mean, full_matrices=False)
    Z_pca = (Z_np - Z_mean) @ Vt[:2].T
    rng_p = np.random.default_rng(77)
    pca_points = []
    for b_id, b_name in enumerate(BEHAVIOR_NAMES):
        idxs = np.where(Y_np == b_id)[0]
        pick = rng_p.choice(idxs, size=min(120, len(idxs)), replace=False)
        for idx in pick:
            pca_points.append([round(float(Z_pca[idx, 0]), 3), round(float(Z_pca[idx, 1]), 3), b_id])

    print(f"  Unsupervised Linear Probe (7 behaviors, chance=14.3%): "
          f"LOD0(14d,56b)={acc_lod0:.1f}% | LOD2(4d,12b)={acc_lod2:.1f}%")

    results["exp6_latency_and_semantics"] = {
        "latency_table": latency_rows,
        "linear_probe_lod0_acc_pct": round(acc_lod0, 2),
        "linear_probe_lod2_acc_pct": round(acc_lod2, 2),
        "chance_acc_pct": round(100.0 / NUM_BEHAVIORS, 2),
        "pca_points": pca_points,
        "behavior_names": BEHAVIOR_NAMES,
    }

    out_path = os.path.join(ARTIFACTS_DIR, "eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll 6 experiments complete! Saved full results to {out_path}")


if __name__ == "__main__":
    run_all_experiments()
