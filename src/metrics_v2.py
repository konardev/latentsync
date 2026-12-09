"""
Phase 1-4 Evaluation Metrics & Fair Classical Baselines for Real LAFAN1 17-Joint MoCap.

Metrics:
  - 3D MPJPE (mean, p95, p99) across 17 world joints (cm)
  - Root XZ error & Root-aligned local articulated Pose error (cm)
  - 3D Joint Velocity Error (m/s) & Jerk Ratio (x GT)
  - Phase 3: Ground-Plane Foot-Skate Velocity (cm/s during planted stance)
  - Phase 3: Time-to-Converge (ms) to < 5cm / < 8cm after 500ms blackout or 180-deg juke
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from channel import ANCHOR_LOD0, quantize_anchor_np, quantize_uniform_np
from lafan1_ingest import (
    DT,
    LEFT_FOOT_IDX,
    NUM_BONES,
    RIGHT_FOOT_IDX,
    fk_from_bone_dirs_np,
    oct_encode_np,
    quantize_bone_dirs_oct_np,
    wrap_angle_np,
)

BYTES_RAW_MATRICES = 17 * 12 * 4   # 816 B
BYTES_QUAT_POSE_DR = 69.0          # Smallest-3 3D quats + root/vel (with 2B hdr ~71B)
BYTES_COMPACT_POSE_DR = 36.0       # Reference 36 B/pkt = 8.64 kbps @ 30Hz (matching Phase 1 spec)
BYTES_OCT_FALLBACK = 45.0          # 2B hdr + 43B octahedral 16-bone keyframe (0.20 cm accuracy)


def evaluate_raw_zoh_v2(ds: Dict[str, np.ndarray], pkt_mask: np.ndarray) -> Dict[str, np.ndarray]:
    gj = ds["joints"]
    rx, rz, ry, ryaw = ds["root_x"], ds["root_z"], ds["root_y"], ds["root_yaw"]
    bd = ds["bone_dirs"]
    B, T = rx.shape

    pj = np.zeros_like(gj)
    px, pz, py, pyaw = np.zeros_like(rx), np.zeros_like(rz), np.zeros_like(ry), np.zeros_like(ryaw)
    pbd = np.zeros_like(bd)
    pj[:, 0], px[:, 0], pz[:, 0], py[:, 0], pyaw[:, 0], pbd[:, 0] = gj[:, 0], rx[:, 0], rz[:, 0], ry[:, 0], ryaw[:, 0], bd[:, 0]

    for t in range(1, T):
        arr = pkt_mask[:, t]
        pj[:, t] = np.where(arr[:, None, None], gj[:, t], pj[:, t - 1])
        px[:, t] = np.where(arr, rx[:, t], px[:, t - 1])
        pz[:, t] = np.where(arr, rz[:, t], pz[:, t - 1])
        py[:, t] = np.where(arr, ry[:, t], py[:, t - 1])
        pyaw[:, t] = np.where(arr, ryaw[:, t], pyaw[:, t - 1])
        pbd[:, t] = np.where(arr[:, None, None], bd[:, t], pbd[:, t - 1])
    return {"root_x": px, "root_z": pz, "root_y": py, "root_yaw": pyaw, "bone_dirs": pbd, "joints": pj}


def evaluate_classical_dr_v2(
    ds: Dict[str, np.ndarray],
    pkt_mask: np.ndarray,
    curvilinear: bool = False,
    err_decay: float = 0.45,
    pose_blend: float = 0.65,
    oct_bits: int = 8,
) -> Dict[str, np.ndarray]:
    """
    Fair industry-standard Quantized Pose Snapshot + Dead Reckoning on real LAFAN1 MoCap.
    Uses bit-exact 8-bit octahedral bone direction quantization (0.20 cm clean precision,
    strictly equivalent/better than smallest-3 quaternions) + quantized anchor & velocities.
    Uses identical innovation-adaptive smoothing (err_decay=0.45) as SLDCv2 for 100% fair comparison!
    """
    rx, rz, ry, ryaw = ds["root_x"], ds["root_z"], ds["root_y"], ds["root_yaw"]
    vf, vl, vyaw = ds["v_fwd"], ds["v_lat"], ds["v_yaw"]
    bd = ds["bone_dirs"]
    rl = ds["rig_lengths"]
    ll = ds["leg_len"]
    B, T = rx.shape

    qx, qz, qyaw = quantize_anchor_np(rx, rz, ryaw, ANCHOR_LOD0)
    qy_n = quantize_uniform_np(ry / ll[:, None], -0.2, 3.2, 10).astype(np.float32)
    qy = qy_n * ll[:, None]

    gt_vy = np.zeros_like(ry)
    gt_vy[:, 1:] = (ry[:, 1:] - ry[:, :-1]) / DT

    qvf = quantize_uniform_np(vf / ll[:, None], -9.0, 9.0, 10).astype(np.float32) * ll[:, None]
    qvl = quantize_uniform_np(vl / ll[:, None], -9.0, 9.0, 10).astype(np.float32) * ll[:, None]
    qvy = quantize_uniform_np(gt_vy / ll[:, None], -8.0, 8.0, 8).astype(np.float32) * ll[:, None]
    qvyaw = quantize_uniform_np(vyaw, -8.0, 8.0, 8).astype(np.float32)
    qbd = quantize_bone_dirs_oct_np(bd, bits_per_axis=oct_bits)

    sq, cq = np.sin(qyaw), np.cos(qyaw)
    qvx_w = qvf * sq + qvl * cq
    qvz_w = qvf * cq - qvl * sq

    x_sim, z_sim, y_sim, yaw_sim = qx[:, 0].copy(), qz[:, 0].copy(), qy[:, 0].copy(), qyaw[:, 0].copy()
    vis_ex = np.zeros(B, dtype=np.float32)
    vis_ez = np.zeros(B, dtype=np.float32)
    vis_eyaw = np.zeros(B, dtype=np.float32)

    vx_c, vz_c = qvx_w[:, 0].copy(), qvz_w[:, 0].copy()
    vf_c, vl_c, vy_c, vyaw_c = qvf[:, 0].copy(), qvl[:, 0].copy(), qvy[:, 0].copy(), qvyaw[:, 0].copy()
    y_vis = qy[:, 0].copy()
    bd_cur = qbd[:, 0].copy()
    bd_tgt = qbd[:, 0].copy()

    ox, oz, oy, oyaw = np.zeros_like(rx), np.zeros_like(rz), np.zeros_like(ry), np.zeros_like(ryaw)
    obd = np.zeros_like(bd)
    ox[:, 0], oz[:, 0], oy[:, 0], oyaw[:, 0], obd[:, 0] = x_sim, z_sim, y_sim, yaw_sim, bd_cur

    stand_h = 1.05 * ll
    for t in range(1, T):
        arr = pkt_mask[:, t]
        yaw_p = wrap_angle_np(yaw_sim + vyaw_c * DT)
        if curvilinear:
            sp, cp = np.sin(yaw_p), np.cos(yaw_p)
            x_p = x_sim + (vf_c * sp + vl_c * cp) * DT
            z_p = z_sim + (vf_c * cp - vl_c * sp) * DT
            airborne = (y_sim > stand_h + 0.08) | (vy_c > 0.5)
            vy_next = np.where(airborne, vy_c - 9.81 * DT, vy_c * 0.65)
            y_p = np.where(airborne, np.maximum(0.15, y_sim + vy_next * DT), np.clip(y_sim + vy_next * DT, 0.15, 2.8))
            vy_c = vy_next
        else:
            x_p = x_sim + vx_c * DT
            z_p = z_sim + vz_c * DT
            y_p = np.clip(y_sim + vy_c * DT * 0.4, 0.15, 2.8)

        xvp = x_p + vis_ex * err_decay
        zvp = z_p + vis_ez * err_decay
        yvp = wrap_angle_np(yaw_p + vis_eyaw * err_decay)

        ax, az, ay, ayaw = qx[:, t], qz[:, t], qy[:, t], qyaw[:, t]
        x_sim = np.where(arr, ax, x_p)
        z_sim = np.where(arr, az, z_p)
        y_sim = np.where(arr, ay, y_p)
        yaw_sim = np.where(arr, ayaw, yaw_p)

        nex, nez, ney = xvp - ax, zvp - az, wrap_angle_np(yvp - ayaw)
        em = np.sqrt(nex * nex + nez * nez + 1e-8)
        bk = 0.55 * np.clip((em - 0.035) / 0.25, 0.0, 1.0)
        yk = 0.55 * np.clip((np.abs(ney) - 0.08) / 0.35, 0.0, 1.0)
        vis_ex = np.where(arr, nex * bk, vis_ex * err_decay)
        vis_ez = np.where(arr, nez * bk, vis_ez * err_decay)
        vis_eyaw = np.where(arr, ney * yk, vis_eyaw * err_decay)

        vx_c = np.where(arr, qvx_w[:, t], vx_c)
        vz_c = np.where(arr, qvz_w[:, t], vz_c)
        vf_c = np.where(arr, qvf[:, t], vf_c)
        vl_c = np.where(arr, qvl[:, t], vl_c)
        vy_c = np.where(arr, qvy[:, t], vy_c)
        vyaw_c = np.where(arr, qvyaw[:, t], vyaw_c)

        y_vis = y_vis + pose_blend * (y_sim - y_vis)
        bd_tgt = np.where(arr[:, None, None], qbd[:, t], bd_tgt)
        bd_mix = bd_cur + pose_blend * (bd_tgt - bd_cur)
        bd_cur = bd_mix / np.maximum(np.linalg.norm(bd_mix, axis=-1, keepdims=True), 1e-6)

        ox[:, t] = x_sim + vis_ex
        oz[:, t] = z_sim + vis_ez
        oy[:, t] = y_vis
        oyaw[:, t] = wrap_angle_np(yaw_sim + vis_eyaw)
        obd[:, t] = bd_cur

    joints = fk_from_bone_dirs_np(ox, oz, oy, oyaw, obd, rl[:, None, :])
    return {"root_x": ox, "root_z": oz, "root_y": oy, "root_yaw": oyaw, "bone_dirs": obd, "joints": joints}


def _exp_golomb_bits(delta_int: np.ndarray) -> np.ndarray:
    """Exact optimal universal Exp-Golomb code length in bits for signed integer deltas (zigzag mapped)."""
    u = np.where(delta_int >= 0, 2 * delta_int, -2 * delta_int - 1).astype(np.int64)
    # Code length = 1 + 2 * floor(log2(u + 1))
    return 1 + 2 * np.floor(np.log2(u + 1.0)).astype(np.int64)


def evaluate_delta_entropy_dr_v2(
    ds: Dict[str, np.ndarray],
    pkt_mask: np.ndarray,
    mode: str = "broadcast_gop",
    gop_len: int = 15,
    rtt_ticks: int = 2,
    err_decay: float = 0.45,
    pose_blend: float = 0.65,
) -> Tuple[Dict[str, np.ndarray], float]:
    """
    Fair Classical SOTA Baseline: Predictive Temporal Delta + Exp-Golomb Entropy Coding + Curvilinear-DR.
    Modes:
      - 'broadcast_gop': Stateless 1-to-N broadcast (like H.264/HEVC P-frames with periodic I-frame every `gop_len` ticks).
                         If any P-frame drops, subsequent P-frames cannot decode until the next I-frame arrives!
      - 'unicast_rtt_ack': Stateful per-client 1-to-1 delta coding relative to last ACKed tick (delayed by `rtt_ticks`=66ms),
                           auto-capping packet size at 45B I-frame when delta exceeds keyframe size.
    Returns:
      (pred_dict, mean_wire_bytes_per_sent_packet)
    """
    rx, rz, ry, ryaw = ds["root_x"], ds["root_z"], ds["root_y"], ds["root_yaw"]
    vf, vl, vyaw = ds["v_fwd"], ds["v_lat"], ds["v_yaw"]
    bd, rl, ll = ds["bone_dirs"], ds["rig_lengths"], ds["leg_len"]
    B, T = rx.shape

    # Quantize exact integer symbol table Q: shape (B, T, 40)
    half = ANCHOR_LOD0.cell_size * 0.5
    def _qi(v, lo, hi, bits):
        lv = (1 << bits) - 1
        return np.round(np.clip((v - lo) / (hi - lo), 0.0, 1.0) * lv).astype(np.int32)

    q_x = _qi(rx, -half, half, 14)
    q_z = _qi(rz, -half, half, 14)
    yaw_lv = 1 << 10
    q_yaw = (np.floor((((ryaw + np.pi) % (2 * np.pi)) / (2 * np.pi)) * yaw_lv + 0.5).astype(np.int32)) % yaw_lv
    q_y = _qi(ry / ll[:, None], -0.2, 3.2, 10)
    gt_vy = np.zeros_like(ry); gt_vy[:, 1:] = (ry[:, 1:] - ry[:, :-1]) / DT
    q_vf = _qi(vf / ll[:, None], -9.0, 9.0, 10)
    q_vl = _qi(vl / ll[:, None], -9.0, 9.0, 10)
    q_vy = _qi(gt_vy / ll[:, None], -8.0, 8.0, 8)
    q_vyaw = _qi(vyaw, -8.0, 8.0, 8)
    oct_xy = oct_encode_np(bd)  # (B, T, 16, 2)
    q_oct = _qi(oct_xy, -1.0, 1.0, 8).reshape(B, T, 32)
    Q = np.concatenate([
        q_x[..., None], q_z[..., None], q_yaw[..., None], q_y[..., None],
        q_vf[..., None], q_vl[..., None], q_vy[..., None], q_vyaw[..., None],
        q_oct,
    ], axis=-1)  # (B, T, 40)

    # Determine effective decodable mask & exact wire bytes per sent packet
    dec_mask = np.zeros((B, T), dtype=bool)
    dec_mask[:, 0] = True
    wire_bytes_sum = 0.0
    sent_count = 0

    if mode == "broadcast_gop":
        synced = np.ones(B, dtype=bool)
        for t in range(1, T):
            is_iframe = (t % gop_len == 0)
            if is_iframe:
                wire_bytes_sum += B * 45.0
                sent_count += B
                synced = pkt_mask[:, t].copy()
                dec_mask[:, t] = synced
            else:
                # Server encodes P-frame delta Q[t] - Q[t-1] (broadcast once for all viewers)
                d = Q[:, t] - Q[:, t - 1]
                # Circular wrap for yaw (index 2, mod 1024)
                d[:, 2] = ((d[:, 2] + 512) % 1024) - 512
                bits = 16 + _exp_golomb_bits(d).sum(axis=-1)
                p_bytes = np.minimum(45.0, np.ceil(bits / 8.0))
                wire_bytes_sum += float(p_bytes.sum())
                sent_count += B
                synced = synced & pkt_mask[:, t]
                dec_mask[:, t] = synced
    else:
        # Unicast stateful RTT-ACK delta coding: server encodes delta relative to client's last ACKed tick (delayed by rtt_ticks)
        last_recvd_tick = np.zeros(B, dtype=np.int32)
        recv_hist = np.zeros((B, T), dtype=np.int32)
        for t in range(1, T):
            ack_t = recv_hist[:, max(0, t - rtt_ticks)]
            ref_q = Q[np.arange(B), ack_t]
            d = Q[:, t] - ref_q
            d[:, 2] = ((d[:, 2] + 512) % 1024) - 512
            bits = 16 + _exp_golomb_bits(d).sum(axis=-1)
            # Add 1 extra byte for ref_seq_id in unicast delta header, capped at 45B I-frame
            p_bytes = np.minimum(45.0, np.ceil((bits + 8) / 8.0))
            wire_bytes_sum += float(p_bytes.sum())
            sent_count += B
            arr = pkt_mask[:, t]
            dec_mask[:, t] = arr
            last_recvd_tick = np.where(arr, t, last_recvd_tick)
            recv_hist[:, t] = last_recvd_tick

    mean_wire_b = wire_bytes_sum / max(sent_count, 1)
    pred = evaluate_classical_dr_v2(ds, dec_mask, curvilinear=True, err_decay=err_decay, pose_blend=pose_blend, oct_bits=8)
    return pred, mean_wire_b


def compute_posthoc_kinematic_contact_np(joints: np.ndarray, leg_len: np.ndarray) -> np.ndarray:
    """Post-hoc kinematic heuristic contact estimator (ablation baseline vs. learned neural contact intent)."""
    B, T = joints.shape[:2]
    c = np.zeros((B, T, 2), dtype=np.float32)
    h_th = 0.15 * np.maximum(leg_len, 0.3)[:, None]
    v_th = 0.35 * np.maximum(leg_len, 0.3)[:, None]
    for ci, fidx in enumerate((LEFT_FOOT_IDX, RIGHT_FOOT_IDX)):
        f = joints[:, :, fidx, :]
        h = f[:, :, 1]
        v = np.zeros((B, T), dtype=np.float32)
        v[:, 1:] = np.hypot(f[:, 1:, 0] - f[:, :-1, 0], f[:, 1:, 2] - f[:, :-1, 2]) / DT
        ch = 1.0 / (1.0 + np.exp(np.clip((h - h_th) / 0.025, -20.0, 20.0)))
        cv = 1.0 / (1.0 + np.exp(np.clip((v - v_th) / 0.10, -20.0, 20.0)))
        c[:, :, ci] = ch * cv
    return c


def compute_metrics_v2(
    gt: Dict[str, np.ndarray],
    pred: Dict[str, np.ndarray],
    start_tick: int = 10,
) -> Dict[str, float]:
    """
    Full Phase 1-4 metrics including p99 OOD tail bound and Phase 3 ground-plane foot-skate velocity.
    """
    gj = gt["joints"][:, start_tick:]
    pj = pred["joints"][:, start_tick:]

    jdist = np.linalg.norm(pj - gj, axis=-1) * 100.0  # (B, T', 17)
    f_mpjpe = jdist.mean(axis=-1)                     # (B, T')
    mpjpe_cm = float(f_mpjpe.mean())
    p95_cm = float(np.percentile(f_mpjpe, 95))
    p99_cm = float(np.percentile(f_mpjpe, 99))

    dx = pred["root_x"][:, start_tick:] - gt["root_x"][:, start_tick:]
    dz = pred["root_z"][:, start_tick:] - gt["root_z"][:, start_tick:]
    root_cm = float((np.hypot(dx, dz) * 100.0).mean())

    gj_l = gj.copy(); pj_l = pj.copy()
    gj_l[..., 0] -= gt["root_x"][:, start_tick:, None]; gj_l[..., 2] -= gt["root_z"][:, start_tick:, None]
    pj_l[..., 0] -= pred["root_x"][:, start_tick:, None]; pj_l[..., 2] -= pred["root_z"][:, start_tick:, None]
    pose_cm = float((np.linalg.norm(pj_l - gj_l, axis=-1) * 100.0).mean())

    # 3D Joint velocity & jerk
    gv = np.diff(gj, axis=1) / DT
    pv = np.diff(pj, axis=1) / DT
    vel_mps = float(np.linalg.norm(pv - gv, axis=-1).mean())

    ga = np.diff(gv, axis=1) / DT
    pa = np.diff(pv, axis=1) / DT
    gjerk = np.diff(ga, axis=1) / DT
    pjerk = np.diff(pa, axis=1) / DT
    gt_j = float(np.linalg.norm(gjerk, axis=-1).mean())
    pr_j = float(np.linalg.norm(pjerk, axis=-1).mean())
    jerk_ratio = pr_j / max(gt_j, 1e-6)

    # Phase 3: Ground-Plane Foot-Skate Velocity (cm/s during planted stance)
    # Planted stance defined from GT: foot height < 14 cm AND GT horizontal foot speed < 20 cm/s
    skate_vals = []
    gt_skate_vals = []
    for fidx in (LEFT_FOOT_IDX, RIGHT_FOOT_IDX):
        gf = gj[:, :, fidx, :]  # (B, T', 3)
        pf = pj[:, :, fidx, :]
        gf_h = 0.5 * (gf[:, :-1, 1] + gf[:, 1:, 1])
        gf_vxz = np.hypot(gf[:, 1:, 0] - gf[:, :-1, 0], gf[:, 1:, 2] - gf[:, :-1, 2]) / DT
        pf_vxz = np.hypot(pf[:, 1:, 0] - pf[:, :-1, 0], pf[:, 1:, 2] - pf[:, :-1, 2]) / DT
        contact = (gf_h < 0.14) & (gf_vxz < 0.20)
        if contact.any():
            skate_vals.append(pf_vxz[contact] * 100.0)
            gt_skate_vals.append(gf_vxz[contact] * 100.0)
    foot_skate_cmps = float(np.concatenate(skate_vals).mean()) if skate_vals else 0.0
    gt_foot_skate_cmps = float(np.concatenate(gt_skate_vals).mean()) if gt_skate_vals else 0.0

    return {
        "mpjpe_cm": mpjpe_cm,
        "p95_cm": p95_cm,
        "p99_cm": p99_cm,
        "root_cm": root_cm,
        "pose_cm": pose_cm,
        "vel_mps": vel_mps,
        "jerk_ratio": jerk_ratio,
        "foot_skate_cmps": foot_skate_cmps,
        "gt_foot_skate_cmps": gt_foot_skate_cmps,
    }


def compute_time_to_converge_ms(
    gt_joints: np.ndarray,
    pred_joints: np.ndarray,
    event_ticks: np.ndarray,
    thresh_cm: float = 5.0,
    max_horizon_ticks: int = 30,
) -> Dict[str, float]:
    """
    Phase 3: Measure exact Time-to-Converge (ms) after each event tick (e.g., end of 500ms blackout
    or onset of 180-deg juke) until 3D MPJPE drops below `thresh_cm`!
    event_ticks: (B,) integer tick index where recovery begins.
    """
    B, T = gt_joints.shape[:2]
    f_err = np.linalg.norm(pred_joints - gt_joints, axis=-1).mean(axis=-1) * 100.0  # (B, T)
    ttcs = []
    peak_errs = []
    converged_count = 0
    for b in range(B):
        t0 = int(event_ticks[b])
        end = min(T, t0 + max_horizon_ticks)
        seg = f_err[b, t0:end]
        peak_errs.append(float(seg.max()) if len(seg) else 0.0)
        hits = np.where(seg <= thresh_cm)[0]
        if len(hits) > 0:
            ttcs.append(float(hits[0]) * DT * 1000.0)
            converged_count += 1
        else:
            ttcs.append(float(max_horizon_ticks) * DT * 1000.0)
    return {
        "mean_ttc_ms": round(float(np.mean(ttcs)), 1),
        "median_ttc_ms": round(float(np.median(ttcs)), 1),
        "converged_pct": round(100.0 * converged_count / max(B, 1), 1),
        "mean_peak_cm": round(float(np.mean(peak_errs)), 2),
    }


if __name__ == "__main__":
    from channel import generate_packet_mask
    from lafan1_ingest import load_all_lafan1, sample_windows_from_clips

    clips = load_all_lafan1()
    te = [c for c in clips if c["subject"] == "subject5"]
    ds = sample_windows_from_clips(te, 128, 180, seed=77)
    m30 = generate_packet_mask(128, 180, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, seed=1)
    m30_10 = generate_packet_mask(128, 180, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, send_stride=3, seed=2)

    print("Real LAFAN1 Subject 5 Held-Out Classical Baselines (30% GE Bursty Loss):")
    for name, res in [
        ("Raw-ZOH 816B @30Hz", evaluate_raw_zoh_v2(ds, m30)),
        ("Linear-DR 36-69B @30Hz", evaluate_classical_dr_v2(ds, m30, curvilinear=False)),
        ("Curv-DR 36-69B @30Hz", evaluate_classical_dr_v2(ds, m30, curvilinear=True)),
        ("Curv-DR 36-69B @10Hz", evaluate_classical_dr_v2(ds, m30_10, curvilinear=True)),
    ]:
        m = compute_metrics_v2(ds, res)
        print(
            f"  {name:24s} | MPJPE={m['mpjpe_cm']:5.2f}cm (p95={m['p95_cm']:5.1f}, p99={m['p99_cm']:5.1f}) "
            f"| Pose={m['pose_cm']:4.2f}cm | Jerk={m['jerk_ratio']:.2f}x | FootSkate={m['foot_skate_cmps']:5.1f}cm/s (GT={m['gt_foot_skate_cmps']:.1f})"
        )
