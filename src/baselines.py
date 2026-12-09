"""
Fair, Industry-Standard Classical State Synchronization Baselines.

Includes:
  1. Raw-Matrix-ZOH (816 B/pkt @ 30Hz = 195.8 kbps): Full 17x(3x4) float32 transform matrices, hold on drop.
  2. Quantized-Pose + Linear DR (69 B/pkt Smallest-3 Quats OR 36 B/pkt Compact 20-DOF Angles):
     Standard game engine snapshot sync with world-space linear velocity extrapolation + smooth reconciliation.
  3. Quantized-Pose + Curvilinear-Gravity DR (36 B/pkt):
     Strong hand-engineered classical baseline using local-frame turning-arc DR + gravity for airborne root,
     while holding last articulated joint pose and blending smoothly on arrival.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from channel import ANCHOR_LOD0, quantize_anchor_np, quantize_uniform_np
from sim_world import (
    ANGLE_CENTER,
    ANGLE_SCALE,
    DT,
    NUM_ANGLES,
    NUM_JOINTS,
    STAND_HEIGHT,
    forward_kinematics_np,
    wrap_angle_np,
)

# Exact wire sizes (bytes / entity / packet)
BYTES_RAW_MATRICES = NUM_JOINTS * 12 * 4  # 816 B (17 joints * 3x4 affine float32)
BYTES_QUAT_POSE_DR = 69.0                 # 48b root + 36b vel + 16*29b smallest-3 quats = 548b = 68.5B -> 69B
BYTES_COMPACT_DOF_DR = 36.0               # 48b root + 36b vel + 20*10b angles = 284b = 35.5B -> 36B


def evaluate_raw_zoh(
    dataset: Dict[str, np.ndarray],
    pkt_mask: np.ndarray,
    smooth_alpha: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    Raw 3x4 transform matrix streaming (816 B/pkt) with Zero-Order Hold on dropped packets.
    If smooth_alpha < 1.0, applies exponential smoothing on arrival; default 1.0 = pure snapshot hold.
    """
    gt_joints = dataset["joints"]  # (B, T, 17, 3)
    gt_x = dataset["root_x"]
    gt_z = dataset["root_z"]
    gt_y = dataset["root_y"]
    gt_yaw = dataset["root_yaw"]
    gt_ang = dataset["angles"]
    B, T = gt_x.shape

    pred_joints = np.zeros_like(gt_joints)
    pred_x = np.zeros_like(gt_x)
    pred_z = np.zeros_like(gt_z)
    pred_y = np.zeros_like(gt_y)
    pred_yaw = np.zeros_like(gt_yaw)
    pred_ang = np.zeros_like(gt_ang)

    pred_joints[:, 0] = gt_joints[:, 0]
    pred_x[:, 0] = gt_x[:, 0]
    pred_z[:, 0] = gt_z[:, 0]
    pred_y[:, 0] = gt_y[:, 0]
    pred_yaw[:, 0] = gt_yaw[:, 0]
    pred_ang[:, 0] = gt_ang[:, 0]

    for t in range(1, T):
        arr = pkt_mask[:, t]
        arr3 = arr[:, None, None]
        arr_a = arr[:, None]
        if smooth_alpha >= 0.999:
            pred_joints[:, t] = np.where(arr3, gt_joints[:, t], pred_joints[:, t - 1])
            pred_x[:, t] = np.where(arr, gt_x[:, t], pred_x[:, t - 1])
            pred_z[:, t] = np.where(arr, gt_z[:, t], pred_z[:, t - 1])
            pred_y[:, t] = np.where(arr, gt_y[:, t], pred_y[:, t - 1])
            pred_yaw[:, t] = np.where(arr, gt_yaw[:, t], pred_yaw[:, t - 1])
            pred_ang[:, t] = np.where(arr_a, gt_ang[:, t], pred_ang[:, t - 1])
        else:
            tgt_j = np.where(arr3, gt_joints[:, t], pred_joints[:, t - 1])
            pred_joints[:, t] = pred_joints[:, t - 1] + smooth_alpha * (tgt_j - pred_joints[:, t - 1])
            pred_x[:, t] = pred_joints[:, t, 0, 0]
            pred_y[:, t] = pred_joints[:, t, 0, 1]
            pred_z[:, t] = pred_joints[:, t, 0, 2]
            pred_yaw[:, t] = np.where(arr, gt_yaw[:, t], pred_yaw[:, t - 1])
            pred_ang[:, t] = np.where(arr_a, gt_ang[:, t], pred_ang[:, t - 1])

    return {
        "root_x": pred_x, "root_z": pred_z, "root_y": pred_y, "root_yaw": pred_yaw,
        "angles": pred_ang, "joints": pred_joints,
    }


def evaluate_quantized_pose_dr(
    dataset: Dict[str, np.ndarray],
    pkt_mask: np.ndarray,
    curvilinear: bool = False,
    err_decay: float = 0.62,
    pose_blend: float = 0.55,
) -> Dict[str, np.ndarray]:
    """
    Industry-standard Quantized Pose Snapshot + Dead Reckoning + Smooth Visual Reconciliation.
    Quantizes root (14/14/10/10 bits), velocities (10/10/8/8 bits), and 20 joint angles (10 bits each).
    - curvilinear=False: Standard world-space linear velocity DR (p += v_w * dt, yaw += vyaw * dt)
    - curvilinear=True:  Strong hand-engineered DR using local-frame arc integration + airborne gravity
    """
    gt_x = dataset["root_x"]
    gt_z = dataset["root_z"]
    gt_y = dataset["root_y"]
    gt_yaw = dataset["root_yaw"]
    gt_ang = dataset["angles"]
    gt_vf = dataset["v_fwd"]
    gt_vl = dataset["v_lat"]
    gt_vyaw = dataset["v_yaw"]
    B, T = gt_x.shape

    # Bit-exact quantized packet payloads
    qx, qz, qyaw = quantize_anchor_np(gt_x, gt_z, gt_yaw, ANCHOR_LOD0)
    qy = quantize_uniform_np(gt_y, 0.2, 3.0, 10).astype(np.float32)

    # Vertical velocity from causal finite diff
    gt_vy = np.zeros_like(gt_y)
    gt_vy[:, 1:] = (gt_y[:, 1:] - gt_y[:, :-1]) / DT

    qvf = quantize_uniform_np(gt_vf, -8.0, 8.0, 10).astype(np.float32)
    qvl = quantize_uniform_np(gt_vl, -8.0, 8.0, 10).astype(np.float32)
    qvy = quantize_uniform_np(gt_vy, -8.0, 8.0, 8).astype(np.float32)
    qvyaw = quantize_uniform_np(gt_vyaw, -4.0, 4.0, 8).astype(np.float32)

    # 10-bit quantized joint angles
    ang_min = ANGLE_CENTER - ANGLE_SCALE
    ang_max = ANGLE_CENTER + ANGLE_SCALE
    qang = np.zeros_like(gt_ang)
    for k in range(NUM_ANGLES):
        qang[..., k] = quantize_uniform_np(gt_ang[..., k], float(ang_min[k]), float(ang_max[k]), 10)

    # World velocity at every tick (for linear DR)
    sin_q, cos_q = np.sin(qyaw), np.cos(qyaw)
    qvx_w = qvf * sin_q + qvl * cos_q
    qvz_w = qvf * cos_q - qvl * sin_q

    # Client rollout state
    x_sim = qx[:, 0].copy()
    z_sim = qz[:, 0].copy()
    y_sim = qy[:, 0].copy()
    yaw_sim = qyaw[:, 0].copy()
    vis_ex = np.zeros(B, dtype=np.float32)
    vis_ez = np.zeros(B, dtype=np.float32)
    vis_eyaw = np.zeros(B, dtype=np.float32)

    vx_c = qvx_w[:, 0].copy()
    vz_c = qvz_w[:, 0].copy()
    vf_c = qvf[:, 0].copy()
    vl_c = qvl[:, 0].copy()
    vy_c = qvy[:, 0].copy()
    vyaw_c = qvyaw[:, 0].copy()
    y_vis_c = qy[:, 0].copy()
    ang_c = qang[:, 0].copy()
    ang_tgt = qang[:, 0].copy()

    out_x = np.zeros((B, T), dtype=np.float32)
    out_z = np.zeros((B, T), dtype=np.float32)
    out_y = np.zeros((B, T), dtype=np.float32)
    out_yaw = np.zeros((B, T), dtype=np.float32)
    out_ang = np.zeros((B, T, NUM_ANGLES), dtype=np.float32)

    out_x[:, 0] = x_sim
    out_z[:, 0] = z_sim
    out_y[:, 0] = y_sim
    out_yaw[:, 0] = yaw_sim
    out_ang[:, 0] = ang_c

    for t in range(1, T):
        arr = pkt_mask[:, t]

        # Extrapolate root pose during packet drop
        yaw_pred = wrap_angle_np(yaw_sim + vyaw_c * DT)
        if curvilinear:
            sp, cp = np.sin(yaw_pred), np.cos(yaw_pred)
            x_pred = x_sim + (vf_c * sp + vl_c * cp) * DT
            z_pred = z_sim + (vf_c * cp - vl_c * sp) * DT
            # Ballistic gravity when airborne, otherwise hold ground pelvis height
            airborne = (y_sim > STAND_HEIGHT + 0.05) | (vy_c > 0.4)
            vy_next = np.where(airborne, vy_c - 9.81 * DT, 0.0)
            y_pred = np.where(airborne, np.maximum(STAND_HEIGHT - 0.15, y_sim + vy_next * DT), y_sim)
            vy_c = vy_next
        else:
            x_pred = x_sim + vx_c * DT
            z_pred = z_sim + vz_c * DT
            # Standard linear vertical hold/clamped linear (linear y shoots off fast so clamp reasonably)
            y_pred = np.clip(y_sim + vy_c * DT * 0.5, 0.40, 2.50)

        x_vis_pre = x_pred + vis_ex * err_decay
        z_vis_pre = z_pred + vis_ez * err_decay
        yaw_vis_pre = wrap_angle_np(yaw_pred + vis_eyaw * err_decay)

        ax, az, ay, ayaw = qx[:, t], qz[:, t], qy[:, t], qyaw[:, t]
        x_sim = np.where(arr, ax, x_pred)
        z_sim = np.where(arr, az, z_pred)
        y_sim = np.where(arr, ay, y_pred)
        yaw_sim = np.where(arr, ayaw, yaw_pred)

        # Identical smooth visual error decay as SLDC for 100% fair smoothness comparison
        new_ex = x_vis_pre - ax
        new_ez = z_vis_pre - az
        new_eyaw = wrap_angle_np(yaw_vis_pre - ayaw)
        err_mag = np.sqrt(new_ex * new_ex + new_ez * new_ez + 1e-8)
        bk = 0.72 * np.clip((err_mag - 0.04) / 0.25, 0.0, 1.0)
        yk = 0.72 * np.clip((np.abs(new_eyaw) - 0.08) / 0.35, 0.0, 1.0)
        vis_ex = np.where(arr, new_ex * bk, vis_ex * err_decay)
        vis_ez = np.where(arr, new_ez * bk, vis_ez * err_decay)
        vis_eyaw = np.where(arr, new_eyaw * yk, vis_eyaw * err_decay)

        # Update cached velocities & pose targets on arrival
        vx_c = np.where(arr, qvx_w[:, t], vx_c)
        vz_c = np.where(arr, qvz_w[:, t], vz_c)
        vf_c = np.where(arr, qvf[:, t], vf_c)
        vl_c = np.where(arr, qvl[:, t], vl_c)
        vy_c = np.where(arr, qvy[:, t], vy_c)
        vyaw_c = np.where(arr, qvyaw[:, t], vyaw_c)

        y_vis_c = y_vis_c + pose_blend * (y_sim - y_vis_c)
        ang_tgt = np.where(arr[:, None], qang[:, t], ang_tgt)
        ang_c = ang_c + pose_blend * (ang_tgt - ang_c)

        out_x[:, t] = x_sim + vis_ex
        out_z[:, t] = z_sim + vis_ez
        out_y[:, t] = y_vis_c
        out_yaw[:, t] = wrap_angle_np(yaw_sim + vis_eyaw)
        out_ang[:, t] = ang_c

    joints = forward_kinematics_np(out_x, out_z, out_y, out_yaw, out_ang)
    return {
        "root_x": out_x, "root_z": out_z, "root_y": out_y, "root_yaw": out_yaw,
        "angles": out_ang, "joints": joints,
    }


def compute_metrics(
    gt: Dict[str, np.ndarray],
    pred: Dict[str, np.ndarray],
    start_tick: int = 10,
) -> Dict[str, float]:
    """
    Compute comprehensive 3D motion reconstruction & perceptual smoothness metrics:
      - mpjpe_cm:      Mean Per-Joint Position Error across all 17 world 3D joints (cm)
      - p95_mpjpe_cm:  95th-percentile per-frame MPJPE (tail spike / worst-case error, cm)
      - root_err_cm:   Root horizontal XZ position error (cm)
      - pose_err_cm:   Root-aligned local 17-joint MPJPE (measures articulated limb accuracy, cm)
      - height_err_cm: Pelvis vertical height error (cm)
      - jerk_mps3:     Mean 3D joint jerk ||d^3 p / dt^3|| (m/s^3) - detects snapping/rubber-banding!
      - jerk_ratio:    Pred jerk / GT jerk (1.0 = natural motion smoothness; >>1.0 = severe snapping!)
      - vel_err_mps:   Mean 3D joint velocity error (m/s) - measures limb freezing/stuttering!
    """
    gj = gt["joints"][:, start_tick:]    # (B, T', 17, 3)
    pj = pred["joints"][:, start_tick:]

    # World 3D MPJPE (cm)
    joint_dist = np.linalg.norm(pj - gj, axis=-1) * 100.0  # (B, T', 17)
    frame_mpjpe = joint_dist.mean(axis=-1)                  # (B, T')
    mpjpe_cm = float(frame_mpjpe.mean())
    p95_mpjpe_cm = float(np.percentile(frame_mpjpe, 95))

    # Root XZ error (cm)
    dx = pred["root_x"][:, start_tick:] - gt["root_x"][:, start_tick:]
    dz = pred["root_z"][:, start_tick:] - gt["root_z"][:, start_tick:]
    root_err_cm = float((np.hypot(dx, dz) * 100.0).mean())

    # Height error (cm)
    height_err_cm = float((np.abs(pred["root_y"][:, start_tick:] - gt["root_y"][:, start_tick:]) * 100.0).mean())

    # Root-aligned local articulated pose MPJPE (cm) - subtracts root XZ only so height/limb errors remain
    gj_loc = gj.copy()
    pj_loc = pj.copy()
    gj_loc[..., 0] -= gt["root_x"][:, start_tick:, None]
    gj_loc[..., 2] -= gt["root_z"][:, start_tick:, None]
    pj_loc[..., 0] -= pred["root_x"][:, start_tick:, None]
    pj_loc[..., 2] -= pred["root_z"][:, start_tick:, None]
    pose_err_cm = float((np.linalg.norm(pj_loc - gj_loc, axis=-1) * 100.0).mean())

    # 3D Joint velocity & jerk (smoothness / rubber-banding metric)
    gv = np.diff(gj, axis=1) / DT
    pv = np.diff(pj, axis=1) / DT
    vel_err_mps = float(np.linalg.norm(pv - gv, axis=-1).mean())

    ga = np.diff(gv, axis=1) / DT
    pa = np.diff(pv, axis=1) / DT
    gjerk = np.diff(ga, axis=1) / DT
    pjerk = np.diff(pa, axis=1) / DT
    gt_jerk_val = float(np.linalg.norm(gjerk, axis=-1).mean())
    pred_jerk_val = float(np.linalg.norm(pjerk, axis=-1).mean())
    jerk_ratio = pred_jerk_val / max(gt_jerk_val, 1e-6)

    return {
        "mpjpe_cm": mpjpe_cm,
        "p95_mpjpe_cm": p95_mpjpe_cm,
        "root_err_cm": root_err_cm,
        "pose_err_cm": pose_err_cm,
        "height_err_cm": height_err_cm,
        "vel_err_mps": vel_err_mps,
        "jerk_mps3": pred_jerk_val,
        "gt_jerk_mps3": gt_jerk_val,
        "jerk_ratio": jerk_ratio,
    }


if __name__ == "__main__":
    from channel import generate_packet_mask
    from sim_world import generate_dataset

    ds = generate_dataset(32, 180, base_seed=900)
    mask30 = generate_packet_mask(32, 180, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, seed=7)

    for name, res in [
        ("Raw-ZOH (816B)", evaluate_raw_zoh(ds, mask30)),
        ("Linear-DR (36-69B)", evaluate_quantized_pose_dr(ds, mask30, curvilinear=False)),
        ("Curvilinear-DR (36-69B)", evaluate_quantized_pose_dr(ds, mask30, curvilinear=True)),
    ]:
        m = compute_metrics(ds, res)
        print(f"{name:24s} | MPJPE={m['mpjpe_cm']:5.1f}cm (p95={m['p95_mpjpe_cm']:5.1f}) "
              f"| Root={m['root_err_cm']:5.1f}cm | Pose={m['pose_err_cm']:4.1f}cm "
              f"| VelErr={m['vel_err_mps']:.2f}m/s | JerkRatio={m['jerk_ratio']:.2f}x")
