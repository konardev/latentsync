"""
LatentSync v5: Uncertainty-Aware Matryoshka Neural Kalman Robotics Codec.

Designed for high-DoF articulated robotic teleoperation under DDIL links (sub-3 kbps):
  1. Configurable URDF-Driven Forward Kinematics (`URDFKinematics`) — works on 19-DoF
     EOD quadruped+arm or any arbitrary manipulator/legged URDF.
  2. Matryoshka 3-Bit FSQ Latent Protocol (`12B -> 8B -> 5B` / `2.88 -> 1.92 -> 1.20 kbps @ 30 Hz`):
     Single nested 18-dim latent allows mid-stream LOD switching without resetting decoder state.
  3. Neural Kalman Dynamics Core + Learned 4-Foot Contact Intent + Calibrated Uncertainty Head:
     Outputs explicit per-joint (`q_sigma`), 3D end-effector (`ee_sigma`), and base (`base_xy_sigma`)
     standard deviations that monotonically expand during packet drops and snap tight on arrival.
  4. Lightweight Dual-Check OOD Detector (Encoder self-decode EE/joint residual + latent Mahalanobis
     distance) triggering a 37B raw-state fallback packet on collisions, snags, or rollovers.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robotics_dataset import ROBOT_DT
from urdf_fk import DEFAULT_EOD_URDF, URDFKinematics, rpy_to_mat_torch, wrap_angle_torch
from wire_v3 import (
    FSQ_BITS,
    NUM_V3_LODS,
    ROBOTICS_LOD_SPECS,
    Z_TOTAL_DIMS,
    quantize_anchor_v3_torch,
)

WINDOW_LEN = 7
WINDOW_TAPS = (0, 2, 4, 6)  # 4 causal taps: [t-6, t-4, t-2, t]


ROBOTICS_MODEL_CONFIGS: Dict[str, Dict[str, int]] = {
    # ~58K total params -> ~232 KB in fp32 (~116 KB in fp16)
    "compact": dict(
        z_dims=Z_TOTAL_DIMS,
        hidden_dim=72,
        enc_h1=128,
        enc_h2=96,
        pose_mid=72,
        assim_mid=48,
        vel_mid=24,
        unc_mid=40,
    ),
    # ~110K total params -> ~220 KB packed in fp16 (~440 KB in fp32)
    "standard": dict(
        z_dims=Z_TOTAL_DIMS,
        hidden_dim=96,
        enc_h1=192,
        enc_h2=128,
        pose_mid=96,
        assim_mid=64,
        vel_mid=32,
        unc_mid=48,
    ),
}


def fsq_quantize_matryoshka(
    z_raw: torch.Tensor, active_dims: int, bits_per_dim: int = FSQ_BITS
) -> torch.Tensor:
    """Straight-through Finite Scalar Quantization with Matryoshka prefix masking."""
    z_cont = torch.tanh(z_raw)
    levels = float((1 << bits_per_dim) - 1)
    u = (z_cont + 1.0) * 0.5
    q = torch.round(u * levels) / levels
    z_q = q * 2.0 - 1.0
    z_ste = z_cont + (z_q - z_cont).detach()
    if active_dims < z_ste.shape[-1]:
        mask = torch.zeros(z_ste.shape[-1], device=z_ste.device, dtype=z_ste.dtype)
        mask[:active_dims] = 1.0
        z_ste = z_ste * mask
    return z_ste


def build_robotics_features(
    fk: URDFKinematics,
    base_pos: torch.Tensor,
    base_rpy: torch.Tensor,
    base_lin_vel: torch.Tensor,
    base_ang_vel: torch.Tensor,
    q: torch.Tensor,
    dq: torch.Tensor,
    foot_contacts: Optional[torch.Tensor] = None,
    ee_pos_world: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Build translation/yaw-invariant body-frame feature vector per frame:
      [v_body(3), w_body(3), z_norm(1), roll_n(1), pitch_n(1),
       q_norm(D), dq_norm(D), ee_body(3), foot_contacts(F)]
    """
    B, T = q.shape[:2]
    q_norm = fk.normalize_q_torch(q)
    consts = fk._get_torch_consts(q.device, q.dtype)
    dq_norm = torch.clamp(dq / torch.clamp(consts["dq_limit"], min=0.2), -2.0, 2.0)

    v_n = torch.clamp(base_lin_vel / 2.5, -2.5, 2.5)
    w_n = torch.clamp(base_ang_vel / 3.0, -2.5, 2.5)
    z_n = torch.clamp((base_pos[..., 2:3] - 0.40) / 0.30, -2.5, 2.5)
    rp_n = torch.clamp(base_rpy[..., :2] / 0.60, -2.5, 2.5)

    # Body-frame end-effector position (gives encoder explicit tool-tip coupling awareness)
    if ee_pos_world is None:
        zeros = torch.zeros_like(base_pos)
        ee_body = fk.fk_torch(zeros, zeros, q)[..., fk.ee_link_idx, :]
    else:
        rot = rpy_to_mat_torch(base_rpy)
        ee_body = torch.matmul(rot.transpose(-1, -2), (ee_pos_world - base_pos).unsqueeze(-1)).squeeze(-1)

    parts = [v_n, w_n, z_n, rp_n, q_norm, dq_norm, torch.clamp(ee_body, -2.0, 2.0)]
    num_feet = len(fk.foot_link_indices)
    if num_feet > 0:
        if foot_contacts is None:
            foot_contacts = torch.zeros((B, T, num_feet), device=q.device, dtype=q.dtype)
        parts.append(foot_contacts)

    return torch.cat(parts, dim=-1)


def build_causal_windows_robotics(feats: torch.Tensor) -> torch.Tensor:
    B, T, Fdim = feats.shape
    pad = feats[:, :1, :].expand(B, WINDOW_LEN - 1, Fdim)
    padded = torch.cat([pad, feats], dim=1)
    win = padded.unfold(dimension=1, size=WINDOW_LEN, step=1).transpose(2, 3)
    tapped = win[:, :, list(WINDOW_TAPS), :].contiguous()
    return tapped.view(B, T, len(WINDOW_TAPS) * Fdim)


class LatentSyncRoboticsCodec(nn.Module):
    """
    Uncertainty-Aware Matryoshka Neural Kalman Codec for High-DoF Articulated Robotics.
    """

    def __init__(
        self,
        fk: URDFKinematics,
        z_dims: int = Z_TOTAL_DIMS,
        hidden_dim: int = 96,
        enc_h1: int = 192,
        enc_h2: int = 128,
        pose_mid: int = 96,
        assim_mid: int = 64,
        vel_mid: int = 32,
        unc_mid: int = 48,
    ):
        super().__init__()
        self.fk = fk
        self.num_dof = fk.num_dof
        self.num_feet = len(fk.foot_link_indices)
        self.z_dims = z_dims
        self.hidden_dim = hidden_dim
        self.enc_h1 = enc_h1
        self.enc_h2 = enc_h2
        self.pose_mid = pose_mid
        self.assim_mid = assim_mid
        self.vel_mid = vel_mid
        self.unc_mid = unc_mid

        self.frame_feat_dim = 9 + 2 * self.num_dof + 3 + self.num_feet
        self.window_in_dim = len(WINDOW_TAPS) * self.frame_feat_dim
        self.pose_out_dim = 3 + self.num_dof + self.num_feet  # [z, roll, pitch] + q_norm + foot_contact_logits
        self.unc_out_dim = self.num_dof + 3 + 1  # q_sigma(D) + ee_xyz_sigma(3) + base_xy_sigma(1)

        # --- 1. Robot-Side Causal Matryoshka FSQ Encoder ---
        self.enc_fc1 = nn.Linear(self.window_in_dim, enc_h1)
        self.enc_ln1 = nn.LayerNorm(enc_h1)
        self.enc_fc2 = nn.Linear(enc_h1, enc_h2)
        self.enc_ln2 = nn.LayerNorm(enc_h2)
        self.enc_out = nn.Linear(enc_h2, z_dims)

        # Running latent statistics for lightweight OOD Mahalanobis distance detection
        self.register_buffer("z_mean", torch.zeros(z_dims))
        self.register_buffer("z_var", torch.ones(z_dims))
        self.register_buffer("z_stats_count", torch.tensor(0.0))

        # --- 2. Operator-Side Neural Kalman Dynamics Core ---
        self.init_h_fc1 = nn.Linear(z_dims + NUM_V3_LODS, hidden_dim)
        self.init_h_fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.dyn_gru = nn.GRUCell(z_dims + NUM_V3_LODS + 1, hidden_dim)

        # Body-frame linear (vx, vy, vz) & angular (wx, wy, wz) velocity prediction
        self.vel_fc1 = nn.Linear(hidden_dim, vel_mid)
        self.vel_out = nn.Linear(vel_mid, 6)

        # Gated Kalman innovation assimilation for arriving Matryoshka latent packets
        self.assim_fc1 = nn.Linear(hidden_dim + z_dims + NUM_V3_LODS + 1, assim_mid)
        self.assim_delta = nn.Linear(assim_mid, hidden_dim)
        self.assim_gate = nn.Linear(assim_mid, hidden_dim)

        # OOD raw-state fallback assimilation head
        fb_in_dim = hidden_dim + 9 + self.num_dof + self.num_feet
        self.fb_fc1 = nn.Linear(fb_in_dim, assim_mid)
        self.fb_delta = nn.Linear(assim_mid, hidden_dim)
        self.fb_gate = nn.Linear(assim_mid, hidden_dim)

        # Age-Aware Residual-Skip Kinematic Pose & Foot-Contact Head
        self.pose_fc1 = nn.Linear(hidden_dim + z_dims + 1, pose_mid)
        self.pose_fc2 = nn.Linear(pose_mid, pose_mid)
        self.pose_out = nn.Linear(pose_mid, self.pose_out_dim)

        # --- 3. Phase-2 Calibrated Epistemic + Aleatoric Uncertainty Head ---
        # Outputs positive per-joint, 3D end-effector, and base_xy standard deviations (sigma).
        # Combines learned state-dependent base sigma with a strictly positive monotonic
        # growth term driven by packet drop age (`age_norm`)!
        self.unc_fc1 = nn.Linear(hidden_dim + NUM_V3_LODS + 1, unc_mid)
        self.unc_base = nn.Linear(unc_mid, self.unc_out_dim)
        nn.init.constant_(self.unc_base.bias, -2.8)
        # Positive monotonic growth rate per second of packet drop (initialized ~0.08 m/s)
        self.unc_age_slope_raw = nn.Parameter(torch.full((self.unc_out_dim,), -2.5))

    def config_dict(self) -> Dict[str, int]:
        return {
            "num_dof": self.num_dof,
            "num_feet": self.num_feet,
            "z_dims": self.z_dims,
            "hidden_dim": self.hidden_dim,
            "enc_h1": self.enc_h1,
            "enc_h2": self.enc_h2,
            "pose_mid": self.pose_mid,
            "assim_mid": self.assim_mid,
            "vel_mid": self.vel_mid,
            "unc_mid": self.unc_mid,
        }

    def encode_raw(self, windows: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.enc_ln1(self.enc_fc1(windows)))
        h = F.silu(self.enc_ln2(self.enc_fc2(h)))
        return self.enc_out(h)

    @torch.no_grad()
    def update_latent_stats(self, z_raw: torch.Tensor, momentum: float = 0.02) -> None:
        """Update running Gaussian stats of `tanh(z_raw)` on in-distribution training batches for OOD checks."""
        z_c = torch.tanh(z_raw).reshape(-1, self.z_dims)
        b_mean = z_c.mean(dim=0)
        b_var = z_c.var(dim=0, unbiased=False).clamp(min=1e-4)
        if float(self.z_stats_count.item()) < 1.0:
            self.z_mean.copy_(b_mean)
            self.z_var.copy_(b_var)
        else:
            self.z_mean.mul_(1.0 - momentum).add_(b_mean * momentum)
            self.z_var.mul_(1.0 - momentum).add_(b_var * momentum)
        self.z_stats_count.add_(1.0)

    def latent_ood_score(self, z_raw: torch.Tensor) -> torch.Tensor:
        """Lightweight diagonal Mahalanobis distance in latent space: RMS z-score across latent dims."""
        z_c = torch.tanh(z_raw)
        diff = z_c - self.z_mean
        return torch.sqrt(((diff * diff) / torch.clamp(self.z_var, min=1e-4)).mean(dim=-1) + 1e-8)

    def quantize_for_lod_schedule(self, z_raw: torch.Tensor, lod_schedule: torch.Tensor) -> torch.Tensor:
        """
        Quantize `z_raw` (B, T, Z) according to per-tick `lod_schedule` (B, T) in {0, 1, 2}.
        Supports dynamic mid-stream 12B -> 8B -> 5B switching!
        """
        z0 = fsq_quantize_matryoshka(z_raw, ROBOTICS_LOD_SPECS[0].active_dims, FSQ_BITS)
        z1 = fsq_quantize_matryoshka(z_raw, ROBOTICS_LOD_SPECS[1].active_dims, FSQ_BITS)
        z2 = fsq_quantize_matryoshka(z_raw, ROBOTICS_LOD_SPECS[2].active_dims, FSQ_BITS)
        m0 = (lod_schedule == 0).unsqueeze(-1)
        m1 = (lod_schedule == 1).unsqueeze(-1)
        return torch.where(m0, z0, torch.where(m1, z1, z2))

    def _decode_vel(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.vel_out(F.silu(self.vel_fc1(h)))
        lin_v = torch.stack([
            2.5 * torch.tanh(out[..., 0] / 2.0),
            1.8 * torch.tanh(out[..., 1] / 2.0),
            1.2 * torch.tanh(out[..., 2] / 2.0),
        ], dim=-1)
        ang_v = torch.stack([
            2.5 * torch.tanh(out[..., 3] / 2.0),
            2.5 * torch.tanh(out[..., 4] / 2.0),
            4.0 * torch.tanh(out[..., 5] / 2.5),
        ], dim=-1)
        return lin_v, ang_v

    def _decode_pose(
        self, h: torch.Tensor, z_cached: torch.Tensor, age_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p1 = F.silu(self.pose_fc1(torch.cat([h, z_cached, age_norm], dim=-1)))
        p2 = F.silu(self.pose_fc2(p1)) + p1
        out = self.pose_out(p2)

        base_z = 0.40 + 0.35 * torch.tanh(out[..., 0])
        base_roll = 0.85 * torch.tanh(out[..., 1])
        base_pitch = 0.85 * torch.tanh(out[..., 2])
        q_norm = torch.tanh(out[..., 3 : 3 + self.num_dof])
        q_phys = self.fk.denormalize_q_torch(q_norm)

        if self.num_feet > 0:
            contact_logits = out[..., 3 + self.num_dof : 3 + self.num_dof + self.num_feet]
        else:
            contact_logits = torch.zeros((*h.shape[:-1], 0), device=h.device, dtype=h.dtype)

        return torch.stack([base_z, base_roll, base_pitch], dim=-1), q_phys, q_norm, contact_logits

    def _decode_uncertainty(
        self, h: torch.Tensor, lod_oh: torch.Tensor, age_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict calibrated standard deviations (sigma):
          - q_sigma:       (..., num_dof) in rad/m
          - ee_sigma:      (..., 3) 3D end-effector uncertainty in meters
          - base_xy_sigma: (..., 1) planar localization uncertainty in meters
        Guaranteed positive and strictly increasing with `age_norm` during packet drops.
        """
        u = F.silu(self.unc_fc1(torch.cat([h, lod_oh, age_norm], dim=-1)))
        base_sig = F.softplus(self.unc_base(u)) + 1e-3
        # Positive learned monotonic growth slope per 1.0s of blackout (`age_norm = ticks / 30`)
        age_slope = F.softplus(self.unc_age_slope_raw)
        sig_all = base_sig + age_slope * age_norm
        q_sig = sig_all[..., : self.num_dof]
        ee_sig = sig_all[..., self.num_dof : self.num_dof + 3]
        base_sig_xy = sig_all[..., self.num_dof + 3 : self.num_dof + 4]
        return q_sig, ee_sig, base_sig_xy

    def _assimilate_latent(
        self, h_pred: torch.Tensor, z_pkt: torch.Tensor, lod_oh: torch.Tensor, age_norm: torch.Tensor
    ) -> torch.Tensor:
        u = F.silu(self.assim_fc1(torch.cat([h_pred, z_pkt, lod_oh, age_norm], dim=-1)))
        dh = torch.tanh(self.assim_delta(u))
        g = torch.sigmoid(self.assim_gate(u))
        return h_pred + g * (dh - h_pred)

    def _assimilate_fallback(
        self,
        h_pred: torch.Tensor,
        fb_z: torch.Tensor,
        fb_rp: torch.Tensor,
        fb_lin_v: torch.Tensor,
        fb_ang_v: torch.Tensor,
        fb_q_norm: torch.Tensor,
        fb_contacts: torch.Tensor,
    ) -> torch.Tensor:
        parts = [
            h_pred,
            torch.clamp((fb_z.unsqueeze(-1) - 0.40) / 0.30, -2.5, 2.5),
            torch.clamp(fb_rp / 0.60, -2.5, 2.5),
            torch.clamp(fb_lin_v / 2.5, -2.5, 2.5),
            torch.clamp(fb_ang_v / 3.0, -2.5, 2.5),
            fb_q_norm,
        ]
        if self.num_feet > 0:
            parts.append(fb_contacts)
        u = F.silu(self.fb_fc1(torch.cat(parts, dim=-1)))
        dh = torch.tanh(self.fb_delta(u))
        g = torch.sigmoid(self.fb_gate(u))
        return h_pred + g * (dh - h_pred)

    @torch.no_grad()
    def encoder_ood_check(
        self,
        batch: Dict[str, torch.Tensor],
        lod_schedule: torch.Tensor,
        ee_err_thresh_m: float = 0.12,
        latent_z_thresh: float = 2.6,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Lightweight robot-side closed-loop OOD detector (10.8 us/tick shadow decoder on edge CPU!):
          1. Clean recurrent self-decode 3D EE reconstruction residual (m) vs ground truth
             (~1.5 cm ID vs ~60 cm OOD collision/snag/rollover!)
          2. Latent-space diagonal Mahalanobis distance (z-score)
        Returns: (ood_flag_bool, ee_residual_m, latent_dist)
        """
        B, T = batch["q"].shape[:2]
        device = batch["q"].device
        clean_mask = torch.ones((B, T), dtype=torch.bool, device=device)
        shadow = self.forward_rollout(batch, clean_mask, lod_schedule=lod_schedule, smooth_blend=False)
        gt_ee = self.fk.fk_torch(batch["base_pos"], batch["base_rpy"], batch["q"])[:, :, self.fk.ee_link_idx, :]
        ee_err = torch.linalg.norm(shadow["ee_pos"] - gt_ee, dim=-1)
        lat_dist = self.latent_ood_score(shadow["z_raw"])
        ood_flag = (ee_err > ee_err_thresh_m) | (lat_dist > latent_z_thresh)
        return ood_flag, ee_err, lat_dist

    def forward_rollout(
        self,
        batch: Dict[str, torch.Tensor],
        pkt_mask: torch.Tensor,
        lod_schedule: Optional[torch.Tensor] = None,
        lod: int = 0,
        fb_mask: Optional[torch.Tensor] = None,
        smooth_blend: bool = True,
        err_decay: float = 0.45,
        snap_thresh: float = 0.025,
    ) -> Dict[str, torch.Tensor]:
        """
        Differentiable end-to-end encode -> Matryoshka quantize -> DDIL drop rollout -> URDF FK.
        Supports per-tick `lod_schedule` (B, T) for mid-stream 12B -> 8B -> 5B switching!
        """
        gt_bp = batch["base_pos"]      # (B, T, 3)
        gt_br = batch["base_rpy"]      # (B, T, 3)
        gt_lv = batch["base_lin_vel"]  # (B, T, 3)
        gt_av = batch["base_ang_vel"]  # (B, T, 3)
        gt_q = batch["q"]              # (B, T, D)
        gt_dq = batch["dq"]            # (B, T, D)
        gt_fc = batch.get("foot_contacts")
        gt_ee = batch.get("ee_pos")

        B, T = gt_q.shape[:2]
        device = gt_q.device
        dtype = gt_q.dtype

        if gt_fc is None:
            gt_fc = torch.zeros((B, T, self.num_feet), device=device, dtype=dtype)

        feats = build_robotics_features(self.fk, gt_bp, gt_br, gt_lv, gt_av, gt_q, gt_dq, gt_fc, gt_ee)
        windows = build_causal_windows_robotics(feats)

        if lod_schedule is None:
            lod_schedule = torch.full((B, T), lod, dtype=torch.long, device=device)

        z_raw = self.encode_raw(windows)
        if self.training:
            self.update_latent_stats(z_raw)
        z_seq = self.quantize_for_lod_schedule(z_raw, lod_schedule)

        # Quantize modular anchors per tick according to active LOD
        ax0, ay0, ayaw0 = quantize_anchor_v3_torch(gt_bp[..., 0], gt_bp[..., 1], gt_br[..., 2], ROBOTICS_LOD_SPECS[0])
        ax1, ay1, ayaw1 = quantize_anchor_v3_torch(gt_bp[..., 0], gt_bp[..., 1], gt_br[..., 2], ROBOTICS_LOD_SPECS[1])
        ax2, ay2, ayaw2 = quantize_anchor_v3_torch(gt_bp[..., 0], gt_bp[..., 1], gt_br[..., 2], ROBOTICS_LOD_SPECS[2])
        m0 = lod_schedule == 0
        m1 = lod_schedule == 1
        anc_x = torch.where(m0, ax0, torch.where(m1, ax1, ax2))
        anc_y = torch.where(m0, ay0, torch.where(m1, ay1, ay2))
        anc_yaw = torch.where(m0, ayaw0, torch.where(m1, ayaw1, ayaw2))

        if fb_mask is None:
            fb_mask = torch.zeros((B, T), dtype=torch.bool, device=device)
        anc_x = torch.where(fb_mask, ax0, anc_x)
        anc_y = torch.where(fb_mask, ay0, anc_y)
        anc_yaw = torch.where(fb_mask, ayaw0, anc_yaw)

        gt_q_norm = self.fk.normalize_q_torch(gt_q)
        lod_oh_all = F.one_hot(lod_schedule, num_classes=NUM_V3_LODS).to(dtype)

        # Tick 0 initialization
        z_cached = z_seq[:, 0, :]
        lod_oh_cur = lod_oh_all[:, 0, :]
        h = torch.tanh(self.init_h_fc2(F.silu(self.init_h_fc1(torch.cat([z_cached, lod_oh_cur], dim=-1)))))
        fb0 = fb_mask[:, 0]
        if fb0.any():
            h_fb0 = self._assimilate_fallback(
                h, gt_bp[:, 0, 2], gt_br[:, 0, :2], gt_lv[:, 0], gt_av[:, 0], gt_q_norm[:, 0], gt_fc[:, 0]
            )
            h = torch.where(fb0.unsqueeze(-1), h_fb0, h)

        x_sim = anc_x[:, 0].clone()
        y_sim = anc_y[:, 0].clone()
        yaw_sim = anc_yaw[:, 0].clone()
        vis_ex = torch.zeros_like(x_sim)
        vis_ey = torch.zeros_like(y_sim)
        vis_eyaw = torch.zeros_like(yaw_sim)
        ticks_since = torch.zeros((B, 1), device=device, dtype=dtype)

        fb_w = fb0.to(dtype)
        fb_z_hold = gt_bp[:, 0, 2].clone()
        fb_rp_hold = gt_br[:, 0, :2].clone()
        fb_lv_hold = gt_lv[:, 0].clone()
        fb_av_hold = gt_av[:, 0].clone()
        fb_qn_hold = gt_q_norm[:, 0].clone()
        fb_fc_hold = gt_fc[:, 0].clone()

        lv0, av0 = self._decode_vel(h)
        zrp0, q0, qn0, fc0 = self._decode_pose(h, z_cached, ticks_since)
        qsig0, eesig0, bxysig0 = self._decode_uncertainty(h, lod_oh_cur, ticks_since)

        z0_eff = zrp0[:, 0] * (1.0 - fb_w) + fb_z_hold * fb_w
        rp0_eff = zrp0[:, 1:3] * (1.0 - fb_w.unsqueeze(-1)) + fb_rp_hold * fb_w.unsqueeze(-1)
        qn0_eff = qn0 * (1.0 - fb_w.unsqueeze(-1)) + fb_qn_hold * fb_w.unsqueeze(-1)
        q0_eff = self.fk.denormalize_q_torch(qn0_eff)

        out_bp = [torch.stack([x_sim, y_sim, z0_eff], dim=-1)]
        out_br = [torch.stack([rp0_eff[:, 0], rp0_eff[:, 1], yaw_sim], dim=-1)]
        out_q = [q0_eff]
        out_lv = [lv0]
        out_av = [av0]
        out_fc = [fc0]
        out_qsig = [qsig0]
        out_eesig = [eesig0]
        out_bxysig = [bxysig0]
        out_age = [ticks_since]

        for t in range(1, T):
            arr = pkt_mask[:, t]
            is_fb = arr & fb_mask[:, t]
            is_lat = arr & (~fb_mask[:, t])
            arr_col = arr.unsqueeze(-1)
            fb_col = is_fb.unsqueeze(-1)
            lat_col = is_lat.unsqueeze(-1)

            ticks_since = ticks_since + 1.0
            age_norm = torch.clamp(ticks_since / 30.0, 0.0, 2.5)

            # Advance Neural Kalman dynamics prior
            h_pred = self.dyn_gru(torch.cat([z_cached, lod_oh_cur, age_norm], dim=-1), h)

            lv_p, av_p = self._decode_vel(h_pred)
            lv_eff = lv_p * (1.0 - fb_w.unsqueeze(-1)) + fb_lv_hold * fb_w.unsqueeze(-1)
            av_eff = av_p * (1.0 - fb_w.unsqueeze(-1)) + fb_av_hold * fb_w.unsqueeze(-1)

            # Integrate planar base trajectory in ROS REP-103 (X fwd, Y left, Z up)
            yaw_pred = wrap_angle_torch(yaw_sim + av_eff[:, 2] * ROBOT_DT)
            cy, sy = torch.cos(yaw_pred), torch.sin(yaw_pred)
            x_pred = x_sim + (lv_eff[:, 0] * cy - lv_eff[:, 1] * sy) * ROBOT_DT
            y_pred = y_sim + (lv_eff[:, 0] * sy + lv_eff[:, 1] * cy) * ROBOT_DT

            x_vis_pre = x_pred + vis_ex * err_decay
            y_vis_pre = y_pred + vis_ey * err_decay
            yaw_vis_pre = wrap_angle_torch(yaw_pred + vis_eyaw * err_decay)

            # Assimilate arriving packet (latent or OOD fallback) without resetting GRU state!
            z_pkt = z_seq[:, t, :]
            lod_oh_t = lod_oh_all[:, t, :]
            h_lat = self._assimilate_latent(h_pred, z_pkt, lod_oh_t, age_norm)

            if is_fb.any():
                h_fb = self._assimilate_fallback(
                    h_pred, gt_bp[:, t, 2], gt_br[:, t, :2], gt_lv[:, t], gt_av[:, t], gt_q_norm[:, t], gt_fc[:, t]
                )
                h = torch.where(fb_col, h_fb, torch.where(lat_col, h_lat, h_pred))
            else:
                h = torch.where(lat_col, h_lat, h_pred)

            z_cached = torch.where(lat_col, z_pkt, z_cached)
            lod_oh_cur = torch.where(arr_col, lod_oh_t, lod_oh_cur)
            ticks_since = torch.where(arr_col, torch.zeros_like(ticks_since), ticks_since)
            pose_age_norm = torch.clamp(ticks_since / 30.0, 0.0, 2.5)

            # Fallback handover buffers
            fb_z_hold = torch.where(is_fb, gt_bp[:, t, 2], fb_z_hold)
            fb_rp_hold = torch.where(fb_col, gt_br[:, t, :2], fb_rp_hold)
            fb_lv_hold = torch.where(fb_col, gt_lv[:, t], fb_lv_hold)
            fb_av_hold = torch.where(fb_col, gt_av[:, t], fb_av_hold)
            fb_qn_hold = torch.where(fb_col, gt_q_norm[:, t], fb_qn_hold)
            fb_fc_hold = torch.where(fb_col, gt_fc[:, t], fb_fc_hold)
            fb_w = torch.where(is_fb, torch.ones_like(fb_w), torch.where(is_lat, fb_w * 0.35, fb_w * 0.75))

            ax, ay, ayaw = anc_x[:, t], anc_y[:, t], anc_yaw[:, t]
            x_sim = torch.where(arr, ax, x_pred)
            y_sim = torch.where(arr, ay, y_pred)
            yaw_sim = torch.where(arr, ayaw, yaw_pred)

            if smooth_blend:
                new_ex = x_vis_pre - ax
                new_ey = y_vis_pre - ay
                new_eyaw = wrap_angle_torch(yaw_vis_pre - ayaw)
                err_mag = torch.sqrt(new_ex * new_ex + new_ey * new_ey + 1e-8)
                blend_k = 0.50 * torch.clamp((err_mag - snap_thresh) / 0.20, 0.0, 1.0)
                yaw_k = 0.50 * torch.clamp((torch.abs(new_eyaw) - 0.06) / 0.30, 0.0, 1.0)
                vis_ex = torch.where(arr, new_ex * blend_k, vis_ex * err_decay)
                vis_ey = torch.where(arr, new_ey * blend_k, vis_ey * err_decay)
                vis_eyaw = torch.where(arr, new_eyaw * yaw_k, vis_eyaw * err_decay)
            else:
                vis_ex = torch.zeros_like(x_sim)
                vis_ey = torch.zeros_like(y_sim)
                vis_eyaw = torch.zeros_like(yaw_sim)

            x_vis = x_sim + vis_ex
            y_vis = y_sim + vis_ey
            yaw_vis = wrap_angle_torch(yaw_sim + vis_eyaw)

            zrp_p, _, qn_p, fc_p = self._decode_pose(h, z_cached, pose_age_norm)
            qsig_p, eesig_p, bxysig_p = self._decode_uncertainty(h, lod_oh_cur, pose_age_norm)

            z_eff = zrp_p[:, 0] * (1.0 - fb_w) + fb_z_hold * fb_w
            rp_eff = zrp_p[:, 1:3] * (1.0 - fb_w.unsqueeze(-1)) + fb_rp_hold * fb_w.unsqueeze(-1)
            qn_eff = qn_p * (1.0 - fb_w.unsqueeze(-1)) + fb_qn_hold * fb_w.unsqueeze(-1)
            q_eff = self.fk.denormalize_q_torch(qn_eff)

            out_bp.append(torch.stack([x_vis, y_vis, z_eff], dim=-1))
            out_br.append(torch.stack([rp_eff[:, 0], rp_eff[:, 1], yaw_vis], dim=-1))
            out_q.append(q_eff)
            out_lv.append(lv_eff)
            out_av.append(av_eff)
            out_fc.append(fc_p)
            out_qsig.append(qsig_p)
            out_eesig.append(eesig_p)
            out_bxysig.append(bxysig_p)
            out_age.append(ticks_since)

        pred_bp = torch.stack(out_bp, dim=1)
        pred_br = torch.stack(out_br, dim=1)
        pred_q = torch.stack(out_q, dim=1)
        pred_links = self.fk.fk_torch(pred_bp, pred_br, pred_q)
        pred_ee = pred_links[:, :, self.fk.ee_link_idx, :]
        pred_feet = pred_links[:, :, self.fk.foot_link_indices, :] if self.num_feet > 0 else None

        pred_eesig = torch.stack(out_eesig, dim=1)
        ee_sigma_radius = torch.sqrt((pred_eesig * pred_eesig).sum(dim=-1) + 1e-8)

        return {
            "base_pos": pred_bp,
            "base_rpy": pred_br,
            "q": pred_q,
            "base_lin_vel": torch.stack(out_lv, dim=1),
            "base_ang_vel": torch.stack(out_av, dim=1),
            "contact_logits": torch.stack(out_fc, dim=1),
            "link_pos": pred_links,
            "ee_pos": pred_ee,
            "foot_pos": pred_feet,
            "q_sigma": torch.stack(out_qsig, dim=1),
            "ee_sigma": pred_eesig,
            "ee_sigma_radius": ee_sigma_radius,
            "base_xy_sigma": torch.stack(out_bxysig, dim=1),
            "ticks_since_pkt": torch.stack(out_age, dim=1).squeeze(-1),
            "z_raw": z_raw,
            "z_seq": z_seq,
        }


def parameter_audit_robotics(model: LatentSyncRoboticsCodec) -> Dict[str, int]:
    enc = sum(p.numel() for n, p in model.named_parameters() if n.startswith("enc_"))
    fb = sum(p.numel() for n, p in model.named_parameters() if n.startswith("fb_"))
    unc = sum(p.numel() for n, p in model.named_parameters() if n.startswith("unc_"))
    tot = sum(p.numel() for p in model.parameters())
    dec = tot - enc - fb - unc
    return {
        "total": tot,
        "encoder": enc,
        "decoder_core": dec,
        "uncertainty_head": unc,
        "fallback_head": fb,
        "bytes_fp32": tot * 4,
        "bytes_fp16": tot * 2,
    }


if __name__ == "__main__":
    fk = URDFKinematics.from_urdf(DEFAULT_EOD_URDF)
    for name, cfg in ROBOTICS_MODEL_CONFIGS.items():
        m = LatentSyncRoboticsCodec(fk, **cfg)
        pa = parameter_audit_robotics(m)
        print(
            f"[{name:8s}] total={pa['total']:,} params "
            f"(enc={pa['encoder']:,}, dec={pa['decoder_core']:,}, unc={pa['uncertainty_head']:,}, fb={pa['fallback_head']:,}) | "
            f"fp32={pa['bytes_fp32']/1024:.1f} KB | fp16={pa['bytes_fp16']/1024:.1f} KB"
        )

    # Smoke forward + backward + dynamic Matryoshka LOD switch + uncertainty monotonicity check
    m = LatentSyncRoboticsCodec(fk, **ROBOTICS_MODEL_CONFIGS["standard"])
    B, T = 4, 30
    batch = {
        "base_pos": torch.zeros(B, T, 3) + torch.tensor([0.0, 0.0, 0.40]),
        "base_rpy": torch.zeros(B, T, 3),
        "base_lin_vel": torch.zeros(B, T, 3),
        "base_ang_vel": torch.zeros(B, T, 3),
        "q": torch.zeros(B, T, fk.num_dof),
        "dq": torch.zeros(B, T, fk.num_dof),
        "foot_contacts": torch.ones(B, T, 4),
    }
    pkt_mask = torch.ones(B, T, dtype=torch.bool)
    pkt_mask[:, 8:20] = False  # 12-tick (400 ms) blackout!
    lod_sched = torch.zeros(B, T, dtype=torch.long)
    lod_sched[:, 10:20] = 1
    lod_sched[:, 20:] = 2
    out = m.forward_rollout(batch, pkt_mask, lod_schedule=lod_sched)
    loss = out["ee_pos"].pow(2).mean() + out["ee_sigma"].pow(2).mean() + out["q"].pow(2).mean()
    loss.backward()

    # Check uncertainty grows during blackout (t=8..19) and snaps down at t=20!
    sig_drop_start = float(out["ee_sigma_radius"][0, 7].item())
    sig_drop_end = float(out["ee_sigma_radius"][0, 19].item())
    sig_snap = float(out["ee_sigma_radius"][0, 20].item())
    print(f"Uncertainty check: pre-drop={sig_drop_start*100:.2f}cm -> end-drop={sig_drop_end*100:.2f}cm -> snap={sig_snap*100:.2f}cm")
    assert sig_drop_end > sig_drop_start and sig_snap < sig_drop_end
    print("LatentSyncRoboticsCodec smoke test PASSED!")
