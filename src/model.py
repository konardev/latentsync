"""
Semantic Latent Dynamics Codec (SLDC / LatentSync) & Stateless FSQ-AE Ablation.

Key architectural properties:
  1. Translation & Rotation Invariant Local-Frame Causal Encoder (W=8 ticks, zero lookahead)
  2. Finite Scalar Quantization (FSQ) with Progressive Matryoshka LODs:
       - LOD-0 (Hero): 38b anchor + 14x4b FSQ + 2b hdr = 96 bits = 12 bytes/pkt
       - LOD-1 (Mid):  34b anchor + 10x3b FSQ          = 64 bits =  8 bytes/pkt
       - LOD-2 (Far):  28b anchor +  4x3b FSQ          = 40 bits =  5 bytes/pkt
  3. Compact Client Recurrent Neural Dynamics Core (GRUCell + Gated Latent Assimilator
     + Bounded Kinematic Pose Synthesizer + Differentiable 17-Joint 3D FK)
  4. Smooth Visual Error Blending on packet arrival (eliminates rubber-band snapping)
  5. Pure linear/SiLU/tanh/GRU ops -> direct 1:1 weight export for 60 FPS JS inference
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from channel import ANCHOR_LOD0, ANCHOR_LOD1, ANCHOR_LOD2, AnchorSpec, quantize_anchor_torch
from sim_world import (
    ANGLE_CENTER,
    ANGLE_SCALE,
    DT,
    NUM_ANGLES,
    STAND_HEIGHT,
    forward_kinematics_torch,
    wrap_angle_torch,
)

WINDOW_SIZE = 8
FRAME_FEAT_DIM = 28
LATENT_DIM = 14


@dataclass(frozen=True)
class LODConfig:
    lod_id: int
    name: str
    active_dims: int
    bits_per_dim: int
    anchor_spec: AnchorSpec
    header_bits: int

    @property
    def levels(self) -> int:
        return 1 << self.bits_per_dim

    @property
    def latent_bits(self) -> int:
        return self.active_dims * self.bits_per_dim

    @property
    def total_bits(self) -> int:
        return self.anchor_spec.total_bits + self.latent_bits + self.header_bits

    @property
    def total_bytes(self) -> float:
        return self.total_bits / 8.0


LOD_CONFIGS = {
    0: LODConfig(0, "LOD0-Hero", active_dims=14, bits_per_dim=4, anchor_spec=ANCHOR_LOD0, header_bits=2),  # 96b = 12B
    1: LODConfig(1, "LOD1-Mid",  active_dims=10, bits_per_dim=3, anchor_spec=ANCHOR_LOD1, header_bits=0),  # 64b =  8B
    2: LODConfig(2, "LOD2-Far",  active_dims=4,  bits_per_dim=3, anchor_spec=ANCHOR_LOD2, header_bits=0),  # 40b =  5B
}


def build_local_frame_features(
    v_fwd: torch.Tensor,
    v_lat: torch.Tensor,
    v_yaw: torch.Tensor,
    root_y: torch.Tensor,
    angles: torch.Tensor,
) -> torch.Tensor:
    """
    Build translation- and rotation-invariant per-tick local kinematic features.
    Inputs:
      v_fwd, v_lat, v_yaw, root_y: (B, T)
      angles: (B, T, 20)
    Returns:
      feats: (B, T, 28)
    """
    B, T = v_fwd.shape
    device = v_fwd.device
    ang_c = torch.as_tensor(ANGLE_CENTER, device=device, dtype=angles.dtype)
    ang_s = torch.as_tensor(ANGLE_SCALE, device=device, dtype=angles.dtype)

    norm_ang = (angles - ang_c) / ang_s

    # Causal finite differences (frame 0 has 0 derivative)
    dv_fwd = torch.zeros_like(v_fwd)
    dv_fwd[:, 1:] = (v_fwd[:, 1:] - v_fwd[:, :-1]) / DT
    dv_yaw = torch.zeros_like(v_yaw)
    dv_yaw[:, 1:] = (v_yaw[:, 1:] - v_yaw[:, :-1]) / DT
    dy_root = torch.zeros_like(root_y)
    dy_root[:, 1:] = (root_y[:, 1:] - root_y[:, :-1]) / DT

    ang_vel_energy = torch.zeros_like(v_fwd)
    ang_vel_energy[:, 1:] = torch.mean(torch.abs(angles[:, 1:] - angles[:, :-1]), dim=-1) / DT

    scalars = torch.stack([
        torch.clamp(v_fwd / 6.0, -2.0, 2.0),
        torch.clamp(v_lat / 6.0, -2.0, 2.0),
        torch.clamp(v_yaw / 2.5, -2.5, 2.5),
        torch.clamp(dv_fwd / 12.0, -2.5, 2.5),
        torch.clamp(dv_yaw / 6.0, -2.5, 2.5),
        torch.clamp((root_y - STAND_HEIGHT) / 1.0, -1.5, 2.5),
        torch.clamp(dy_root / 4.5, -2.5, 2.5),
        torch.clamp(ang_vel_energy / 4.0, 0.0, 3.0),
    ], dim=-1)  # (B, T, 8)

    return torch.cat([scalars, norm_ang], dim=-1)  # (B, T, 28)


def build_causal_windows(feats: torch.Tensor, window_size: int = WINDOW_SIZE) -> torch.Tensor:
    """
    Assemble causal history windows [t - W + 1 .. t] for every tick t (zero lookahead!).
    Pads t < 0 by repeating frame 0.
    feats: (B, T, F) -> returns (B, T, W * F)
    """
    B, T, F_dim = feats.shape
    pad = feats[:, :1, :].expand(B, window_size - 1, F_dim)
    padded = torch.cat([pad, feats], dim=1)  # (B, T + W - 1, F)
    # Unfold along time dim: (B, T, F, W) -> transpose to (B, T, W, F) -> flatten
    win = padded.unfold(dimension=1, size=window_size, step=1)
    win = win.transpose(2, 3).contiguous().view(B, T, window_size * F_dim)
    return win


def fsq_quantize(z_raw: torch.Tensor, active_dims: int, bits_per_dim: int) -> torch.Tensor:
    """
    Finite Scalar Quantization (Mentzer et al. 2024) with Straight-Through Estimator
    and Matryoshka dimension masking for hierarchical LODs.
    """
    z_cont = torch.tanh(z_raw)
    levels = float((1 << bits_per_dim) - 1)
    # Map [-1, 1] -> [0, levels] -> round -> [-1, 1]
    u = (z_cont + 1.0) * 0.5
    q = torch.round(u * levels) / levels
    z_q = q * 2.0 - 1.0
    # Straight-through gradient estimator
    z_ste = z_cont + (z_q - z_cont).detach()

    if active_dims < z_ste.shape[-1]:
        mask = torch.zeros(z_ste.shape[-1], device=z_ste.device, dtype=z_ste.dtype)
        mask[:active_dims] = 1.0
        z_ste = z_ste * mask
    return z_ste


class SemanticLatentDynamicsCodec(nn.Module):
    """
    SLDC / LatentSync: Causal Semantic Encoder + FSQ Quantizer +
    Lightweight Recurrent Neural Dynamics Client Decoder.
    """

    def __init__(
        self,
        window_size: int = WINDOW_SIZE,
        feat_dim: int = FRAME_FEAT_DIM,
        latent_dim: int = LATENT_DIM,
        hidden_dim: int = 96,
    ):
        super().__init__()
        self.window_size = window_size
        self.feat_dim = feat_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.register_buffer("angle_center", torch.tensor(ANGLE_CENTER, dtype=torch.float32))
        self.register_buffer("angle_scale", torch.tensor(ANGLE_SCALE, dtype=torch.float32))

        # --- Server-Side Causal Semantic Encoder ---
        in_dim = window_size * feat_dim  # 8 * 28 = 224
        self.enc_fc1 = nn.Linear(in_dim, 192)
        self.enc_ln1 = nn.LayerNorm(192)
        self.enc_fc2 = nn.Linear(192, 128)
        self.enc_ln2 = nn.LayerNorm(128)
        self.enc_out = nn.Linear(128, latent_dim)

        # --- Client-Side Neural Dynamics Decoder (ultra-lightweight for 1000+ entities!) ---
        # Initial hidden state from first semantic packet (z_q + lod_onehot[3])
        self.init_h_fc1 = nn.Linear(latent_dim + 3, hidden_dim)
        self.init_h_fc2 = nn.Linear(hidden_dim, hidden_dim)

        # Gated Kalman-like Assimilator when a new packet arrives:
        # inputs: [h (H), z_q (14), lod_onehot (3), age (1)] -> delta_h (H) & gate (H)
        assim_in = hidden_dim + latent_dim + 4
        self.assim_fc1 = nn.Linear(assim_in, hidden_dim)
        self.assim_delta = nn.Linear(hidden_dim, hidden_dim)
        self.assim_gate = nn.Linear(hidden_dim, hidden_dim)

        # Autonomous Recurrent Dynamics Step (Predict / Prior — runs every tick identically on shadow & client):
        # inputs: [z_cached (14), lod_onehot (3), age (1)] = 18 dims
        dyn_in = latent_dim + 4
        self.dyn_gru = nn.GRUCell(dyn_in, hidden_dim)

        # Prior Local Velocity Head (from h_pred -> v_fwd, v_lat, v_yaw for zero-lag integration)
        self.vel_fc1 = nn.Linear(hidden_dim, 48)
        self.vel_out = nn.Linear(48, 3)

        # Posterior Articulated Pose Synthesizer (from h -> y_root_delta + 20 joint angles)
        self.pose_fc1 = nn.Linear(hidden_dim, 96)
        self.pose_out = nn.Linear(96, 1 + NUM_ANGLES)

    def encode_sequence(self, windows: torch.Tensor, lod: int = 0) -> torch.Tensor:
        """
        Encode causal feature windows (B, T, W*F) -> quantized semantic latents (B, T, 14).
        """
        cfg = LOD_CONFIGS[lod]
        h = F.silu(self.enc_ln1(self.enc_fc1(windows)))
        h = F.silu(self.enc_ln2(self.enc_fc2(h)))
        z_raw = self.enc_out(h)
        return fsq_quantize(z_raw, cfg.active_dims, cfg.bits_per_dim)

    def _decode_vel(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = F.silu(self.vel_fc1(h))
        out = self.vel_out(u)
        v_fwd = 7.5 * torch.tanh(out[..., 0] / 4.0)
        v_lat = 6.0 * torch.tanh(out[..., 1] / 4.0)
        v_yaw = 3.2 * torch.tanh(out[..., 2] / 2.0)
        return v_fwd, v_lat, v_yaw

    def _decode_pose(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p = F.silu(self.pose_fc1(h))
        out = self.pose_out(p)
        y_root = STAND_HEIGHT + 1.65 * torch.tanh(out[..., 0])
        angles = self.angle_center + self.angle_scale * torch.tanh(out[..., 1:])
        return y_root, angles

    def _assimilate(
        self,
        h: torch.Tensor,
        z_pkt: torch.Tensor,
        lod_oh: torch.Tensor,
        age: torch.Tensor,
    ) -> torch.Tensor:
        inp = torch.cat([h, z_pkt, lod_oh, age], dim=-1)
        u = F.silu(self.assim_fc1(inp))
        dh = torch.tanh(self.assim_delta(u))
        g = torch.sigmoid(self.assim_gate(u))
        return h + g * (dh - h)

    def decode_rollout(
        self,
        z_seq: torch.Tensor,
        gt_x: torch.Tensor,
        gt_z: torch.Tensor,
        gt_yaw: torch.Tensor,
        pkt_mask: torch.Tensor,
        lod: int = 0,
        smooth_blend: bool = True,
        err_decay: float = 0.62,
        snap_thresh: float = 0.04,
    ) -> Dict[str, torch.Tensor]:
        """
        Run client-side Neural Kalman Dynamics decoding over T ticks with arbitrary packet loss.
        Exact Predict (prior) -> Update (posterior) separation.
        """
        B, T, _ = z_seq.shape
        device = z_seq.device
        dtype = z_seq.dtype
        cfg = LOD_CONFIGS[lod]

        # Bit-exact quantized anchors (client ONLY ever sees these when pkt_mask[:, t] is True!)
        anc_x, anc_z, anc_yaw = quantize_anchor_torch(gt_x, gt_z, gt_yaw, cfg.anchor_spec)

        lod_oh = torch.zeros((B, 3), device=device, dtype=dtype)
        lod_oh[:, lod] = 1.0

        # Tick 0: spawn handshake
        z_cached = z_seq[:, 0, :]
        h = torch.tanh(self.init_h_fc2(F.silu(self.init_h_fc1(torch.cat([z_cached, lod_oh], dim=-1)))))
        x_sim = anc_x[:, 0].clone()
        z_sim = anc_z[:, 0].clone()
        yaw_sim = anc_yaw[:, 0].clone()
        vis_ex = torch.zeros_like(x_sim)
        vis_ez = torch.zeros_like(z_sim)
        vis_eyaw = torch.zeros_like(yaw_sim)
        ticks_since = torch.zeros((B, 1), device=device, dtype=dtype)

        vf0, vl0, vyaw0 = self._decode_vel(h)
        y0, ang0 = self._decode_pose(h)
        out_x, out_z, out_y, out_yaw, out_ang = [x_sim], [z_sim], [y0], [yaw_sim], [ang0]
        out_vf, out_vl, out_vyaw = [vf0], [vl0], [vyaw0]

        for t in range(1, T):
            arrived = pkt_mask[:, t].to(dtype)  # (B,)
            arr_col = arrived.unsqueeze(-1)     # (B, 1)

            # --- 1. PREDICT (Prior) ---
            ticks_since = ticks_since + 1.0
            age_norm = torch.clamp(ticks_since / 30.0, 0.0, 2.0)
            dyn_in = torch.cat([z_cached, lod_oh, age_norm], dim=-1)
            h_pred = self.dyn_gru(dyn_in, h)

            vf, vl, vyaw = self._decode_vel(h_pred)
            yaw_pred = wrap_angle_torch(yaw_sim + vyaw * DT)
            sin_y = torch.sin(yaw_pred)
            cos_y = torch.cos(yaw_pred)
            x_pred = x_sim + (vf * sin_y + vl * cos_y) * DT
            z_pred = z_sim + (vf * cos_y - vl * sin_y) * DT

            # Visual pose before arrival update (for smooth blending)
            x_vis_pre = x_pred + vis_ex * err_decay
            z_vis_pre = z_pred + vis_ez * err_decay
            yaw_vis_pre = wrap_angle_torch(yaw_pred + vis_eyaw * err_decay)

            # --- 2. UPDATE (Posterior, only when packet arrived) ---
            z_pkt = z_seq[:, t, :]
            h_assim = self._assimilate(h_pred, z_pkt, lod_oh, age_norm)
            h = torch.where(arr_col > 0.5, h_assim, h_pred)
            z_cached = torch.where(arr_col > 0.5, z_pkt, z_cached)
            ticks_since = torch.where(arr_col > 0.5, torch.zeros_like(ticks_since), ticks_since)

            ax, az, ayaw = anc_x[:, t], anc_z[:, t], anc_yaw[:, t]
            x_sim = torch.where(arrived > 0.5, ax, x_pred)
            z_sim = torch.where(arrived > 0.5, az, z_pred)
            yaw_sim = torch.where(arrived > 0.5, ayaw, yaw_pred)

            if smooth_blend:
                new_ex = x_vis_pre - ax
                new_ez = z_vis_pre - az
                new_eyaw = wrap_angle_torch(yaw_vis_pre - ayaw)
                err_mag = torch.sqrt(new_ex * new_ex + new_ez * new_ez + 1e-8)
                blend_k = 0.72 * torch.clamp((err_mag - snap_thresh) / 0.25, 0.0, 1.0)
                yaw_k = 0.72 * torch.clamp((torch.abs(new_eyaw) - 0.08) / 0.35, 0.0, 1.0)
                vis_ex = torch.where(arrived > 0.5, new_ex * blend_k, vis_ex * err_decay)
                vis_ez = torch.where(arrived > 0.5, new_ez * blend_k, vis_ez * err_decay)
                vis_eyaw = torch.where(arrived > 0.5, new_eyaw * yaw_k, vis_eyaw * err_decay)
            else:
                vis_ex = torch.zeros_like(x_sim)
                vis_ez = torch.zeros_like(z_sim)
                vis_eyaw = torch.zeros_like(yaw_sim)

            x_vis = x_sim + vis_ex
            z_vis = z_sim + vis_ez
            yaw_vis = wrap_angle_torch(yaw_sim + vis_eyaw)

            # --- 3. POSE SYNTHESIS ---
            y_root, angles = self._decode_pose(h)

            out_x.append(x_vis)
            out_z.append(z_vis)
            out_y.append(y_root)
            out_yaw.append(yaw_vis)
            out_ang.append(angles)
            out_vf.append(vf)
            out_vl.append(vl)
            out_vyaw.append(vyaw)

        pred_x = torch.stack(out_x, dim=1)
        pred_z = torch.stack(out_z, dim=1)
        pred_y = torch.stack(out_y, dim=1)
        pred_yaw = torch.stack(out_yaw, dim=1)
        pred_ang = torch.stack(out_ang, dim=1)
        pred_joints = forward_kinematics_torch(pred_x, pred_z, pred_y, pred_yaw, pred_ang)

        return {
            "root_x": pred_x,
            "root_z": pred_z,
            "root_y": pred_y,
            "root_yaw": pred_yaw,
            "angles": pred_ang,
            "joints": pred_joints,
            "v_fwd": torch.stack(out_vf, dim=1),
            "v_lat": torch.stack(out_vl, dim=1),
            "v_yaw": torch.stack(out_vyaw, dim=1),
        }

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        pkt_mask: torch.Tensor,
        lod: int = 0,
        smooth_blend: bool = True,
    ) -> Dict[str, torch.Tensor]:
        feats = build_local_frame_features(
            batch["v_fwd"], batch["v_lat"], batch["v_yaw"], batch["root_y"], batch["angles"]
        )
        windows = build_causal_windows(feats, self.window_size)
        z_seq = self.encode_sequence(windows, lod=lod)
        res = self.decode_rollout(
            z_seq,
            batch["root_x"],
            batch["root_z"],
            batch["root_yaw"],
            pkt_mask=pkt_mask,
            lod=lod,
            smooth_blend=smooth_blend,
        )
        res["z_seq"] = z_seq
        return res

    def forward_mixed_lods(
        self,
        batch: Dict[str, torch.Tensor],
        pkt_mask: torch.Tensor,
        lod_ids: torch.Tensor,
        smooth_blend: bool = True,
        err_decay: float = 0.62,
        snap_thresh: float = 0.04,
    ) -> Dict[str, torch.Tensor]:
        """
        Single-pass batched Multi-LOD forward for fast Matryoshka GPU training.
        lod_ids: (B,) int64 tensor with values in {0, 1, 2}.
        Produces exact bit-equivalent quantization & anchor specs per sample in 1 rollout loop.
        """
        feats = build_local_frame_features(
            batch["v_fwd"], batch["v_lat"], batch["v_yaw"], batch["root_y"], batch["angles"]
        )
        windows = build_causal_windows(feats, self.window_size)
        h_e = F.silu(self.enc_ln1(self.enc_fc1(windows)))
        h_e = F.silu(self.enc_ln2(self.enc_fc2(h_e)))
        z_raw = self.enc_out(h_e)  # (B, T, 14)

        B, T, _ = z_raw.shape
        device = z_raw.device
        dtype = z_raw.dtype

        z0 = fsq_quantize(z_raw, 14, 4)
        z1 = fsq_quantize(z_raw, 10, 3)
        z2 = fsq_quantize(z_raw, 4, 3)
        m0 = (lod_ids == 0).view(B, 1, 1)
        m1 = (lod_ids == 1).view(B, 1, 1)
        z_seq = torch.where(m0, z0, torch.where(m1, z1, z2))

        ax0, az0, ay0 = quantize_anchor_torch(batch["root_x"], batch["root_z"], batch["root_yaw"], LOD_CONFIGS[0].anchor_spec)
        ax1, az1, ay1 = quantize_anchor_torch(batch["root_x"], batch["root_z"], batch["root_yaw"], LOD_CONFIGS[1].anchor_spec)
        ax2, az2, ay2 = quantize_anchor_torch(batch["root_x"], batch["root_z"], batch["root_yaw"], LOD_CONFIGS[2].anchor_spec)
        s0 = (lod_ids == 0).view(B, 1)
        s1 = (lod_ids == 1).view(B, 1)
        anc_x = torch.where(s0, ax0, torch.where(s1, ax1, ax2))
        anc_z = torch.where(s0, az0, torch.where(s1, az1, az2))
        anc_yaw = torch.where(s0, ay0, torch.where(s1, ay1, ay2))

        lod_oh = F.one_hot(lod_ids, num_classes=3).to(dtype)

        z_cached = z_seq[:, 0, :]
        h = torch.tanh(self.init_h_fc2(F.silu(self.init_h_fc1(torch.cat([z_cached, lod_oh], dim=-1)))))
        x_sim = anc_x[:, 0].clone()
        z_sim = anc_z[:, 0].clone()
        yaw_sim = anc_yaw[:, 0].clone()
        vis_ex = torch.zeros_like(x_sim)
        vis_ez = torch.zeros_like(z_sim)
        vis_eyaw = torch.zeros_like(yaw_sim)
        ticks_since = torch.zeros((B, 1), device=device, dtype=dtype)

        vf0, vl0, vyaw0 = self._decode_vel(h)
        y0, ang0 = self._decode_pose(h)
        out_x, out_z, out_y, out_yaw, out_ang = [x_sim], [z_sim], [y0], [yaw_sim], [ang0]
        out_vf, out_vl, out_vyaw = [vf0], [vl0], [vyaw0]

        for t in range(1, T):
            arr = pkt_mask[:, t]
            arr_col = arr.unsqueeze(-1)

            ticks_since = ticks_since + 1.0
            age_norm = torch.clamp(ticks_since / 30.0, 0.0, 2.0)
            h_pred = self.dyn_gru(torch.cat([z_cached, lod_oh, age_norm], dim=-1), h)

            vf, vl, vyaw = self._decode_vel(h_pred)
            yaw_pred = wrap_angle_torch(yaw_sim + vyaw * DT)
            sin_y, cos_y = torch.sin(yaw_pred), torch.cos(yaw_pred)
            x_pred = x_sim + (vf * sin_y + vl * cos_y) * DT
            z_pred = z_sim + (vf * cos_y - vl * sin_y) * DT

            x_vis_pre = x_pred + vis_ex * err_decay
            z_vis_pre = z_pred + vis_ez * err_decay
            yaw_vis_pre = wrap_angle_torch(yaw_pred + vis_eyaw * err_decay)

            z_pkt = z_seq[:, t, :]
            h_assim = self._assimilate(h_pred, z_pkt, lod_oh, age_norm)
            h = torch.where(arr_col, h_assim, h_pred)
            z_cached = torch.where(arr_col, z_pkt, z_cached)
            ticks_since = torch.where(arr_col, torch.zeros_like(ticks_since), ticks_since)

            ax, az, ayaw = anc_x[:, t], anc_z[:, t], anc_yaw[:, t]
            x_sim = torch.where(arr, ax, x_pred)
            z_sim = torch.where(arr, az, z_pred)
            yaw_sim = torch.where(arr, ayaw, yaw_pred)

            if smooth_blend:
                new_ex = x_vis_pre - ax
                new_ez = z_vis_pre - az
                new_eyaw = wrap_angle_torch(yaw_vis_pre - ayaw)
                err_mag = torch.sqrt(new_ex * new_ex + new_ez * new_ez + 1e-8)
                blend_k = 0.72 * torch.clamp((err_mag - snap_thresh) / 0.25, 0.0, 1.0)
                yaw_k = 0.72 * torch.clamp((torch.abs(new_eyaw) - 0.08) / 0.35, 0.0, 1.0)
                vis_ex = torch.where(arr, new_ex * blend_k, vis_ex * err_decay)
                vis_ez = torch.where(arr, new_ez * blend_k, vis_ez * err_decay)
                vis_eyaw = torch.where(arr, new_eyaw * yaw_k, vis_eyaw * err_decay)

            y_root, angles = self._decode_pose(h)
            out_x.append(x_sim + vis_ex)
            out_z.append(z_sim + vis_ez)
            out_y.append(y_root)
            out_yaw.append(wrap_angle_torch(yaw_sim + vis_eyaw))
            out_ang.append(angles)
            out_vf.append(vf)
            out_vl.append(vl)
            out_vyaw.append(vyaw)

        px = torch.stack(out_x, dim=1)
        pz = torch.stack(out_z, dim=1)
        py = torch.stack(out_y, dim=1)
        pyaw = torch.stack(out_yaw, dim=1)
        pang = torch.stack(out_ang, dim=1)
        return {
            "root_x": px, "root_z": pz, "root_y": py, "root_yaw": pyaw, "angles": pang,
            "joints": forward_kinematics_torch(px, pz, py, pyaw, pang),
            "v_fwd": torch.stack(out_vf, dim=1),
            "v_lat": torch.stack(out_vl, dim=1),
            "v_yaw": torch.stack(out_vyaw, dim=1),
            "z_seq": z_seq,
        }


class StatelessFSQCodec(nn.Module):
    """
    Ablation Baseline: Stateless per-frame Neural FSQ Autoencoder (same 12 B/pkt budget as SLDC-LOD0!)
    Compresses single-frame pose + root velocity into 14x4b FSQ, but has NO causal intent window
    and NO recurrent neural dynamics rollout (uses standard linear root DR + pose hold on drops).
    """

    def __init__(self, feat_dim: int = FRAME_FEAT_DIM, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.register_buffer("angle_center", torch.tensor(ANGLE_CENTER, dtype=torch.float32))
        self.register_buffer("angle_scale", torch.tensor(ANGLE_SCALE, dtype=torch.float32))

        self.enc = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, latent_dim),
        )
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 4 + NUM_ANGLES),
        )

    def decode_frame(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.dec(z)
        v_fwd = 7.5 * torch.tanh(out[..., 0] / 4.0)
        v_lat = 6.0 * torch.tanh(out[..., 1] / 4.0)
        v_yaw = 3.2 * torch.tanh(out[..., 2] / 2.0)
        y_root = STAND_HEIGHT + 1.65 * torch.tanh(out[..., 3])
        angles = self.angle_center + self.angle_scale * torch.tanh(out[..., 4:])
        return v_fwd, v_lat, v_yaw, y_root, angles

    def forward_single_frame_train(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Standard per-frame autoencoding forward pass for training."""
        feats = build_local_frame_features(
            batch["v_fwd"], batch["v_lat"], batch["v_yaw"], batch["root_y"], batch["angles"]
        )
        z_q = fsq_quantize(self.enc(feats), active_dims=14, bits_per_dim=4)
        vf, vl, vyaw, y_root, angles = self.decode_frame(z_q)
        joints = forward_kinematics_torch(
            batch["root_x"], batch["root_z"], y_root, batch["root_yaw"], angles
        )
        return {
            "v_fwd": vf, "v_lat": vl, "v_yaw": vyaw,
            "root_y": y_root, "angles": angles, "joints": joints, "z_seq": z_q,
        }

    @torch.no_grad()
    def evaluate_rollout(
        self,
        batch: Dict[str, torch.Tensor],
        pkt_mask: torch.Tensor,
        lod: int = 0,
        err_decay: float = 0.62,
    ) -> Dict[str, torch.Tensor]:
        """Client decoding under packet loss: linear root DR using last decoded velocity + pose hold."""
        feats = build_local_frame_features(
            batch["v_fwd"], batch["v_lat"], batch["v_yaw"], batch["root_y"], batch["angles"]
        )
        cfg = LOD_CONFIGS[lod]
        z_seq = fsq_quantize(self.enc(feats), cfg.active_dims, cfg.bits_per_dim)
        vf_all, vl_all, vyaw_all, y_all, ang_all = self.decode_frame(z_seq)
        anc_x, anc_z, anc_yaw = quantize_anchor_torch(
            batch["root_x"], batch["root_z"], batch["root_yaw"], cfg.anchor_spec
        )

        B, T = anc_x.shape
        x_sim = anc_x[:, 0].clone()
        z_sim = anc_z[:, 0].clone()
        yaw_sim = anc_yaw[:, 0].clone()
        vis_ex = torch.zeros_like(x_sim)
        vis_ez = torch.zeros_like(z_sim)
        vis_eyaw = torch.zeros_like(yaw_sim)

        # World velocity at last received packet (standard linear dead reckoning!)
        sin0, cos0 = torch.sin(yaw_sim), torch.cos(yaw_sim)
        vx_w = vf_all[:, 0] * sin0 + vl_all[:, 0] * cos0
        vz_w = vf_all[:, 0] * cos0 - vl_all[:, 0] * sin0
        vyaw_last = vyaw_all[:, 0].clone()
        y_cur = y_all[:, 0].clone()
        ang_cur = ang_all[:, 0].clone()

        out_x, out_z, out_y, out_yaw, out_ang = [x_sim], [z_sim], [y_cur], [yaw_sim], [ang_cur]
        for t in range(1, T):
            arr = pkt_mask[:, t]
            # Linear extrapolation (standard DR) + exponential pose hold
            x_pred = x_sim + vx_w * DT
            z_pred = z_sim + vz_w * DT
            yaw_pred = wrap_angle_torch(yaw_sim + vyaw_last * DT)

            x_vis_pre = x_pred + vis_ex * err_decay
            z_vis_pre = z_pred + vis_ez * err_decay
            yaw_vis_pre = wrap_angle_torch(yaw_pred + vis_eyaw * err_decay)

            ax, az, ayaw = anc_x[:, t], anc_z[:, t], anc_yaw[:, t]
            x_sim = torch.where(arr, ax, x_pred)
            z_sim = torch.where(arr, az, z_pred)
            yaw_sim = torch.where(arr, ayaw, yaw_pred)

            new_ex = x_vis_pre - ax
            new_ez = z_vis_pre - az
            new_eyaw = wrap_angle_torch(yaw_vis_pre - ayaw)
            err_mag = torch.sqrt(new_ex * new_ex + new_ez * new_ez + 1e-8)
            bk = 0.72 * torch.clamp((err_mag - 0.04) / 0.25, 0.0, 1.0)
            yk = 0.72 * torch.clamp((torch.abs(new_eyaw) - 0.08) / 0.35, 0.0, 1.0)
            vis_ex = torch.where(arr, new_ex * bk, vis_ex * err_decay)
            vis_ez = torch.where(arr, new_ez * bk, vis_ez * err_decay)
            vis_eyaw = torch.where(arr, new_eyaw * yk, vis_eyaw * err_decay)

            # Update cached world vel & pose smoothly on arrival
            st, ct = torch.sin(ayaw), torch.cos(ayaw)
            vx_new = vf_all[:, t] * st + vl_all[:, t] * ct
            vz_new = vf_all[:, t] * ct - vl_all[:, t] * st
            vx_w = torch.where(arr, vx_new, vx_w)
            vz_w = torch.where(arr, vz_new, vz_w)
            vyaw_last = torch.where(arr, vyaw_all[:, t], vyaw_last)

            # Smooth pose blend toward last received pose (standard client interpolation)
            y_target = torch.where(arr, y_all[:, t], y_cur)
            ang_target = torch.where(arr.unsqueeze(-1), ang_all[:, t], ang_cur)
            y_cur = y_cur + 0.55 * (y_target - y_cur)
            ang_cur = ang_cur + 0.55 * (ang_target - ang_cur)

            out_x.append(x_sim + vis_ex)
            out_z.append(z_sim + vis_ez)
            out_y.append(y_cur)
            out_yaw.append(wrap_angle_torch(yaw_sim + vis_eyaw))
            out_ang.append(ang_cur)

        px = torch.stack(out_x, dim=1)
        pz = torch.stack(out_z, dim=1)
        py = torch.stack(out_y, dim=1)
        pyaw = torch.stack(out_yaw, dim=1)
        pang = torch.stack(out_ang, dim=1)
        return {
            "root_x": px, "root_z": pz, "root_y": py, "root_yaw": pyaw,
            "angles": pang,
            "joints": forward_kinematics_torch(px, pz, py, pyaw, pang),
        }


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    model = SemanticLatentDynamicsCodec()
    enc_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("enc_"))
    dec_params = count_parameters(model) - enc_params
    print(f"SLDC Total params: {count_parameters(model):,} (Encoder: {enc_params:,}, Client Decoder: {dec_params:,})")
    for k, c in LOD_CONFIGS.items():
        print(f"  {c.name}: {c.total_bits} bits = {c.total_bytes:.1f} B/pkt "
              f"({c.total_bytes*8*30/1000:.2f} kbps @30Hz, {c.total_bytes*8*10/1000:.2f} kbps @10Hz)")

    # Forward + backward smoke test
    B, T = 4, 32
    dummy = {
        "root_x": torch.zeros(B, T),
        "root_z": torch.zeros(B, T),
        "root_y": torch.full((B, T), STAND_HEIGHT),
        "root_yaw": torch.zeros(B, T),
        "v_fwd": torch.ones(B, T) * 3.0,
        "v_lat": torch.zeros(B, T),
        "v_yaw": torch.ones(B, T) * 0.5,
        "angles": torch.zeros(B, T, NUM_ANGLES),
    }
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[:, 5:15] = False
    out = model(dummy, mask, lod=0)
    loss = out["joints"].pow(2).mean()
    loss.backward()
    print(f"Forward + backward OK! joints shape={tuple(out['joints'].shape)}")
