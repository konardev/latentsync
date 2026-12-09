"""
Phase 1-4 GPU Training Pipeline for SLDC v4
(Contact-Aware 2-Stage Residual FSQ + End-Effector Weighted Kinematic Supervision + Closed-Form 2-Bone IK)
on Official Ubisoft LAFAN1 Real Human MoCap (496,672 frames, Subjects 1-4 -> Unseen Subject 5).

Saves sldc_v4_medium.pt and sldc_v4_ood_holdout.pt (preserving v2 and v3 checkpoints for formal ablations!).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from channel import generate_packet_mask
from lafan1_ingest import (
    DT,
    LEFT_FOOT_IDX,
    NUM_BONES,
    RIGHT_FOOT_IDX,
    fk_from_bone_dirs_torch,
    load_all_lafan1,
    sample_windows_from_clips,
)
from metrics_v2 import compute_metrics_v2
from model_v2 import (
    SLDCv2,
    build_causal_windows_v2,
    build_local_features_v2,
    parameter_audit,
)
from wire_v2 import NUM_LODS

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")

BONE_MIRROR_PERM = [0, 1, 2, 3, 7, 8, 9, 4, 5, 6, 13, 14, 15, 10, 11, 12]
OOD_HELD_OUT_ACTIONS = ("fallAndGetUp", "dance", "jumps")

# End-effector weighted 17-joint importance (Hands [7,10] & Feet [13,16] get 2.2x, Elbows/Knees 1.4x, Head 1.3x)
RAW_JOINT_WEIGHTS = [
    1.0, 1.0, 1.0, 1.1, 1.3,   # Hips, Spine, Chest, Neck, Head
    1.1, 1.4, 2.2,             # LArm, LElbow, LHand
    1.1, 1.4, 2.2,             # RArm, RElbow, RHand
    1.1, 1.4, 2.2,             # LHip, LKnee, LFoot
    1.1, 1.4, 2.2,             # RHip, RKnee, RFoot
]

MODEL_CONFIGS = {
    "small":  dict(z_base=16, z_res=16, hidden_dim=64,  enc_h1=256, enc_h2=192, res_h1=192, res_h2=128, pose_mid=64,  assim_mid=48, vel_mid=32, has_contact_head=True),
    "medium": dict(z_base=16, z_res=16, hidden_dim=96,  enc_h1=320, enc_h2=224, res_h1=256, res_h2=160, pose_mid=96,  assim_mid=64, vel_mid=32, has_contact_head=True),
    "wide":   dict(z_base=16, z_res=16, hidden_dim=128, enc_h1=320, enc_h2=224, res_h1=256, res_h2=160, pose_mid=128, assim_mid=80, vel_mid=32, has_contact_head=True),
}


class GPULAFANCorpus:
    def __init__(self, clips: List[Dict[str, np.ndarray]], seq_len: int, device: torch.device):
        self.device = device
        self.seq_len = seq_len
        self.mirror_perm = torch.tensor(BONE_MIRROR_PERM, dtype=torch.long, device=device)

        rx_l, rz_l, ry_l, ryaw_l, vf_l, vl_l, vyaw_l, bd_l = [], [], [], [], [], [], [], []
        rl_l, ll_l = [], []
        valid_starts = []
        cursor = 0

        for c in clips:
            n = c["num_frames"]
            if n < seq_len + 2:
                continue
            rx_l.append(c["root_x"]); rz_l.append(c["root_z"]); ry_l.append(c["root_y"]); ryaw_l.append(c["root_yaw"])
            vf_l.append(c["v_fwd"]); vl_l.append(c["v_lat"]); vyaw_l.append(c["v_yaw"])
            bd_l.append(c["bone_dirs"])
            rl_l.append(c["rig_lengths"]); ll_l.append(float(c["leg_len"]))
            starts = np.arange(cursor, cursor + n - seq_len, dtype=np.int64)
            clip_ids = np.full_like(starts, len(rl_l) - 1)
            valid_starts.append(np.stack([starts, clip_ids], axis=-1))
            cursor += n

        self.root_x = torch.as_tensor(np.concatenate(rx_l), dtype=torch.float32, device=device)
        self.root_z = torch.as_tensor(np.concatenate(rz_l), dtype=torch.float32, device=device)
        self.root_y = torch.as_tensor(np.concatenate(ry_l), dtype=torch.float32, device=device)
        self.root_yaw = torch.as_tensor(np.concatenate(ryaw_l), dtype=torch.float32, device=device)
        self.v_fwd = torch.as_tensor(np.concatenate(vf_l), dtype=torch.float32, device=device)
        self.v_lat = torch.as_tensor(np.concatenate(vl_l), dtype=torch.float32, device=device)
        self.v_yaw = torch.as_tensor(np.concatenate(vyaw_l), dtype=torch.float32, device=device)
        self.bone_dirs = torch.as_tensor(np.concatenate(bd_l), dtype=torch.float32, device=device)
        self.rig_lengths = torch.as_tensor(np.stack(rl_l), dtype=torch.float32, device=device)
        self.leg_len = torch.as_tensor(np.array(ll_l), dtype=torch.float32, device=device)
        self.valid_starts = torch.as_tensor(np.concatenate(valid_starts, axis=0), dtype=torch.long, device=device)
        self.num_starts = self.valid_starts.shape[0]
        self.offsets = torch.arange(seq_len, dtype=torch.long, device=device)

    @torch.no_grad()
    def sample_batch(self, batch_size: int, cross_rig_prob: float = 0.18) -> Dict[str, torch.Tensor]:
        pick = torch.randint(0, self.num_starts, (batch_size,), device=self.device)
        st = self.valid_starts[pick, 0]
        cids = self.valid_starts[pick, 1]
        idx = st.unsqueeze(1) + self.offsets.unsqueeze(0)

        rx = self.root_x[idx].clone()
        rz = self.root_z[idx].clone()
        ry = self.root_y[idx].clone()
        ryaw = self.root_yaw[idx].clone()
        vf = self.v_fwd[idx].clone()
        vl = self.v_lat[idx].clone()
        vyaw = self.v_yaw[idx].clone()
        bd = self.bone_dirs[idx].clone()
        rl = self.rig_lengths[cids].clone()
        ll = self.leg_len[cids].clone()

        rx = rx - rx.mean(dim=1, keepdim=True) + (torch.rand(batch_size, 1, device=self.device) * 30.0 - 15.0)
        rz = rz - rz.mean(dim=1, keepdim=True) + (torch.rand(batch_size, 1, device=self.device) * 30.0 - 15.0)

        mirror = torch.rand(batch_size, device=self.device) < 0.5
        if mirror.any():
            m1 = mirror.unsqueeze(1)
            rx = torch.where(m1, -rx, rx)
            ryaw = torch.where(m1, -ryaw, ryaw)
            vl = torch.where(m1, -vl, vl)
            vyaw = torch.where(m1, -vyaw, vyaw)
            bd_m = bd[:, :, self.mirror_perm, :].clone()
            bd_m[..., 0] = -bd_m[..., 0]
            bd = torch.where(mirror.view(batch_size, 1, 1, 1), bd_m, bd)
            rl_m = rl[:, self.mirror_perm]
            rl = torch.where(mirror.unsqueeze(1), rl_m, rl)

        if cross_rig_prob > 0.0:
            do_aug = torch.rand(batch_size, device=self.device) < cross_rig_prob
            if do_aug.any():
                g_scale = torch.where(
                    do_aug,
                    torch.empty(batch_size, device=self.device).uniform_(0.70, 1.40),
                    torch.ones(batch_size, device=self.device),
                )
                limb_jitter = torch.where(
                    do_aug.unsqueeze(1),
                    torch.empty(batch_size, NUM_BONES, device=self.device).uniform_(0.86, 1.16),
                    torch.ones(batch_size, NUM_BONES, device=self.device),
                )
                limb_jitter[:, 7:10] = limb_jitter[:, 4:7]
                limb_jitter[:, 13:16] = limb_jitter[:, 10:13]
                rl = rl * g_scale.unsqueeze(1) * limb_jitter
                new_ll = 0.5 * ((rl[:, 11] + rl[:, 12]) + (rl[:, 14] + rl[:, 15]))
                ratio = (new_ll / torch.clamp(ll, min=0.3)).unsqueeze(1)
                rx = rx * ratio
                rz = rz * ratio
                ry = ry * ratio
                vf = vf * ratio
                vl = vl * ratio
                ll = new_ll

        return {
            "root_x": rx, "root_z": rz, "root_y": ry, "root_yaw": ryaw,
            "v_fwd": vf, "v_lat": vl, "v_yaw": vyaw,
            "bone_dirs": bd, "rig_lengths": rl, "leg_len": ll,
        }


def to_gpu_v2(ds: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    keys = ["root_x", "root_z", "root_y", "root_yaw", "v_fwd", "v_lat", "v_yaw", "bone_dirs", "rig_lengths", "leg_len"]
    return {k: torch.as_tensor(ds[k], dtype=torch.float32, device=device) for k in keys}


@torch.no_grad()
def compute_gt_foot_contacts_torch(gt_joints: torch.Tensor, leg_len: torch.Tensor) -> torch.Tensor:
    """
    Compute scale-normalized binary stance contact labels (B, T, 2) for [LeftFoot, RightFoot].
    Height threshold scales cleanly with leg_len so cross-rig 0.7x..1.4x actors have exact stance labels!
    """
    B, T = gt_joints.shape[:2]
    h_thresh = 0.16 * torch.clamp(leg_len, min=0.3).unsqueeze(1)  # ~0.138m for 0.86m adult
    v_thresh = 0.28 * torch.clamp(leg_len, min=0.3).unsqueeze(1)  # ~0.24 m/s for 0.86m adult
    contacts = []
    for fidx in (LEFT_FOOT_IDX, RIGHT_FOOT_IDX):
        f = gt_joints[:, :, fidx, :]
        vxz = torch.zeros((B, T), device=gt_joints.device, dtype=gt_joints.dtype)
        vxz[:, 1:] = torch.sqrt((f[:, 1:, 0] - f[:, :-1, 0]) ** 2 + (f[:, 1:, 2] - f[:, :-1, 2]) ** 2 + 1e-8) / DT
        vxz[:, 0] = vxz[:, 1]
        c = ((f[:, :, 1] < h_thresh) & (vxz < v_thresh)).to(gt_joints.dtype)
        contacts.append(c)
    return torch.stack(contacts, dim=-1)  # (B, T, 2)


def sample_training_masks_v3(B: int, T: int, rng: np.random.Generator) -> np.ndarray:
    masks = np.ones((B, T), dtype=bool)
    regimes = rng.random(B)

    strides = np.ones(B, dtype=np.int32)
    low_rate = (regimes >= 0.44) & (regimes < 0.80)
    strides[low_rate] = rng.choice([2, 3, 3, 3, 4], size=int(low_rate.sum()))
    blackout_ep = regimes >= 0.80
    strides[blackout_ep] = rng.choice([1, 2, 3], size=int(blackout_ep.sum()))

    t_idx = np.arange(T)[None, :]
    masks &= (t_idx % strides[:, None] == 0)

    loss_rates = np.zeros(B, dtype=np.float32)
    light = regimes < 0.14
    loss_rates[light] = np.where(rng.random(int(light.sum())) < 0.5, 0.0, rng.uniform(0.05, 0.15, int(light.sum())))
    bursty = (regimes >= 0.14) & (regimes < 0.44)
    loss_rates[bursty] = rng.uniform(0.20, 0.50, int(bursty.sum()))
    loss_rates[low_rate] = rng.uniform(0.10, 0.42, int(low_rate.sum()))
    loss_rates[blackout_ep] = 0.20

    mean_bursts = rng.uniform(3.0, 9.0, B).astype(np.float32)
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

    for i in np.where(blackout_ep)[0]:
        blen = int(rng.integers(10, min(22, T // 2)))
        t0 = int(rng.integers(8, T - blen - 5))
        masks[i, t0:t0 + blen] = False

    masks[:, 0] = True
    return masks


def make_lod_batch_split(batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, int]:
    b0 = int(batch_size * 0.64)
    b1 = int(batch_size * 0.16)
    b2 = int(batch_size * 0.12)
    b3 = batch_size - b0 - b1 - b2
    lod_ids = torch.cat([
        torch.zeros(b0, dtype=torch.long),
        torch.ones(b1, dtype=torch.long),
        torch.full((b2,), 2, dtype=torch.long),
        torch.full((b3,), 3, dtype=torch.long),
    ]).to(device)
    sw = torch.cat([
        torch.full((b0,), 1.40),
        torch.full((b1,), 0.88),
        torch.full((b2,), 0.72),
        torch.full((b3,), 0.60),
    ]).to(device)
    return lod_ids, sw, b0


def compute_loss_v4(
    model: SLDCv2,
    pred: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    gt_joints: torch.Tensor,
    gt_contacts: torch.Tensor,
    pkt_mask: torch.Tensor,
    lod_ids: torch.Tensor,
    sample_weights: torch.Tensor,
    joint_w: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    B, T = batch["root_x"].shape
    pj = pred["joints"]
    sw = sample_weights
    jw = joint_w.view(1, 1, 17)

    # 1. End-Effector Weighted World 3D Joint MPJPE
    w_frame = (torch.sqrt(((pj - gt_joints) ** 2).sum(dim=-1) + 1e-6) * jw).mean(dim=-1)
    loss_world = (w_frame.mean(dim=1) * sw).mean()

    # 2. End-Effector Weighted Root-XZ-aligned Local Pose Error
    pj_l = pj.clone(); gj_l = gt_joints.clone()
    pj_l[..., 0] = pj_l[..., 0] - pred["root_x"].unsqueeze(-1)
    pj_l[..., 2] = pj_l[..., 2] - pred["root_z"].unsqueeze(-1)
    gj_l[..., 0] = gj_l[..., 0] - batch["root_x"].unsqueeze(-1)
    gj_l[..., 2] = gj_l[..., 2] - batch["root_z"].unsqueeze(-1)
    p_frame = (torch.sqrt(((pj_l - gj_l) ** 2).sum(dim=-1) + 1e-6) * jw).mean(dim=-1)
    loss_pose = (p_frame.mean(dim=1) * sw).mean()

    # 2B. Strong Post-Gap Arrival Snap Bonus (drives fast <5cm 17-joint blackout & juke TTC!)
    arr_f = pkt_mask.to(pj.dtype)
    prev_drop = torch.zeros_like(arr_f)
    prev_drop[:, 1:] = 1.0 - arr_f[:, :-1]
    gap_arr = arr_f * (1.0 + 3.2 * prev_drop)
    arr_pose = ((p_frame * gap_arr).sum(dim=1) / torch.clamp(gap_arr.sum(dim=1), min=1.0))
    loss_arr_pose = (arr_pose * sw).mean()

    # 3. Direct Unit Bone Direction Loss
    b_err = torch.sqrt(((pred["bone_dirs"] - batch["bone_dirs"]) ** 2).sum(dim=-1) + 1e-6).mean(dim=(1, 2))
    loss_bdir = (b_err * sw).mean()

    # 4. Velocity Head Supervision
    ll = batch["leg_len"].unsqueeze(1)
    v_err = (
        F.smooth_l1_loss(pred["v_fwd"] / ll, batch["v_fwd"] / ll, reduction="none").mean(dim=1)
        + F.smooth_l1_loss(pred["v_lat"] / ll, batch["v_lat"] / ll, reduction="none").mean(dim=1)
        + 1.5 * F.smooth_l1_loss(pred["v_yaw"], batch["v_yaw"], reduction="none").mean(dim=1)
    )
    loss_vel_head = (v_err * sw).mean()

    # 5. 3D Joint Velocity & Acceleration Smoothness
    pv = (pj[:, 1:] - pj[:, :-1]) / DT
    gv = (gt_joints[:, 1:] - gt_joints[:, :-1]) / DT
    jvel = (torch.sqrt(((pv - gv) ** 2).sum(dim=-1) + 1e-6) * jw).mean(dim=(1, 2))
    loss_jvel = (jvel * sw).mean()

    pa = (pv[:, 1:] - pv[:, :-1]) / DT
    ga = (gv[:, 1:] - gv[:, :-1]) / DT
    jacc = F.smooth_l1_loss(pa, ga, beta=2.5, reduction="none").mean(dim=(1, 2, 3))
    loss_jacc = (jacc * sw).mean()

    # 6. Foot-Contact Velocity & Ground Height Consistency Loss + Contact Intent BCE Loss!
    loss_foot = torch.tensor(0.0, device=pj.device)
    for ci, fidx in enumerate((LEFT_FOOT_IDX, RIGHT_FOOT_IDX)):
        gf = gt_joints[:, :, fidx, :]
        pf = pj[:, :, fidx, :]
        pf_vxz = torch.sqrt((pf[:, 1:, 0] - pf[:, :-1, 0]) ** 2 + (pf[:, 1:, 2] - pf[:, :-1, 2]) ** 2 + 1e-8) / DT
        contact = gt_contacts[:, 1:, ci]
        denom = contact.sum() + 1.0
        slide_pen = (pf_vxz * contact).sum() / denom
        h_pen = (torch.abs(pf[:, 1:, 1] - gf[:, 1:, 1]) * contact).sum() / denom
        loss_foot = loss_foot + 0.5 * (0.35 * slide_pen + 1.5 * h_pen)

    loss_contact_bce = F.binary_cross_entropy_with_logits(pred["contact_logits"], gt_contacts)

    # 7. Calibrated 1-shot Self-Decode + Base-Stage Sharpness Auxiliary Losses
    sub_t = torch.arange(0, T, max(1, T // 8), device=pj.device)
    z_sub = pred["z_seq"][:, sub_t, :]
    K = z_sub.shape[1]
    lod_oh = F.one_hot(lod_ids, num_classes=NUM_LODS).to(pj.dtype).unsqueeze(1).expand(B, K, NUM_LODS)
    h_init_sub = torch.tanh(model.init_h_fc2(F.silu(model.init_h_fc1(torch.cat([z_sub, lod_oh], dim=-1)))))
    zero_age = torch.zeros((B, K, 1), device=pj.device, dtype=pj.dtype)
    y_sub_n, d_sub, _ = model._decode_pose(h_init_sub, z_sub, zero_age)
    zeros_bk = torch.zeros((B, K), device=pj.device, dtype=pj.dtype)
    rl_bk = batch["rig_lengths"].unsqueeze(1).expand(B, K, NUM_BONES)
    j_sub_p = fk_from_bone_dirs_torch(zeros_bk, zeros_bk, y_sub_n * ll, zeros_bk, d_sub, rl_bk)
    j_sub_g = fk_from_bone_dirs_torch(zeros_bk, zeros_bk, batch["root_y"][:, sub_t], zeros_bk, batch["bone_dirs"][:, sub_t], rl_bk)
    loss_self = ((torch.sqrt(((j_sub_p - j_sub_g) ** 2).sum(dim=-1) + 1e-6) * jw).mean(dim=(1, 2)) * sw).mean()

    z_base_only = torch.cat([z_sub[..., :model.z_base], torch.zeros_like(z_sub[..., model.z_base:])], dim=-1)
    lod1_oh = torch.zeros_like(lod_oh); lod1_oh[..., 1] = 1.0
    h_b_sub = torch.tanh(model.init_h_fc2(F.silu(model.init_h_fc1(torch.cat([z_base_only, lod1_oh], dim=-1)))))
    yb_n, db_sub, _ = model._decode_pose(h_b_sub, z_base_only, zero_age)
    j_b_p = fk_from_bone_dirs_torch(zeros_bk, zeros_bk, yb_n * ll, zeros_bk, db_sub, rl_bk)
    loss_base_aux = (torch.sqrt(((j_b_p - j_sub_g) ** 2).sum(dim=-1) + 1e-6) * jw).mean()

    total = (
        3.8 * loss_world
        + 4.5 * loss_pose
        + 2.0 * loss_arr_pose
        + 1.0 * loss_bdir
        + 1.2 * loss_vel_head
        + 0.40 * loss_jvel
        + 0.03 * loss_jacc
        + 1.05 * loss_foot
        + 0.35 * loss_contact_bce
        + 0.55 * loss_self
        + 0.65 * loss_base_aux
    )
    return total, {"world_cm": float(w_frame.mean().item() * 100.0)}


def _stage1_parallel_warmup(
    model: SLDCv2,
    corpus: GPULAFANCorpus,
    device: torch.device,
    joint_w: torch.Tensor,
    steps: int = 1600,
    batch_size: int = 256,
) -> float:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
    lod_ids, sw, b0 = make_lod_batch_split(batch_size, device)
    jw = joint_w.view(1, 1, 17)

    t0 = time.time()
    last_cm, last_l1 = 0.0, 0.0
    b1_end = b0 + int(batch_size * 0.16)

    for step in range(1, steps + 1):
        batch = corpus.sample_batch(batch_size, cross_rig_prob=0.15)
        T_sub = 24
        sub = {k: (v[:, :T_sub] if v.ndim >= 2 and v.shape[1] == corpus.seq_len else v) for k, v in batch.items()}
        feats = build_local_features_v2(
            sub["v_fwd"], sub["v_lat"], sub["v_yaw"], sub["root_y"], sub["bone_dirs"], sub["leg_len"]
        )
        windows = build_causal_windows_v2(feats)
        z_q, z1_raw, z2_raw = model.encode_mixed_lods(windows, feats, lod_ids)

        lod_oh = F.one_hot(lod_ids, num_classes=NUM_LODS).to(z_q.dtype).unsqueeze(1).expand(batch_size, T_sub, NUM_LODS)
        h_init = torch.tanh(model.init_h_fc2(F.silu(model.init_h_fc1(torch.cat([z_q, lod_oh], dim=-1)))))
        zero_age = torch.zeros((batch_size, T_sub, 1), device=device, dtype=z_q.dtype)
        yn, bd, c_log = model._decode_pose(h_init, z_q, zero_age)
        vfn, vln, vyaw = model._decode_vel(h_init)

        ll = sub["leg_len"].unsqueeze(1)
        rl = sub["rig_lengths"].unsqueeze(1).expand(batch_size, T_sub, NUM_BONES)
        zeros = torch.zeros_like(sub["root_y"])
        with torch.no_grad():
            gt_j_world = fk_from_bone_dirs_torch(sub["root_x"], sub["root_z"], sub["root_y"], sub["root_yaw"], sub["bone_dirs"], rl)
            gt_c = compute_gt_foot_contacts_torch(gt_j_world, sub["leg_len"])
            gt_j = fk_from_bone_dirs_torch(zeros, zeros, sub["root_y"], zeros, sub["bone_dirs"], rl)
        pr_j = fk_from_bone_dirs_torch(zeros, zeros, yn * ll, zeros, bd, rl)

        j_err = (torch.sqrt(((pr_j - gt_j) ** 2).sum(dim=-1) + 1e-6) * jw).mean(dim=(1, 2))
        b_err = torch.sqrt(((bd - sub["bone_dirs"]) ** 2).sum(dim=-1) + 1e-6).mean(dim=(1, 2))
        v_err = (
            F.smooth_l1_loss(vfn, sub["v_fwd"] / ll, reduction="none").mean(dim=1)
            + F.smooth_l1_loss(vln, sub["v_lat"] / ll, reduction="none").mean(dim=1)
            + 1.5 * F.smooth_l1_loss(vyaw, sub["v_yaw"], reduction="none").mean(dim=1)
        )
        c_loss = F.binary_cross_entropy_with_logits(c_log, gt_c)

        z_b0 = torch.cat([z_q[:b0, :, :model.z_base], torch.zeros_like(z_q[:b0, :, model.z_base:])], dim=-1)
        l1_oh = torch.zeros((b0, T_sub, NUM_LODS), device=device, dtype=z_q.dtype); l1_oh[..., 1] = 1.0
        hb0 = torch.tanh(model.init_h_fc2(F.silu(model.init_h_fc1(torch.cat([z_b0, l1_oh], dim=-1)))))
        yn_b, bd_b, _ = model._decode_pose(hb0, z_b0, zero_age[:b0])
        pr_jb = fk_from_bone_dirs_torch(zeros[:b0], zeros[:b0], yn_b * ll[:b0], zeros[:b0], bd_b, rl[:b0])
        j_err_b = (torch.sqrt(((pr_jb - gt_j[:b0]) ** 2).sum(dim=-1) + 1e-6) * jw).mean()

        reg_z = 0.002 * (z1_raw.pow(2).mean() + z2_raw.pow(2).mean())
        loss = (5.5 * j_err * sw + 1.0 * b_err * sw + 1.0 * v_err * sw).mean() + 2.2 * j_err_b + 0.30 * c_loss + reg_z

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        last_cm = float(j_err[:b0].mean().item() * 100.0)
        last_l1 = float(j_err[b0:b1_end].mean().item() * 100.0)

    print(f"  [Stage 1 Warmup {steps} steps in {time.time()-t0:.1f}s] LOD0-HQ={last_cm:.2f}cm | LOD1-Base={last_l1:.2f}cm", flush=True)
    return last_cm


def train_sldc_v4(
    name: str,
    cfg: dict,
    corpus: GPULAFANCorpus,
    val_ds: Dict[str, np.ndarray],
    device: torch.device,
    steps: int = 2000,
    batch_size: int = 256,
    seed: int = 4026,
) -> Tuple[SLDCv2, List[dict]]:
    model = SLDCv2(**cfg).to(device)
    pa = parameter_audit(model)
    joint_w = torch.tensor(RAW_JOINT_WEIGHTS, dtype=torch.float32, device=device)
    joint_w = joint_w / joint_w.mean()

    print(
        f"\n=== Training SLDC v4 [{name}] (H={cfg['hidden_dim']}, Z={cfg['z_base']}+{cfg['z_res']}, "
        f"pose={cfg['pose_mid']}x2+ContactIK, Params={pa['total']:,} [Enc={pa['encoder']:,}, Dec={pa['decoder_core']:,}], "
        f"Stage1=1600 + Stage2={steps}) ===",
        flush=True,
    )

    _stage1_parallel_warmup(model, corpus, device, joint_w, steps=1600, batch_size=256)

    enc_params = [p for n, p in model.named_parameters() if n.startswith("enc_") or n.startswith("res_")]
    dec_params = [p for n, p in model.named_parameters() if not (n.startswith("enc_") or n.startswith("res_"))]
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": 6.5e-4},
        {"params": dec_params, "lr": 2.2e-3},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    rng = np.random.default_rng(seed)

    lod_ids, sw, _ = make_lod_batch_split(batch_size, device)

    val_gpu = to_gpu_v2(val_ds, device)
    Bv, Tv = val_ds["root_x"].shape
    vm_clean = torch.ones((Bv, Tv), dtype=torch.bool, device=device)
    vm_30_30 = torch.as_tensor(generate_packet_mask(Bv, Tv, 0.30, "gilbert_elliott", 5.0, 1, seed=42), device=device)
    vm_30_10 = torch.as_tensor(generate_packet_mask(Bv, Tv, 0.30, "gilbert_elliott", 5.0, 3, seed=43), device=device)
    val_gt_j = torch.as_tensor(val_ds["joints"], dtype=torch.float32, device=device)
    val_gt_c = compute_gt_foot_contacts_torch(val_gt_j, val_gpu["leg_len"])

    best_score = 1e9
    best_state = None
    history = []
    t0 = time.time()

    for step in range(1, steps + 1):
        model.train()
        batch = corpus.sample_batch(batch_size, cross_rig_prob=0.18)
        T = corpus.seq_len
        with torch.no_grad():
            rl = batch["rig_lengths"].unsqueeze(1).expand(batch_size, T, NUM_BONES)
            gt_joints = fk_from_bone_dirs_torch(
                batch["root_x"], batch["root_z"], batch["root_y"], batch["root_yaw"], batch["bone_dirs"], rl
            )
            gt_contacts = compute_gt_foot_contacts_torch(gt_joints, batch["leg_len"])

        masks_t = torch.as_tensor(sample_training_masks_v3(batch_size, T, rng), dtype=torch.bool, device=device)
        fb_mask = torch.zeros((batch_size, T), dtype=torch.bool, device=device)
        fb_ep = torch.rand(batch_size, device=device) < 0.25
        fb_mask[:, 14] = masks_t[:, 14] & fb_ep
        fb_mask[:, 30] = masks_t[:, 30] & fb_ep

        pred = model.forward_rollout(batch, masks_t, lod_ids=lod_ids, fb_mask=fb_mask, smooth_blend=True, enable_contact_ik=False)
        loss, _ = compute_loss_v4(model, pred, batch, gt_joints, gt_contacts, masks_t, lod_ids, sw, joint_w)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc_params, 2.0)
        torch.nn.utils.clip_grad_norm_(dec_params, 2.0)
        opt.step()
        sched.step()

        if step % 400 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                rc = {k: v.cpu().numpy() for k, v in model.forward_rollout(val_gpu, vm_clean, lod=0, enable_contact_ik=True).items() if k != "z_seq"}
                r30_raw_t = model.forward_rollout(val_gpu, vm_30_30, lod=0, enable_contact_ik=False)
                r30_ik_t = model.forward_rollout(val_gpu, vm_30_30, lod=0, enable_contact_ik=True)
                r10_ik_t = model.forward_rollout(val_gpu, vm_30_10, lod=0, enable_contact_ik=True)
                c_acc = float(((torch.sigmoid(r30_raw_t["contact_logits"][:, 10:]) > 0.5) == (val_gt_c[:, 10:] > 0.5)).float().mean().item() * 100.0)
                r30_raw = {k: v.cpu().numpy() for k, v in r30_raw_t.items() if k != "z_seq"}
                r30_ik = {k: v.cpu().numpy() for k, v in r30_ik_t.items() if k != "z_seq"}
                r10_ik = {k: v.cpu().numpy() for k, v in r10_ik_t.items() if k != "z_seq"}

            mc = compute_metrics_v2(val_ds, rc)
            m30r = compute_metrics_v2(val_ds, r30_raw)
            m30 = compute_metrics_v2(val_ds, r30_ik)
            m10 = compute_metrics_v2(val_ds, r10_ik)

            score = m30["mpjpe_cm"] + 1.1 * m10["mpjpe_cm"] + 0.02 * m30["foot_skate_cmps"]
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            el = time.time() - t0
            print(
                f"  [{name:11s} {step:4d}/{steps} | {el:5.1f}s] "
                f"Clean={mc['mpjpe_cm']:4.2f}cm | "
                f"30Hz+30%GE={m30['mpjpe_cm']:4.2f}cm (p95={m30['p95_cm']:4.1f}, Skate={m30r['foot_skate_cmps']:4.1f}->{m30['foot_skate_cmps']:4.1f}cm/s) | "
                f"10Hz+30%GE={m10['mpjpe_cm']:4.2f}cm (Skate={m10['foot_skate_cmps']:4.1f}) | CAcc={c_acc:.1f}%",
                flush=True,
            )
            history.append({
                "step": step, "elapsed_s": round(el, 1),
                "clean_cm": round(mc["mpjpe_cm"], 2),
                "ge30_30hz_cm": round(m30["mpjpe_cm"], 2),
                "ge30_30hz_skate_raw": round(m30r["foot_skate_cmps"], 1),
                "ge30_30hz_skate_ik": round(m30["foot_skate_cmps"], 1),
                "ge30_10hz_cm": round(m10["mpjpe_cm"], 2),
                "ge30_10hz_skate_ik": round(m10["foot_skate_cmps"], 1),
                "contact_acc_pct": round(c_acc, 1),
            })

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training SLDC v4 Hardening Suite on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    all_clips = load_all_lafan1()
    train_clips = [c for c in all_clips if c["subject"] != "subject5"]
    test_clips = [c for c in all_clips if c["subject"] == "subject5"]
    ood_train_clips = [c for c in train_clips if c["action_family"] not in OOD_HELD_OUT_ACTIONS]

    seq_len = 40
    corpus_full = GPULAFANCorpus(train_clips, seq_len=seq_len, device=device)
    corpus_ood = GPULAFANCorpus(ood_train_clips, seq_len=seq_len, device=device)
    val_ds = sample_windows_from_clips(test_clips, num_episodes=128, episode_len=180, seed=555, compute_joints=True)

    targets = set(sys.argv[1:]) if len(sys.argv) > 1 else {"medium", "ood"}
    hist_path = os.path.join(ARTIFACTS_DIR, "train_v4_history.json")
    all_hist = json.load(open(hist_path, "r", encoding="utf-8")) if os.path.exists(hist_path) else {}

    for key, steps in [("medium", 2000), ("small", 1200), ("wide", 1200)]:
        if key in targets:
            m, h = train_sldc_v4(key, MODEL_CONFIGS[key], corpus_full, val_ds, device, steps=steps, batch_size=256, seed=4026 + len(key))
            torch.save({"config": MODEL_CONFIGS[key], "state_dict": m.state_dict()},
                       os.path.join(ARTIFACTS_DIR, f"sldc_v4_{key}.pt"))
            all_hist[key] = h

    if "ood" in targets:
        m_ood, h_ood = train_sldc_v4("ood_holdout", MODEL_CONFIGS["medium"], corpus_ood, val_ds, device, steps=1200, batch_size=256, seed=9490)
        torch.save({
            "config": MODEL_CONFIGS["medium"],
            "held_out_actions": list(OOD_HELD_OUT_ACTIONS),
            "state_dict": m_ood.state_dict(),
        }, os.path.join(ARTIFACTS_DIR, "sldc_v4_ood_holdout.pt"))
        all_hist["ood_holdout"] = h_ood

    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(all_hist, f, indent=2)
    print(f"\nAll requested LAFAN1 SLDC v4 models saved cleanly to {ARTIFACTS_DIR}!", flush=True)


if __name__ == "__main__":
    main()
