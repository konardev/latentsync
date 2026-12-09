"""
Publication-Grade Phases 1-4 Hardening, Ablation, Delta-Entropy Crossover & Zero-Shot CMU Evaluation Suite.

Produces artifacts/hardening_results.json covering:
  1. Phase 1: Official LAFAN1 Subject 5 Rate-Distortion, 0-50% Bursty Loss Crossover vs. Classical SOTA
              Temporal Delta+Entropy Coding (Broadcast GOP-15 & Unicast 66ms-RTT ACK), Capacity Audit.
  2. Formal Component Ablation Study:
              Stateless FSQ-AE -> SLDC v3 -> SLDC v4 (EE-Weighted Raw) -> +Post-Hoc Heuristic IK -> +Neural Contact-Intent 2-Bone IK.
  3. Zero-Shot Cross-Dataset Transfer: Official CMU Motion Capture Database (zero retraining/fine-tuning!).
  4. Phase 2: Leave-Actions-Out OOD Safety (fallAndGetUp, dance, jumps) + 1-Bit Hybrid Residual-Gated Fallback.
  5. Phase 3: Responsiveness (17-Joint & Root-XZ <5cm TTC after 500ms Blackout & 180-deg Juke) & Foot-Skate.
  6. Phase 4: Adversarial Binary UDP (30% GE + 20-150ms jitter + reorder + 8% dupes + 1.5s blackout) + Cross-Rig (0.70x..1.45x).
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch

from channel import generate_packet_mask
from cmu_zeroshot import load_cmu_zeroshot
from lafan1_ingest import (
    CANONICAL_PARENTS,
    DT,
    LEFT_FOOT_IDX,
    NUM_BONES,
    RIGHT_FOOT_IDX,
    fk_from_bone_dirs_np,
    load_all_lafan1,
    quantize_bone_dirs_oct_np,
    sample_windows_from_clips,
    wrap_angle_np,
)
from metrics_v2 import (
    BYTES_COMPACT_POSE_DR,
    BYTES_QUAT_POSE_DR,
    BYTES_RAW_MATRICES,
    compute_metrics_v2,
    compute_posthoc_kinematic_contact_np,
    compute_time_to_converge_ms,
    evaluate_classical_dr_v2,
    evaluate_delta_entropy_dr_v2,
    evaluate_raw_zoh_v2,
)
from model_v2 import (
    SLDCv2,
    StatelessFSQv2,
    apply_contact_locked_ik_torch,
    build_causal_windows_v2,
    build_local_features_v2,
    parameter_audit,
)
from train_v2 import OOD_HELD_OUT_ACTIONS, compute_gt_foot_contacts_torch, to_gpu_v2
from wire_v2 import (
    AdversarialChannelConfig,
    FALLBACK_TOTAL_BYTES,
    NUM_LODS,
    make_lod_specs,
    pack_fallback_packet,
    pack_latent_packet,
    seq_delta_11b,
    simulate_adversarial_delivery,
    unpack_packet,
)

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")


def kbps(bpp: float, hz: float) -> float:
    return bpp * 8.0 * hz / 1000.0


def load_sldc(path: str, device: torch.device) -> SLDCv2:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck["config"])
    if "has_contact_head" not in cfg:
        cfg["has_contact_head"] = False
    m = SLDCv2(**cfg).to(device).eval()
    m.load_state_dict(ck["state_dict"])
    return m


@torch.no_grad()
def run_sldc(
    model: SLDCv2,
    ds_gpu: Dict[str, torch.Tensor],
    pkt_mask_np: np.ndarray,
    lod: int = 0,
    fb_thresh_m: float = 0.0,
    enable_contact_ik: bool = True,
) -> Tuple[Dict[str, np.ndarray], float]:
    device = ds_gpu["root_x"].device
    mask_t = torch.as_tensor(pkt_mask_np, dtype=torch.bool, device=device)
    fb_mask = None
    fb_dirs_q = None
    fb_rate_pct = 0.0

    if fb_thresh_m > 0.0:
        feats = build_local_features_v2(
            ds_gpu["v_fwd"], ds_gpu["v_lat"], ds_gpu["v_yaw"], ds_gpu["root_y"], ds_gpu["bone_dirs"], ds_gpu["leg_len"]
        )
        z_seq = model.encode_sequence(build_causal_windows_v2(feats), feats, lod=lod)
        self_err = model.encoder_local_self_error_m(
            z_seq, ds_gpu["root_y"], ds_gpu["bone_dirs"], ds_gpu["rig_lengths"], ds_gpu["leg_len"], lod=lod
        )
        fb_mask = self_err > fb_thresh_m
        tx = mask_t[:, 1:]
        fb_rate_pct = float((fb_mask[:, 1:] & tx).sum().item() / max(1, tx.sum().item()) * 100.0)
        dirs_np = ds_gpu["bone_dirs"].cpu().numpy()
        fb_dirs_q = torch.as_tensor(quantize_bone_dirs_oct_np(dirs_np, bits_per_axis=8), device=device, dtype=torch.float32)

    out = model.forward_rollout(
        ds_gpu, mask_t, lod=lod, fb_mask=fb_mask, fb_bone_dirs_q=fb_dirs_q,
        smooth_blend=True, enable_contact_ik=(enable_contact_ik and model.has_contact_head),
    )
    return {k: v.cpu().numpy() for k, v in out.items() if k != "z_seq"}, fb_rate_pct


def compute_root_ttc_ms(gt: Dict[str, np.ndarray], pred: Dict[str, np.ndarray], event_ticks: np.ndarray, thresh_cm: float = 5.0, max_horizon: int = 30) -> Dict[str, float]:
    B, T = gt["root_x"].shape
    err = np.hypot(pred["root_x"] - gt["root_x"], pred["root_z"] - gt["root_z"]) * 100.0
    ttcs, peaks, conv = [], [], 0
    for b in range(B):
        t0 = int(event_ticks[b])
        seg = err[b, t0:min(T, t0 + max_horizon)]
        peaks.append(float(seg.max()) if len(seg) else 0.0)
        hits = np.where(seg <= thresh_cm)[0]
        if len(hits) > 0:
            ttcs.append(float(hits[0]) * DT * 1000.0)
            conv += 1
        else:
            ttcs.append(float(max_horizon) * DT * 1000.0)
    return {
        "mean_ttc_ms": round(float(np.mean(ttcs)), 1),
        "median_ttc_ms": round(float(np.median(ttcs)), 1),
        "converged_pct": round(100.0 * conv / max(B, 1), 1),
        "mean_peak_cm": round(float(np.mean(peaks)), 2),
    }


def inject_180_juke_on_lafan(ds: Dict[str, np.ndarray], juke_tick: int = 80, seed: int = 999) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ds.items()}
    B, T = out["root_x"].shape
    for b in range(B):
        dtheta = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.75, 3.14))
        c, s = np.cos(dtheta), np.sin(dtheta)
        x0 = out["root_x"][b, juke_tick - 1]
        z0 = out["root_z"][b, juke_tick - 1]
        dx = out["root_x"][b, juke_tick:] - x0
        dz = out["root_z"][b, juke_tick:] - z0
        out["root_x"][b, juke_tick:] = x0 + (dx * c + dz * s)
        out["root_z"][b, juke_tick:] = z0 + (-dx * s + dz * c)
        out["root_yaw"][b, juke_tick:] = wrap_angle_np(out["root_yaw"][b, juke_tick:] + dtheta)
        vx_w = (out["root_x"][b, juke_tick] - x0) / DT
        vz_w = (out["root_z"][b, juke_tick] - z0) / DT
        sy, cy = np.sin(out["root_yaw"][b, juke_tick]), np.cos(out["root_yaw"][b, juke_tick])
        out["v_fwd"][b, juke_tick] = vx_w * sy + vz_w * cy
        out["v_lat"][b, juke_tick] = vx_w * cy - vz_w * sy
        out["v_yaw"][b, juke_tick] = wrap_angle_np(out["root_yaw"][b, juke_tick] - out["root_yaw"][b, juke_tick - 1]) / DT
    out["joints"] = fk_from_bone_dirs_np(
        out["root_x"], out["root_z"], out["root_y"], out["root_yaw"],
        out["bone_dirs"], out["rig_lengths"][:, None, :]
    )
    return out


def make_cross_rig_variant(ds: Dict[str, np.ndarray], arm_mult: float, leg_mult: float, torso_mult: float) -> Dict[str, np.ndarray]:
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ds.items()}
    mult = np.ones(NUM_BONES, dtype=np.float32)
    mult[0:4] = torso_mult
    mult[4:10] = arm_mult
    mult[10:16] = leg_mult
    out["rig_lengths"] = out["rig_lengths"] * mult[None, :]
    new_ll = 0.5 * ((out["rig_lengths"][:, 11] + out["rig_lengths"][:, 12]) + (out["rig_lengths"][:, 14] + out["rig_lengths"][:, 15]))
    ratio = (new_ll / out["leg_len"])[:, None]
    out["root_x"] *= ratio
    out["root_z"] *= ratio
    out["root_y"] *= ratio
    out["v_fwd"] *= ratio
    out["v_lat"] *= ratio
    out["leg_len"] = new_ll.astype(np.float32)
    out["joints"] = fk_from_bone_dirs_np(
        out["root_x"], out["root_z"], out["root_y"], out["root_yaw"],
        out["bone_dirs"], out["rig_lengths"][:, None, :]
    )
    return out


@torch.no_grad()
def run_adversarial_binary_stream_eval(
    model: SLDCv2,
    ds_np: Dict[str, np.ndarray],
    cfg: AdversarialChannelConfig,
    lod: int = 0,
    fb_thresh_m: float = 0.06,
) -> Dict[str, float]:
    model_cpu = model.cpu().eval()
    B, T = ds_np["root_x"].shape
    ds_t = to_gpu_v2(ds_np, torch.device("cpu"))
    feats = build_local_features_v2(
        ds_t["v_fwd"], ds_t["v_lat"], ds_t["v_yaw"], ds_t["root_y"], ds_t["bone_dirs"], ds_t["leg_len"]
    )
    z_all = model_cpu.encode_sequence(build_causal_windows_v2(feats), feats, lod=lod)
    self_errs = model_cpu.encoder_local_self_error_m(
        z_all, ds_t["root_y"], ds_t["bone_dirs"], ds_t["rig_lengths"], ds_t["leg_len"], lod=lod
    ).numpy()
    z_all_np = z_all.numpy()

    tot_stats = {"sent": 0, "dropped": 0, "reordered_rejected": 0, "dupes_rejected": 0, "accepted": 0, "fb_used": 0, "nans": 0}
    mpjpes = []

    for b in range(B):
        arrivals, st = simulate_adversarial_delivery(T, cfg, seed=7000 + b)
        for k in ("sent", "dropped", "reordered_rejected", "dupes_rejected"):
            tot_stats[k] += st[k]

        ll = float(ds_np["leg_len"][b])
        pkts = []
        for t in range(T):
            use_fb = (fb_thresh_m > 0.0) and (self_errs[b, t] > fb_thresh_m)
            if use_fb:
                dy_n = ((ds_np["root_y"][b, t] - ds_np["root_y"][b, max(0, t - 1)]) / DT) / ll
                p = pack_fallback_packet(
                    t, float(ds_np["root_x"][b, t]), float(ds_np["root_z"][b, t]), float(ds_np["root_yaw"][b, t]),
                    float(ds_np["root_y"][b, t] / ll), float(ds_np["v_fwd"][b, t] / ll),
                    float(ds_np["v_lat"][b, t] / ll), float(dy_n), float(ds_np["v_yaw"][b, t]),
                    ds_np["bone_dirs"][b, t],
                )
            else:
                p = pack_latent_packet(
                    t, lod, float(ds_np["root_x"][b, t]), float(ds_np["root_z"][b, t]), float(ds_np["root_yaw"][b, t]),
                    z_all_np[b, t], z_base=model_cpu.z_base, z_res=model_cpu.z_res,
                )
            pkts.append(p)

        last_seq = 0; dec_init = False
        h = torch.zeros(1, model_cpu.hidden_dim)
        z_c = torch.zeros(1, model_cpu.latent_dim)
        lod_oh = torch.zeros(1, NUM_LODS); lod_oh[0, lod] = 1.0
        x_s, z_s, yaw_s = 0.0, 0.0, 0.0
        vis_ex, vis_ez, vis_eyaw = 0.0, 0.0, 0.0
        ticks_since = 0.0; fb_w = 0.0
        fb_y, fb_vf, fb_vl, fb_vyaw = 1.05, 0.0, 0.0, 0.0
        fb_dirs = torch.zeros(1, NUM_BONES, 3)

        ep_j, ep_d, ep_y, ep_c, ep_fb = [], [], [], [], []
        for t in range(T):
            best_dec = None
            for srv_t in arrivals[t]:
                dec = unpack_packet(pkts[srv_t], z_base=model_cpu.z_base, z_res=model_cpu.z_res)
                if not dec_init:
                    last_seq = dec["tick_seq"]; best_dec = dec; tot_stats["accepted"] += 1; break
                else:
                    d = seq_delta_11b(dec["tick_seq"], last_seq)
                    if d > 0:
                        last_seq = dec["tick_seq"]; best_dec = dec; tot_stats["accepted"] += 1

            if not dec_init and best_dec is not None:
                dec_init = True
                x_s, z_s, yaw_s = best_dec["x"], best_dec["z"], best_dec["yaw"]
                if not best_dec["is_fallback"]:
                    z_c = torch.as_tensor(best_dec["z_q"], dtype=torch.float32).unsqueeze(0)
                    h = torch.tanh(model_cpu.init_h_fc2(torch.nn.functional.silu(model_cpu.init_h_fc1(torch.cat([z_c, lod_oh], dim=-1)))))
                else:
                    fb_w = 1.0; fb_y = best_dec["y_norm"]; fb_vf = best_dec["vf_norm"]; fb_vl = best_dec["vl_norm"]; fb_vyaw = best_dec["vyaw"]
                    fb_dirs = torch.as_tensor(best_dec["bone_dirs"], dtype=torch.float32).unsqueeze(0)
            else:
                ticks_since += 1.0
                age = torch.tensor([[min(ticks_since / 30.0, 2.0)]], dtype=torch.float32)
                h_pred = model_cpu.dyn_gru(torch.cat([z_c[:, :model_cpu.z_base], lod_oh, age], dim=-1), h)
                vf_n, vl_n, vy_p = model_cpu._decode_vel(h_pred)
                vf_e = (float(vf_n.item()) * (1.0 - fb_w) + fb_vf * fb_w) * ll
                vl_e = (float(vl_n.item()) * (1.0 - fb_w) + fb_vl * fb_w) * ll
                vy_e = float(vy_p.item()) * (1.0 - fb_w) + fb_vyaw * fb_w
                yaw_p = float(wrap_angle_np(yaw_s + vy_e * DT))
                x_p = x_s + (vf_e * np.sin(yaw_p) + vl_e * np.cos(yaw_p)) * DT
                z_p = z_s + (vf_e * np.cos(yaw_p) - vl_e * np.sin(yaw_p)) * DT
                xvp, zvp, yvp = x_p + vis_ex * 0.45, z_p + vis_ez * 0.45, float(wrap_angle_np(yaw_p + vis_eyaw * 0.45))

                if best_dec is not None:
                    ticks_since = 0.0
                    ax, az, ayaw = best_dec["x"], best_dec["z"], best_dec["yaw"]
                    if not best_dec["is_fallback"]:
                        zp = torch.as_tensor(best_dec["z_q"], dtype=torch.float32).unsqueeze(0)
                        h = model_cpu._assimilate_latent(h_pred, zp, lod_oh, age)
                        z_c = zp; fb_w *= 0.35
                    else:
                        tot_stats["fb_used"] += 1
                        fb_w = 1.0; fb_y = best_dec["y_norm"]; fb_vf = best_dec["vf_norm"]; fb_vl = best_dec["vl_norm"]; fb_vyaw = best_dec["vyaw"]
                        fb_dirs = torch.as_tensor(best_dec["bone_dirs"], dtype=torch.float32).unsqueeze(0)
                        h = model_cpu._assimilate_fallback(
                            h_pred, torch.tensor([fb_y]), torch.tensor([fb_vf]), torch.tensor([fb_vl]), torch.tensor([fb_vyaw]), fb_dirs
                        )
                    x_s, z_s, yaw_s = ax, az, ayaw
                    nex, nez, ney = xvp - ax, zvp - az, float(wrap_angle_np(yvp - ayaw))
                    em = float(np.hypot(nex, nez))
                    bk = 0.55 * float(np.clip((em - 0.035) / 0.25, 0.0, 1.0))
                    yk = 0.55 * float(np.clip((abs(ney) - 0.08) / 0.35, 0.0, 1.0))
                    vis_ex, vis_ez, vis_eyaw = nex * bk, nez * bk, ney * yk
                else:
                    h = h_pred; x_s, z_s, yaw_s = x_p, z_p, yaw_p
                    vis_ex *= 0.45; vis_ez *= 0.45; vis_eyaw *= 0.45; fb_w *= 0.75

            pose_age = torch.tensor([[min(ticks_since / 30.0, 2.0)]], dtype=torch.float32)
            yn_p, d_p, c_log = model_cpu._decode_pose(h, z_c, pose_age)
            ye = (float(yn_p.item()) * (1.0 - fb_w) + fb_y * fb_w) * ll
            dm = d_p * (1.0 - fb_w) + fb_dirs * fb_w
            dm = dm / torch.clamp(torch.linalg.norm(dm, dim=-1, keepdim=True), min=1e-6)
            yw_out = float(wrap_angle_np(yaw_s + vis_eyaw))
            j_pred = fk_from_bone_dirs_np(
                np.array([x_s + vis_ex], dtype=np.float32), np.array([z_s + vis_ez], dtype=np.float32),
                np.array([ye], dtype=np.float32), np.array([yw_out], dtype=np.float32),
                dm.numpy(), ds_np["rig_lengths"][b:b + 1],
            )[0]
            ep_j.append(j_pred); ep_d.append(dm[0].numpy()); ep_y.append(yw_out)
            ep_c.append(torch.sigmoid(c_log[0]).numpy()); ep_fb.append(fb_w)

        j_arr = torch.as_tensor(np.stack(ep_j)[None], dtype=torch.float32)
        d_arr = torch.as_tensor(np.stack(ep_d)[None], dtype=torch.float32)
        y_arr = torch.as_tensor(np.array(ep_y, dtype=np.float32)[None])
        c_arr = torch.as_tensor(np.stack(ep_c)[None], dtype=torch.float32)
        fb_arr = torch.as_tensor(np.array(ep_fb, dtype=np.float32)[None])
        if model_cpu.has_contact_head:
            j_arr, _ = apply_contact_locked_ik_torch(j_arr, d_arr, y_arr, torch.as_tensor(ds_np["rig_lengths"][b:b + 1]), c_arr, fb_weights=fb_arr)
        j_np = j_arr[0].numpy()
        if not np.all(np.isfinite(j_np)):
            tot_stats["nans"] += int((~np.isfinite(j_np)).sum())
        err = np.linalg.norm(j_np[10:] - ds_np["joints"][b, 10:], axis=-1).mean(axis=-1) * 100.0
        mpjpes.append(float(err.mean()))

    return {
        "mean_mpjpe_cm": round(float(np.mean(mpjpes)), 2),
        "p95_episode_cm": round(float(np.percentile(mpjpes, 95)), 2),
        "nan_count": tot_stats["nans"],
        "reordered_rejected": tot_stats["reordered_rejected"],
        "dupes_rejected": tot_stats["dupes_rejected"],
        "accepted_monotonic": tot_stats["accepted"],
        "fallbacks_used": tot_stats["fb_used"],
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running Publication-Grade Hardening, Ablation & Zero-Shot CMU Suite (SLDC v4) on {device} ===")

    all_clips = load_all_lafan1()
    subj5_clips = [c for c in all_clips if c["subject"] == "subject5"]
    subj5_id_clips = [c for c in subj5_clips if c["action_family"] not in OOD_HELD_OUT_ACTIONS]
    subj5_ood_clips = [c for c in subj5_clips if c["action_family"] in OOD_HELD_OUT_ACTIONS]

    test_ds = sample_windows_from_clips(subj5_clips, num_episodes=256, episode_len=200, seed=8080, compute_joints=True)
    test_gpu = to_gpu_v2(test_ds, device)
    B, T = test_ds["root_x"].shape

    m_v4 = load_sldc(os.path.join(ARTIFACTS_DIR, "sldc_v4_medium.pt"), device)
    m_v4_ood = load_sldc(os.path.join(ARTIFACTS_DIR, "sldc_v4_ood_holdout.pt"), device)
    m_v3 = load_sldc(os.path.join(ARTIFACTS_DIR, "sldc_v3_medium.pt"), device)
    m_small = load_sldc(os.path.join(ARTIFACTS_DIR, "sldc_v3_small.pt"), device)
    m_wide = load_sldc(os.path.join(ARTIFACTS_DIR, "sldc_v3_wide.pt"), device)
    m_stat = StatelessFSQv2(latent_dim=14).to(device).eval()
    m_stat.load_state_dict(torch.load(os.path.join(ARTIFACTS_DIR, "stateless_fsq_v2.pt"), map_location=device, weights_only=True))

    specs = make_lod_specs(m_v4.z_base, m_v4.z_res)
    pb0, wb0 = float(specs[0].payload_bytes()), float(specs[0].total_bytes())
    pb1, wb1 = float(specs[1].payload_bytes()), float(specs[1].total_bytes())
    pb2, wb2 = float(specs[2].payload_bytes()), float(specs[2].total_bytes())
    pb3, wb3 = float(specs[3].payload_bytes()), float(specs[3].total_bytes())

    results = {}

    # =========================================================================
    # PHASE 1: Rate-Distortion & 0-50% Loss Crossover (incl. Delta-Entropy SOTA!)
    # =========================================================================
    print("\n================ PHASE 1: LAFAN1 Subject 5 Rate-Distortion & Delta-Entropy Comparison (30% GE Loss) ================")
    m30_30 = generate_packet_mask(B, T, 0.30, "gilbert_elliott", 5.0, send_stride=1, seed=101)
    m30_15 = generate_packet_mask(B, T, 0.30, "gilbert_elliott", 5.0, send_stride=2, seed=102)
    m30_10 = generate_packet_mask(B, T, 0.30, "gilbert_elliott", 5.0, send_stride=3, seed=103)

    p1_table = []

    def add_p1(name: str, family: str, payload_b: float, wire_b: float, hz: float, pred: Dict[str, np.ndarray]):
        met = compute_metrics_v2(test_ds, pred)
        br_pay = kbps(payload_b, hz)
        br_wire = kbps(wire_b, hz)
        row = {
            "name": name, "family": family,
            "payload_bytes": round(payload_b, 2), "wire_bytes": round(wire_b, 2), "hz": hz,
            "payload_kbps": round(br_pay, 3), "wire_kbps": round(br_wire, 3),
            **{k: round(v, 3) for k, v in met.items()},
        }
        p1_table.append(row)
        print(
            f"  {name:40s} | {br_pay:6.2f}k ({br_wire:6.2f}k wire) "
            f"| MPJPE={met['mpjpe_cm']:5.2f}cm (p95={met['p95_cm']:5.1f}, p99={met['p99_cm']:5.1f}) "
            f"| Jerk={met['jerk_ratio']:.2f}x | Skate={met['foot_skate_cmps']:5.1f}cm/s"
        )

    add_p1("Raw-Matrices ZOH (816B @30Hz)", "Raw", BYTES_RAW_MATRICES, BYTES_RAW_MATRICES, 30.0, evaluate_raw_zoh_v2(test_ds, m30_30))
    add_p1("Quat/Oct Linear-DR (69B @30Hz)", "Classical", BYTES_QUAT_POSE_DR, BYTES_QUAT_POSE_DR, 30.0, evaluate_classical_dr_v2(test_ds, m30_30, curvilinear=False))
    add_p1("Compact Curv-DR (36B @30Hz)", "Classical-Strong", BYTES_COMPACT_POSE_DR, 38.0, 30.0, evaluate_classical_dr_v2(test_ds, m30_30, curvilinear=True))
    add_p1("Compact Curv-DR (36B @10Hz)", "Classical-Strong", BYTES_COMPACT_POSE_DR, 38.0, 10.0, evaluate_classical_dr_v2(test_ds, m30_10, curvilinear=True))

    p_gop, b_gop = evaluate_delta_entropy_dr_v2(test_ds, m30_30, mode="broadcast_gop", gop_len=15)
    p_ack, b_ack = evaluate_delta_entropy_dr_v2(test_ds, m30_30, mode="unicast_rtt_ack", rtt_ticks=2)
    add_p1(f"Broadcast GOP-15 Delta-Entropy ({b_gop:.1f}B)", "Delta-Entropy", b_gop - 2.0, b_gop, 30.0, p_gop)
    add_p1(f"Unicast 66ms-ACK Delta-Entropy ({b_ack:.1f}B)", "Delta-Entropy", b_ack - 2.0, b_ack, 30.0, p_ack)

    with torch.no_grad():
        st30 = {k: v.cpu().numpy() for k, v in m_stat.evaluate_rollout(test_gpu, torch.as_tensor(m30_30, device=device), lod=0).items()}
        st10 = {k: v.cpu().numpy() for k, v in m_stat.evaluate_rollout(test_gpu, torch.as_tensor(m30_10, device=device), lod=0).items()}
    add_p1("Stateless FSQ-AE (12B @30Hz)", "Ablation", 12.0, 14.0, 30.0, st30)
    add_p1("Stateless FSQ-AE (12B @10Hz)", "Ablation", 12.0, 14.0, 10.0, st10)

    add_p1("SLDCv3-Small  H64  LOD0 (21B @10Hz)", "Capacity", pb0, wb0, 10.0, run_sldc(m_small, test_gpu, m30_10, lod=0, enable_contact_ik=False)[0])
    add_p1("SLDCv4-Medium H96  LOD0 (21B @30Hz)", "SLDC", pb0, wb0, 30.0, run_sldc(m_v4, test_gpu, m30_30, lod=0, enable_contact_ik=True)[0])
    add_p1("SLDCv4-Medium H96  LOD0 (21B @15Hz)", "SLDC", pb0, wb0, 15.0, run_sldc(m_v4, test_gpu, m30_15, lod=0, enable_contact_ik=True)[0])
    add_p1("SLDCv4-Medium H96  LOD0 (21B @10Hz)", "SLDC", pb0, wb0, 10.0, run_sldc(m_v4, test_gpu, m30_10, lod=0, enable_contact_ik=True)[0])
    add_p1("SLDCv4-Medium H96  LOD1 (13B @10Hz)", "SLDC", pb1, wb1, 10.0, run_sldc(m_v4, test_gpu, m30_10, lod=1, enable_contact_ik=True)[0])
    add_p1("SLDCv4-Medium H96  LOD2 (8B  @10Hz)", "SLDC", pb2, wb2, 10.0, run_sldc(m_v4, test_gpu, m30_10, lod=2, enable_contact_ik=True)[0])
    add_p1("SLDCv4-Medium H96  LOD3 (5B  @10Hz)", "SLDC", pb3, wb3, 10.0, run_sldc(m_v4, test_gpu, m30_10, lod=3, enable_contact_ik=True)[0])
    add_p1("SLDCv3-Wide   H128 LOD0 (21B @10Hz)", "Capacity", pb0, wb0, 10.0, run_sldc(m_wide, test_gpu, m30_10, lod=0, enable_contact_ik=False)[0])

    # High-Dynamic Top-50% Speed LAFAN1 Subject 5 Episodes
    spd_ep = np.hypot(test_ds["v_fwd"], test_ds["v_lat"]).mean(axis=1)
    hi_mask = spd_ep >= np.percentile(spd_ep, 50)
    hi_ds = {k: (v[hi_mask] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == B else v) for k, v in test_ds.items()}
    hi_gpu = to_gpu_v2(hi_ds, device)
    hi_curv30 = compute_metrics_v2(hi_ds, evaluate_classical_dr_v2(hi_ds, m30_30[hi_mask], curvilinear=True))
    hi_curv10 = compute_metrics_v2(hi_ds, evaluate_classical_dr_v2(hi_ds, m30_10[hi_mask], curvilinear=True))
    hi_sldc30 = compute_metrics_v2(hi_ds, run_sldc(m_v4, hi_gpu, m30_30[hi_mask], lod=0, enable_contact_ik=True)[0])
    hi_sldc10 = compute_metrics_v2(hi_ds, run_sldc(m_v4, hi_gpu, m30_10[hi_mask], lod=0, enable_contact_ik=True)[0])
    print("\n--- High-Dynamic Top-50% Speed LAFAN1 Subject 5 Episodes (30% GE Bursty Loss) ---")
    for lbl, mm in [
        ("Curv-DR @30Hz (8.64k)", hi_curv30), ("Curv-DR @10Hz (2.88k)", hi_curv10),
        ("SLDCv4  @30Hz (5.04k)", hi_sldc30), ("SLDCv4  @10Hz (1.68k)", hi_sldc10),
    ]:
        print(f"  {lbl:24s} | MPJPE={mm['mpjpe_cm']:4.2f}cm (p95={mm['p95_cm']:4.1f}) | Jerk={mm['jerk_ratio']:.2f}x | Skate={mm['foot_skate_cmps']:5.1f}cm/s")

    # 0% -> 50% Packet Loss Crossover Sweep (incl. Broadcast-GOP15 & Unicast-ACK66ms Delta-Entropy!)
    print("\n--- Phase 1: 0% -> 50% Bursty Packet Loss Crossover Sweep (LAFAN1 Subject 5) ---")
    loss_sweep = []
    for lr in [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]:
        m30 = generate_packet_mask(B, T, lr, "gilbert_elliott", 5.0, 1, seed=200 + int(lr * 100))
        m10 = generate_packet_mask(B, T, lr, "gilbert_elliott", 5.0, 3, seed=300 + int(lr * 100))
        pgop_l, bgop_l = evaluate_delta_entropy_dr_v2(test_ds, m30, mode="broadcast_gop", gop_len=15)
        pack_l, back_l = evaluate_delta_entropy_dr_v2(test_ds, m30, mode="unicast_rtt_ack", rtt_ticks=2)
        row_l = {"loss_pct": int(lr * 100)}
        for k, pr, wb in [
            ("raw_zoh_30hz", evaluate_raw_zoh_v2(test_ds, m30), 816.0),
            ("delta_gop15_30hz", pgop_l, bgop_l),
            ("delta_ack_30hz", pack_l, back_l),
            ("curv_dr_30hz", evaluate_classical_dr_v2(test_ds, m30, curvilinear=True), 38.0),
            ("curv_dr_10hz", evaluate_classical_dr_v2(test_ds, m10, curvilinear=True), 38.0),
            ("stateless_30hz", {kk: vv.cpu().numpy() for kk, vv in m_stat.evaluate_rollout(test_gpu, torch.as_tensor(m30, device=device), lod=0).items()}, 14.0),
            ("sldc_v4_30hz", run_sldc(m_v4, test_gpu, m30, lod=0, enable_contact_ik=True)[0], wb0),
            ("sldc_v4_10hz", run_sldc(m_v4, test_gpu, m10, lod=0, enable_contact_ik=True)[0], wb0),
        ]:
            mm = compute_metrics_v2(test_ds, pr)
            row_l[k] = {
                "mpjpe_cm": round(mm["mpjpe_cm"], 2), "p95_cm": round(mm["p95_cm"], 2),
                "skate_cmps": round(mm["foot_skate_cmps"], 1), "wire_bytes": round(wb, 1),
            }
        loss_sweep.append(row_l)
        print(
            f"  Loss={row_l['loss_pct']:2d}% | GOP15-Delta(23B)={row_l['delta_gop15_30hz']['mpjpe_cm']:5.2f}cm "
            f"| ACK-Delta({row_l['delta_ack_30hz']['wire_bytes']:.0f}B)={row_l['delta_ack_30hz']['mpjpe_cm']:4.2f}cm "
            f"| CurvDR@30Hz={row_l['curv_dr_30hz']['mpjpe_cm']:4.2f}cm "
            f"| SLDCv4@30Hz(23B)={row_l['sldc_v4_30hz']['mpjpe_cm']:4.2f}cm (sk={row_l['sldc_v4_30hz']['skate_cmps']:4.1f}) "
            f"| SLDCv4@10Hz(1.8k)={row_l['sldc_v4_10hz']['mpjpe_cm']:4.2f}cm (sk={row_l['sldc_v4_10hz']['skate_cmps']:4.1f})"
        )

    # =========================================================================
    # FORMAL COMPONENT ABLATION STUDY (LAFAN1 Subject 5 @ 30% GE Bursty Loss)
    # =========================================================================
    print("\n================ FORMAL COMPONENT ABLATION STUDY (LAFAN1 Subject 5, 30% GE Loss) ================")
    v4_30_raw, _ = run_sldc(m_v4, test_gpu, m30_30, lod=0, enable_contact_ik=False)
    v4_10_raw, _ = run_sldc(m_v4, test_gpu, m30_10, lod=0, enable_contact_ik=False)
    v4_30_ik, _ = run_sldc(m_v4, test_gpu, m30_30, lod=0, enable_contact_ik=True)
    v4_10_ik, _ = run_sldc(m_v4, test_gpu, m30_10, lod=0, enable_contact_ik=True)

    # Post-hoc kinematic heuristic IK ablation on v4 raw output!
    with torch.no_grad():
        c_heur_30 = torch.as_tensor(compute_posthoc_kinematic_contact_np(v4_30_raw["joints"], test_ds["leg_len"]), device=device)
        j_h30, d_h30 = apply_contact_locked_ik_torch(
            torch.as_tensor(v4_30_raw["joints"], device=device), torch.as_tensor(v4_30_raw["bone_dirs"], device=device),
            torch.as_tensor(v4_30_raw["root_yaw"], device=device), test_gpu["rig_lengths"], c_heur_30,
        )
        v4_30_heur_ik = dict(v4_30_raw, joints=j_h30.cpu().numpy(), bone_dirs=d_h30.cpu().numpy())

        c_heur_10 = torch.as_tensor(compute_posthoc_kinematic_contact_np(v4_10_raw["joints"], test_ds["leg_len"]), device=device)
        j_h10, d_h10 = apply_contact_locked_ik_torch(
            torch.as_tensor(v4_10_raw["joints"], device=device), torch.as_tensor(v4_10_raw["bone_dirs"], device=device),
            torch.as_tensor(v4_10_raw["root_yaw"], device=device), test_gpu["rig_lengths"], c_heur_10,
        )
        v4_10_heur_ik = dict(v4_10_raw, joints=j_h10.cpu().numpy(), bone_dirs=d_h10.cpu().numpy())

        # Compute exact learned contact classification accuracy under 30% bursty loss!
        gt_c_test = compute_gt_foot_contacts_torch(torch.as_tensor(test_ds["joints"], device=device), test_gpu["leg_len"]).cpu().numpy()
        c_acc_30 = float(((1.0 / (1.0 + np.exp(-v4_30_raw["contact_logits"][:, 10:])) > 0.5) == (gt_c_test[:, 10:] > 0.5)).mean() * 100.0)
        c_acc_10 = float(((1.0 / (1.0 + np.exp(-v4_10_raw["contact_logits"][:, 10:])) > 0.5) == (gt_c_test[:, 10:] > 0.5)).mean() * 100.0)

    v3_30, _ = run_sldc(m_v3, test_gpu, m30_30, lod=0, enable_contact_ik=False)
    v3_10, _ = run_sldc(m_v3, test_gpu, m30_10, lod=0, enable_contact_ik=False)

    ablation_rows = []
    for variant, pr30, pr10 in [
        ("A0: Stateless FSQ-AE (no dynamics)", st30, st10),
        ("A1: SLDC v3 (2-Stage ResFSQ, uniform loss)", v3_30, v3_10),
        ("A2: SLDC v4 Raw (+EE-Weighted Loss, IK OFF)", v4_30_raw, v4_10_raw),
        ("A3: SLDC v4 + Post-Hoc Heuristic 2-Bone IK", v4_30_heur_ik, v4_10_heur_ik),
        ("A4: SLDC v4 + Learned Contact-Intent 2-Bone IK (Full)", v4_30_ik, v4_10_ik),
    ]:
        m3 = compute_metrics_v2(test_ds, pr30)
        m1 = compute_metrics_v2(test_ds, pr10)
        # End-effector (Hands+Feet) MPJPE
        ee_idx = [7, 10, 13, 16]
        ee30 = float(np.linalg.norm(pr30["joints"][:, 10:, ee_idx] - test_ds["joints"][:, 10:, ee_idx], axis=-1).mean() * 100.0)
        row_a = {
            "variant": variant,
            "mpjpe_30hz": round(m3["mpjpe_cm"], 2), "p95_30hz": round(m3["p95_cm"], 1),
            "ee_30hz": round(ee30, 2), "skate_30hz": round(m3["foot_skate_cmps"], 1),
            "mpjpe_10hz": round(m1["mpjpe_cm"], 2), "skate_10hz": round(m1["foot_skate_cmps"], 1),
        }
        ablation_rows.append(row_a)
        print(
            f"  {variant:54s} | 30Hz: MPJPE={row_a['mpjpe_30hz']:4.2f}cm (EE={row_a['ee_30hz']:4.2f}, p95={row_a['p95_30hz']:4.1f}, Skate={row_a['skate_30hz']:5.1f}) "
            f"| 10Hz: MPJPE={row_a['mpjpe_10hz']:4.2f}cm (Skate={row_a['skate_10hz']:5.1f})"
        )
    print(f"  Learned Contact-Intent Accuracy under 30% GE Loss: 30Hz = {c_acc_30:.1f}% | 10Hz = {c_acc_10:.1f}%")

    # =========================================================================
    # ZERO-SHOT CROSS-DATASET TRANSFER: OFFICIAL CMU MOCAP (ZERO FINE-TUNING!)
    # =========================================================================
    print("\n================ ZERO-SHOT CROSS-DATASET TRANSFER: OFFICIAL CMU MOCAP (0% Fine-Tuning) ================")
    cmu_clips = load_cmu_zeroshot()
    cmu_ds = sample_windows_from_clips(cmu_clips, num_episodes=128, episode_len=180, seed=4242, compute_joints=True)
    cmu_gpu = to_gpu_v2(cmu_ds, device)
    cmu_m30 = generate_packet_mask(128, 180, 0.30, "gilbert_elliott", 5.0, 1, seed=101)
    cmu_m10 = generate_packet_mask(128, 180, 0.30, "gilbert_elliott", 5.0, 3, seed=103)

    cmu_rows = []
    cmu_gop, cmu_bgop = evaluate_delta_entropy_dr_v2(cmu_ds, cmu_m30, mode="broadcast_gop", gop_len=15)
    cmu_v4_30_raw, _ = run_sldc(m_v4, cmu_gpu, cmu_m30, lod=0, enable_contact_ik=False)
    cmu_v4_30_ik, _ = run_sldc(m_v4, cmu_gpu, cmu_m30, lod=0, enable_contact_ik=True)
    cmu_v4_30_hyb, cmu_fb_pct = run_sldc(m_v4, cmu_gpu, cmu_m30, lod=0, fb_thresh_m=0.065, enable_contact_ik=True)
    cmu_v4_10_ik, _ = run_sldc(m_v4, cmu_gpu, cmu_m10, lod=0, enable_contact_ik=True)
    cmu_v4_cl, _ = run_sldc(m_v4, cmu_gpu, np.ones((128, 180), dtype=bool), lod=0, enable_contact_ik=True)

    gt_c_cmu = compute_gt_foot_contacts_torch(torch.as_tensor(cmu_ds["joints"], device=device), cmu_gpu["leg_len"]).cpu().numpy()
    cmu_c_acc = float(((1.0 / (1.0 + np.exp(-cmu_v4_30_raw["contact_logits"][:, 10:])) > 0.5) == (gt_c_cmu[:, 10:] > 0.5)).mean() * 100.0)

    for lbl, pr, fb_p, br_k in [
        ("CMU Broadcast-GOP15 Delta (23B @30Hz)", cmu_gop, 0.0, kbps(cmu_bgop, 30.0)),
        ("CMU Curv-DR (36B @30Hz)", evaluate_classical_dr_v2(cmu_ds, cmu_m30, curvilinear=True), 0.0, 8.64),
        ("CMU Curv-DR (36B @10Hz)", evaluate_classical_dr_v2(cmu_ds, cmu_m10, curvilinear=True), 0.0, 2.88),
        ("CMU SLDCv4 Clean 0% (Zero-Shot)", cmu_v4_cl, 0.0, 5.04),
        ("CMU SLDCv4 @30Hz Raw (Zero-Shot)", cmu_v4_30_raw, 0.0, 5.04),
        ("CMU SLDCv4 @30Hz +ContactIK (Zero-Shot)", cmu_v4_30_ik, 0.0, 5.04),
        ("CMU SLDCv4 @30Hz Hybrid+IK (Zero-Shot)", cmu_v4_30_hyb, cmu_fb_pct, kbps((1 - cmu_fb_pct/100)*wb0 + (cmu_fb_pct/100)*45.0, 30.0)),
        ("CMU SLDCv4 @10Hz +ContactIK (Zero-Shot)", cmu_v4_10_ik, 0.0, 1.68),
    ]:
        mm = compute_metrics_v2(cmu_ds, pr)
        r = {
            "name": lbl, "kbps": round(br_k, 2), "fallback_pct": round(fb_p, 1),
            "mpjpe_cm": round(mm["mpjpe_cm"], 2), "p95_cm": round(mm["p95_cm"], 1),
            "p99_cm": round(mm["p99_cm"], 1), "skate_cmps": round(mm["foot_skate_cmps"], 1),
        }
        cmu_rows.append(r)
        print(f"  {lbl:42s} | {br_k:5.2f}k | MPJPE={r['mpjpe_cm']:5.2f}cm (p95={r['p95_cm']:4.1f}, p99={r['p99_cm']:5.1f}) | Skate={r['skate_cmps']:5.1f}cm/s | fb={fb_p:.1f}%")
    print(f"  Zero-Shot CMU Contact-Intent Accuracy (trained ONLY on LAFAN1): {cmu_c_acc:.1f}% (GT Skate={compute_metrics_v2(cmu_ds, cmu_v4_30_ik)['gt_foot_skate_cmps']:.1f}cm/s)")

    results["phase1_lafan1"] = {
        "rate_distortion_ge30": p1_table,
        "loss_sweep": loss_sweep,
        "high_dynamic_top50": {
            "curv_dr_30hz": {k: round(v, 2) for k, v in hi_curv30.items()},
            "curv_dr_10hz": {k: round(v, 2) for k, v in hi_curv10.items()},
            "sldc_med_30hz": {k: round(v, 2) for k, v in hi_sldc30.items()},
            "sldc_med_10hz": {k: round(v, 2) for k, v in hi_sldc10.items()},
        },
        "capacity_params": {
            "small": parameter_audit(m_small),
            "medium": parameter_audit(m_v4),
            "wide": parameter_audit(m_wide),
        },
    }
    results["ablation_study"] = {
        "rows": ablation_rows,
        "contact_acc_30hz_pct": round(c_acc_30, 1),
        "contact_acc_10hz_pct": round(c_acc_10, 1),
    }
    results["zeroshot_cmu"] = {
        "num_clips": len(cmu_clips),
        "total_frames_30hz": sum(c["num_frames"] for c in cmu_clips),
        "contact_acc_30hz_pct": round(cmu_c_acc, 1),
        "rows": cmu_rows,
    }

    # =========================================================================
    # PHASE 2: Leave-Actions-Out OOD Safety & 1-Bit Hybrid Fallback
    # =========================================================================
    print(f"\n================ PHASE 2: OOD Safety (Held-Out Actions: {OOD_HELD_OUT_ACTIONS}) & Hybrid Fallback ================")
    id_ds = sample_windows_from_clips(subj5_id_clips, num_episodes=128, episode_len=180, seed=401, compute_joints=True)
    ood_ds = sample_windows_from_clips(subj5_ood_clips, num_episodes=128, episode_len=180, seed=402, compute_joints=True)
    id_gpu = to_gpu_v2(id_ds, device); ood_gpu = to_gpu_v2(ood_ds, device)
    m_id_30 = generate_packet_mask(128, 180, 0.30, "gilbert_elliott", 5.0, 1, seed=410)
    m_ood_30 = generate_packet_mask(128, 180, 0.30, "gilbert_elliott", 5.0, 1, seed=411)

    with torch.no_grad():
        f_id = build_local_features_v2(id_gpu["v_fwd"], id_gpu["v_lat"], id_gpu["v_yaw"], id_gpu["root_y"], id_gpu["bone_dirs"], id_gpu["leg_len"])
        z_id = m_v4_ood.encode_sequence(build_causal_windows_v2(f_id), f_id, lod=0)
        se_id = m_v4_ood.encoder_local_self_error_m(z_id, id_gpu["root_y"], id_gpu["bone_dirs"], id_gpu["rig_lengths"], id_gpu["leg_len"], lod=0).cpu().numpy()
        tau_m = float(np.percentile(se_id[:, 10:], 96.5))

    p2_res = {"held_out_actions": list(OOD_HELD_OUT_ACTIONS), "calibrated_tau_cm": round(tau_m * 100.0, 2)}
    for split_name, ds_s, gpu_s, mk_s in [
        ("in_distribution", id_ds, id_gpu, m_id_30),
        ("ood_unseen_actions", ood_ds, ood_gpu, m_ood_30),
    ]:
        cls_dr = compute_metrics_v2(ds_s, evaluate_classical_dr_v2(ds_s, mk_s, curvilinear=True))
        pure_pred, _ = run_sldc(m_v4_ood, gpu_s, mk_s, lod=0, fb_thresh_m=0.0, enable_contact_ik=True)
        pure_m = compute_metrics_v2(ds_s, pure_pred)
        hyb_pred, fb_pct = run_sldc(m_v4_ood, gpu_s, mk_s, lod=0, fb_thresh_m=tau_m, enable_contact_ik=True)
        hyb_m = compute_metrics_v2(ds_s, hyb_pred)
        eff_bpp = (1.0 - fb_pct / 100.0) * wb0 + (fb_pct / 100.0) * FALLBACK_TOTAL_BYTES
        p2_res[split_name] = {
            "classical_curv_dr_30hz": {k: round(v, 2) for k, v in cls_dr.items()},
            "pure_sldc_no_fallback": {k: round(v, 2) for k, v in pure_m.items()},
            "hybrid_sldc_gated": {
                **{k: round(v, 2) for k, v in hyb_m.items()},
                "fallback_trigger_pct": round(fb_pct, 2),
                "avg_wire_bytes": round(eff_bpp, 2),
                "avg_wire_kbps": round(kbps(eff_bpp, 30.0), 2),
            },
        }
        print(
            f"  [{split_name:18s} | tau={tau_m*100:.2f}cm] "
            f"Classical(p99={cls_dr['p99_cm']:5.1f}, avg={cls_dr['mpjpe_cm']:4.2f}) | "
            f"Pure-SLDC(p99={pure_m['p99_cm']:5.1f}, avg={pure_m['mpjpe_cm']:4.2f}) | "
            f"Hybrid-SLDC(p99={hyb_m['p99_cm']:5.1f}, avg={hyb_m['mpjpe_cm']:4.2f}, fb={fb_pct:4.1f}%, {eff_bpp:.1f}B/pkt)"
        )
    results["phase2_ood_hybrid"] = p2_res

    # =========================================================================
    # PHASE 3: Responsiveness (Time-to-Converge ms) & Foot-Skate Realism
    # =========================================================================
    print("\n================ PHASE 3: Time-to-Converge (500ms Blackout & 180-deg Juke) & Foot-Skate ================")
    m_bo = generate_packet_mask(B, T, 0.30, "gilbert_elliott", 5.0, 1, blackout_window=(75, 90), seed=501)
    evt_bo = np.full(B, 90, dtype=np.int64)
    bo_curv = evaluate_classical_dr_v2(test_ds, m_bo, curvilinear=True)
    bo_sldc, _ = run_sldc(m_v4, test_gpu, m_bo, lod=0, fb_thresh_m=0.0, enable_contact_ik=True)
    ttc_bo_curv_5 = compute_time_to_converge_ms(test_ds["joints"], bo_curv["joints"], evt_bo, thresh_cm=5.0)
    ttc_bo_sldc_5 = compute_time_to_converge_ms(test_ds["joints"], bo_sldc["joints"], evt_bo, thresh_cm=5.0)
    rttc_bo_curv = compute_root_ttc_ms(test_ds, bo_curv, evt_bo, thresh_cm=5.0)
    rttc_bo_sldc = compute_root_ttc_ms(test_ds, bo_sldc, evt_bo, thresh_cm=5.0)

    juke_ds = inject_180_juke_on_lafan(test_ds, juke_tick=80, seed=999)
    juke_gpu = to_gpu_v2(juke_ds, device)
    m_jk = generate_packet_mask(B, T, 0.30, "gilbert_elliott", 5.0, 1, seed=502)
    evt_jk = np.full(B, 80, dtype=np.int64)
    jk_curv = evaluate_classical_dr_v2(juke_ds, m_jk, curvilinear=True)
    jk_sldc, _ = run_sldc(m_v4, juke_gpu, m_jk, lod=0, fb_thresh_m=0.0, enable_contact_ik=True)
    ttc_jk_curv_5 = compute_time_to_converge_ms(juke_ds["joints"], jk_curv["joints"], evt_jk, thresh_cm=5.0)
    ttc_jk_sldc_5 = compute_time_to_converge_ms(juke_ds["joints"], jk_sldc["joints"], evt_jk, thresh_cm=5.0)
    rttc_jk_curv = compute_root_ttc_ms(juke_ds, jk_curv, evt_jk, thresh_cm=5.0)
    rttc_jk_sldc = compute_root_ttc_ms(juke_ds, jk_sldc, evt_jk, thresh_cm=5.0)

    print(f"  500ms Blackout 17-Joint (<5cm): Curv-DR@30Hz = {ttc_bo_curv_5['mean_ttc_ms']:5.1f}ms (med {ttc_bo_curv_5['median_ttc_ms']:.0f}ms, peak {ttc_bo_curv_5['mean_peak_cm']}cm) "
          f"| SLDCv4@30Hz = {ttc_bo_sldc_5['mean_ttc_ms']:5.1f}ms (med {ttc_bo_sldc_5['median_ttc_ms']:.0f}ms, peak {ttc_bo_sldc_5['mean_peak_cm']}cm)")
    print(f"  500ms Blackout Root-XZ  (<5cm): Curv-DR@30Hz = {rttc_bo_curv['mean_ttc_ms']:5.1f}ms | SLDCv4@30Hz = {rttc_bo_sldc['mean_ttc_ms']:5.1f}ms")
    print(f"  180-deg Juke  17-Joint (<5cm):  Curv-DR@30Hz = {ttc_jk_curv_5['mean_ttc_ms']:5.1f}ms (med {ttc_jk_curv_5['median_ttc_ms']:.0f}ms, peak {ttc_jk_curv_5['mean_peak_cm']}cm) "
          f"| SLDCv4@30Hz = {ttc_jk_sldc_5['mean_ttc_ms']:5.1f}ms (med {ttc_jk_sldc_5['median_ttc_ms']:.0f}ms, peak {ttc_jk_sldc_5['mean_peak_cm']}cm)")
    print(f"  180-deg Juke  Root-XZ  (<5cm):  Curv-DR@30Hz = {rttc_jk_curv['mean_ttc_ms']:5.1f}ms | SLDCv4@30Hz = {rttc_jk_sldc['mean_ttc_ms']:5.1f}ms")

    skate_summary = {r["name"]: r["foot_skate_cmps"] for r in p1_table if r["hz"] in (30.0, 10.0)}
    skate_summary["Ground_Truth_Human"] = p1_table[0]["gt_foot_skate_cmps"]
    results["phase3_responsiveness_realism"] = {
        "blackout_500ms_ttc_5cm": {"curv_dr_30hz": ttc_bo_curv_5, "sldc_med_30hz": ttc_bo_sldc_5},
        "blackout_500ms_root_ttc_5cm": {"curv_dr_30hz": rttc_bo_curv, "sldc_med_30hz": rttc_bo_sldc},
        "juke_180deg_ttc_5cm": {"curv_dr_30hz": ttc_jk_curv_5, "sldc_med_30hz": ttc_jk_sldc_5},
        "juke_180deg_root_ttc_5cm": {"curv_dr_30hz": rttc_jk_curv, "sldc_med_30hz": rttc_jk_sldc},
        "foot_skate_cmps_ge30": skate_summary,
    }

    # =========================================================================
    # PHASE 4: Adversarial Binary UDP & Cross-Rig Generalization (with Contact-IK!)
    # =========================================================================
    print("\n================ PHASE 4: Adversarial UDP Impairments & Cross-Rig Generalization ================")
    adv_ds = sample_windows_from_clips(subj5_clips, num_episodes=48, episode_len=200, seed=601, compute_joints=True)
    adv_cfg = AdversarialChannelConfig(
        loss_rate=0.30, mean_burst_len=5.0, send_stride=1,
        base_delay_ticks=1, jitter_spike_prob=0.18, max_jitter_ticks=4,
        duplicate_prob=0.08, blackout_window=(90, 135),
    )
    adv_res = run_adversarial_binary_stream_eval(m_v4, adv_ds, adv_cfg, lod=0, fb_thresh_m=tau_m)
    m_v4.to(device)
    print(f"  Adversarial UDP (30% GE + 20-150ms jitter + reorder + 8% dupes + 1.5s blackout): {adv_res}")

    rig_variants = [
        ("0.70x Short/Child Rig", 0.70, 0.70, 0.70),
        ("1.00x Adult Subject 5", 1.00, 1.00, 1.00),
        ("1.35x Tall Giant Rig",  1.35, 1.35, 1.35),
        ("Asymmetric Mech (1.45x Arms / 0.80x Legs)", 1.45, 0.80, 1.15),
    ]
    cross_rig_rows = []
    cr_base = sample_windows_from_clips(subj5_clips, num_episodes=128, episode_len=180, seed=650, compute_joints=True)
    cr_mask = generate_packet_mask(128, 180, 0.30, "gilbert_elliott", 5.0, 1, seed=651)
    for rname, am, lm, tm in rig_variants:
        vr = make_cross_rig_variant(cr_base, am, lm, tm)
        vr_gpu = to_gpu_v2(vr, device)
        pr_sldc, _ = run_sldc(m_v4, vr_gpu, cr_mask, lod=0, enable_contact_ik=True)
        pr_curv = evaluate_classical_dr_v2(vr, cr_mask, curvilinear=True)
        ms = compute_metrics_v2(vr, pr_sldc)
        mc = compute_metrics_v2(vr, pr_curv)
        bone_err_mm = 0.0
        for c in range(1, 17):
            p = CANONICAL_PARENTS[c]
            bl = np.linalg.norm(pr_sldc["joints"][:, :, c] - pr_sldc["joints"][:, :, p], axis=-1)
            bone_err_mm = max(bone_err_mm, float(np.abs(bl - vr["rig_lengths"][:, None, c - 1]).max() * 1000.0))
        row_cr = {
            "rig_name": rname,
            "leg_len_m": round(float(vr["leg_len"].mean()), 3),
            "sldc_mpjpe_cm": round(ms["mpjpe_cm"], 2),
            "curv_dr_mpjpe_cm": round(mc["mpjpe_cm"], 2),
            "sldc_skate_cmps": round(ms["foot_skate_cmps"], 1),
            "curv_skate_cmps": round(mc["foot_skate_cmps"], 1),
            "max_bone_len_err_mm": round(bone_err_mm, 5),
        }
        cross_rig_rows.append(row_cr)
        print(
            f"  Cross-Rig [{rname:42s}] | SLDCv4={row_cr['sldc_mpjpe_cm']:4.2f}cm vs Curv-DR={row_cr['curv_dr_mpjpe_cm']:4.2f}cm "
            f"| Skate={row_cr['sldc_skate_cmps']:4.1f} vs {row_cr['curv_skate_cmps']:4.1f}cm/s | MaxBoneErr={row_cr['max_bone_len_err_mm']:.4f}mm"
        )

    results["phase4_adversarial_and_cross_rig"] = {
        "adversarial_udp_binary": adv_res,
        "cross_rig_table": cross_rig_rows,
    }

    out_path = os.path.join(ARTIFACTS_DIR, "hardening_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Publication-Grade SLDC v4 Evaluation Suite -> {out_path}")


if __name__ == "__main__":
    main()
