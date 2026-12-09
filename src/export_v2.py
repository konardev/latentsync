"""
Export trained PyTorch SLDC v4 (2-Stage ResFSQ + Learned Foot-Contact Head + Analytical 2-Bone Leg IK) to:
  1. Binary SLDCW v3 weights blob (.sldcw) for zero-dependency Native Rust / C-ABI / WASM
  2. Binary PyTorch parity fixture (v2_parity_fixture.bin) on real LAFAN1 Subject 5
     with 30% bursty loss, custom 1.25x cross-rig, OOD fallbacks, AND active Contact-Locked 2-Bone Leg IK
     to verify < 0.001 cm 3-way parity across PyTorch <-> Native AVX-512 <-> Standalone WASM!
"""

from __future__ import annotations

import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

from channel import ANCHOR_LOD0, ANCHOR_LOD1, ANCHOR_LOD2, generate_packet_mask, quantize_anchor_torch
from lafan1_ingest import (
    DT,
    NUM_BONES,
    fk_from_bone_dirs_torch,
    load_all_lafan1,
    sample_windows_from_clips,
    wrap_angle_torch,
)
from model_v2 import SLDCv2, apply_contact_locked_ik_torch, build_causal_windows_v2, build_local_features_v2
from wire_v2 import NUM_LODS, pack_fallback_packet, unpack_packet

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")
SLDCW_MAGIC = b"SLDCW\0\x03\0"


def export_sldcw(model: SLDCv2, out_path: str) -> int:
    """Serialize SLDC v4 weights in exact deterministic order matching weights.rs."""
    assert model.has_contact_head, "SLDCW v3 requires has_contact_head=True"
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    buf = bytearray()
    buf.extend(SLDCW_MAGIC)
    buf.extend(struct.pack(
        "<10I",
        model.z_base,
        model.z_res,
        model.hidden_dim,
        model.enc_h1,
        model.enc_h2,
        model.res_h1,
        model.res_h2,
        model.pose_mid,
        model.assim_mid,
        model.vel_mid,
    ))

    def write_arr(arr: np.ndarray):
        buf.extend(np.ascontiguousarray(arr, dtype="<f4").tobytes())

    def write_linear(prefix: str):
        write_arr(sd[prefix + ".weight"])
        write_arr(sd[prefix + ".bias"])

    write_linear("enc_fc1")
    write_arr(sd["enc_ln1.weight"]); write_arr(sd["enc_ln1.bias"])
    write_linear("enc_fc2")
    write_arr(sd["enc_ln2.weight"]); write_arr(sd["enc_ln2.bias"])
    write_linear("enc_out")

    write_linear("res_fc1")
    write_arr(sd["res_ln1.weight"]); write_arr(sd["res_ln1.bias"])
    write_linear("res_fc2")
    write_arr(sd["res_ln2.weight"]); write_arr(sd["res_ln2.bias"])
    write_linear("res_out")

    write_linear("init_h_fc1")
    write_linear("init_h_fc2")

    write_arr(sd["dyn_gru.weight_ih"]); write_arr(sd["dyn_gru.bias_ih"])
    write_arr(sd["dyn_gru.weight_hh"]); write_arr(sd["dyn_gru.bias_hh"])

    write_linear("vel_fc1")
    write_linear("vel_out")

    write_linear("assim_fc1")
    write_linear("assim_delta")
    write_linear("assim_gate")

    write_linear("fb_fc1")
    write_linear("fb_delta")
    write_linear("fb_gate")

    write_linear("pose_fc1")
    write_linear("pose_fc2")
    write_linear("pose_out")  # 51 outputs: y_norm(1) + bone_dirs(48) + foot_contact_logits(2)

    with open(out_path, "wb") as f:
        f.write(buf)
    return len(buf)


def export_parity_fixture(model: SLDCv2, out_path: str, lod: int = 0):
    model = model.eval().cpu()
    clips = [c for c in load_all_lafan1() if c["subject"] == "subject5"]
    ds = sample_windows_from_clips(clips, num_episodes=1, episode_len=180, seed=31415, compute_joints=False)

    scale = 1.25
    ds["rig_lengths"] *= scale
    ds["leg_len"] *= scale
    ds["root_x"] *= scale
    ds["root_z"] *= scale
    ds["root_y"] *= scale
    ds["v_fwd"] *= scale
    ds["v_lat"] *= scale

    T = 180
    mask = generate_packet_mask(1, T, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, seed=77)
    fb_mask = np.zeros((1, T), dtype=bool)
    mask[0, 45] = True; fb_mask[0, 45] = True
    mask[0, 110] = True; fb_mask[0, 110] = True

    fb_dirs_q = ds["bone_dirs"].copy()
    batch_y = ds["root_y"].copy()
    batch_vf = ds["v_fwd"].copy()
    batch_vl = ds["v_lat"].copy()
    batch_vyaw = ds["v_yaw"].copy()
    ll = float(ds["leg_len"][0])
    for ft in (45, 110):
        dy_n = ((ds["root_y"][0, ft] - ds["root_y"][0, ft - 1]) / DT) / ll
        pkt = pack_fallback_packet(
            ft, float(ds["root_x"][0, ft]), float(ds["root_z"][0, ft]), float(ds["root_yaw"][0, ft]),
            float(ds["root_y"][0, ft] / ll), float(ds["v_fwd"][0, ft] / ll),
            float(ds["v_lat"][0, ft] / ll), float(dy_n), float(ds["v_yaw"][0, ft]),
            ds["bone_dirs"][0, ft],
        )
        dec = unpack_packet(pkt, z_base=model.z_base, z_res=model.z_res)
        fb_dirs_q[0, ft] = dec["bone_dirs"]
        batch_y[0, ft] = dec["y_norm"] * ll
        batch_vf[0, ft] = dec["vf_norm"] * ll
        batch_vl[0, ft] = dec["vl_norm"] * ll
        batch_vyaw[0, ft] = dec["vyaw"]

    batch_t = {
        k: torch.as_tensor(ds[k], dtype=torch.float32)
        for k in ("root_x", "root_z", "root_y", "root_yaw", "v_fwd", "v_lat", "v_yaw", "bone_dirs", "rig_lengths", "leg_len")
    }

    with torch.no_grad():
        feats = build_local_features_v2(
            batch_t["v_fwd"], batch_t["v_lat"], batch_t["v_yaw"], batch_t["root_y"], batch_t["bone_dirs"], batch_t["leg_len"]
        )
        z_seq = model.encode_sequence(build_causal_windows_v2(feats), feats, lod=lod)
        b_dec = dict(batch_t)
        b_dec["root_y"] = torch.as_tensor(batch_y, dtype=torch.float32)
        b_dec["v_fwd"] = torch.as_tensor(batch_vf, dtype=torch.float32)
        b_dec["v_lat"] = torch.as_tensor(batch_vl, dtype=torch.float32)
        b_dec["v_yaw"] = torch.as_tensor(batch_vyaw, dtype=torch.float32)
        out = _rollout_with_given_z(
            model, z_seq, b_dec,
            torch.as_tensor(mask, dtype=torch.bool),
            torch.as_tensor(fb_mask, dtype=torch.bool),
            torch.as_tensor(fb_dirs_q, dtype=torch.float32),
            lod=lod,
            enable_contact_ik=True,
        )
        exp_joints = out["joints"][0].numpy().astype(np.float32)

    buf = bytearray()
    buf.extend(struct.pack("<2I", T, lod))
    buf.extend(np.ascontiguousarray(ds["rig_lengths"][0], dtype="<f4").tobytes())
    buf.extend(struct.pack("<f", ll))
    for k in ("root_x", "root_z", "root_y", "root_yaw", "v_fwd", "v_lat", "v_yaw", "bone_dirs"):
        buf.extend(np.ascontiguousarray(ds[k][0], dtype="<f4").tobytes())
    buf.extend(mask[0].astype(np.uint8).tobytes())
    buf.extend(fb_mask[0].astype(np.uint8).tobytes())
    buf.extend(np.ascontiguousarray(exp_joints, dtype="<f4").tobytes())

    with open(out_path, "wb") as f:
        f.write(buf)
    print(f"Wrote SLDCv4 parity fixture ({len(buf)/1024:.1f} KB, T={T}, 1.25x rig, 30% loss + OOD + Contact-IK) -> {out_path}")


@torch.no_grad()
def _rollout_with_given_z(model: SLDCv2, z_seq, batch, pkt_mask, fb_mask, fb_dirs_q, lod: int = 0, enable_contact_ik: bool = True):
    gt_x, gt_z, gt_y, gt_yaw = batch["root_x"], batch["root_z"], batch["root_y"], batch["root_yaw"]
    gt_vf, gt_vl, gt_vyaw = batch["v_fwd"], batch["v_lat"], batch["v_yaw"]
    rl, ll = batch["rig_lengths"], batch["leg_len"]
    B, T = gt_x.shape
    anc_spec = [ANCHOR_LOD0, ANCHOR_LOD0, ANCHOR_LOD1, ANCHOR_LOD2][lod]
    ax, az, ay = quantize_anchor_torch(gt_x, gt_z, gt_yaw, anc_spec)
    ax0, az0, ay0 = quantize_anchor_torch(gt_x, gt_z, gt_yaw, ANCHOR_LOD0)
    anc_x = torch.where(fb_mask, ax0, ax)
    anc_z = torch.where(fb_mask, az0, az)
    anc_yaw = torch.where(fb_mask, ay0, ay)

    lod_oh = torch.zeros((B, NUM_LODS)); lod_oh[:, lod] = 1.0
    z_cached = z_seq[:, 0, :]
    h = torch.tanh(model.init_h_fc2(F.silu(model.init_h_fc1(torch.cat([z_cached, lod_oh], dim=-1)))))
    x_sim, z_sim, yaw_sim = anc_x[:, 0].clone(), anc_z[:, 0].clone(), anc_yaw[:, 0].clone()
    vis_ex, vis_ez, vis_eyaw = torch.zeros_like(x_sim), torch.zeros_like(z_sim), torch.zeros_like(yaw_sim)
    ticks_since = torch.zeros((B, 1))
    fb_w = torch.zeros(B)
    fb_y_hold = gt_y[:, 0] / ll; fb_dirs_hold = fb_dirs_q[:, 0].clone()
    fb_vf_hold = gt_vf[:, 0] / ll; fb_vl_hold = gt_vl[:, 0] / ll; fb_vyaw_hold = gt_vyaw[:, 0].clone()

    y0_n, d0, c0_log = model._decode_pose(h, z_cached, ticks_since)
    ox, oz, oy, oyaw, od = [x_sim], [z_sim], [y0_n * ll], [yaw_sim], [d0]
    oc, ofbw = [torch.sigmoid(c0_log)], [fb_w]

    for t in range(1, T):
        arr = pkt_mask[:, t]
        is_fb = arr & fb_mask[:, t]
        is_lat = arr & (~fb_mask[:, t])
        ticks_since = ticks_since + 1.0
        age = torch.clamp(ticks_since / 30.0, 0.0, 2.0)
        h_pred = model.dyn_gru(torch.cat([z_cached[:, :model.z_base], lod_oh, age], dim=-1), h)
        vf_n, vl_n, vyaw_p = model._decode_vel(h_pred)
        vf_e = (vf_n * (1.0 - fb_w) + fb_vf_hold * fb_w) * ll
        vl_e = (vl_n * (1.0 - fb_w) + fb_vl_hold * fb_w) * ll
        vy_e = vyaw_p * (1.0 - fb_w) + fb_vyaw_hold * fb_w
        yaw_p = wrap_angle_torch(yaw_sim + vy_e * DT)
        xp = x_sim + (vf_e * torch.sin(yaw_p) + vl_e * torch.cos(yaw_p)) * DT
        zp = z_sim + (vf_e * torch.cos(yaw_p) - vl_e * torch.sin(yaw_p)) * DT
        xvp, zvp, yvp = xp + vis_ex * 0.45, zp + vis_ez * 0.45, wrap_angle_torch(yaw_p + vis_eyaw * 0.45)

        h_lat = model._assimilate_latent(h_pred, z_seq[:, t, :], lod_oh, age)
        h_fb = model._assimilate_fallback(h_pred, gt_y[:, t] / ll, gt_vf[:, t] / ll, gt_vl[:, t] / ll, gt_vyaw[:, t], fb_dirs_q[:, t])
        h = torch.where(is_fb.unsqueeze(-1), h_fb, torch.where(is_lat.unsqueeze(-1), h_lat, h_pred))
        z_cached = torch.where(is_lat.unsqueeze(-1), z_seq[:, t, :], z_cached)
        ticks_since = torch.where(arr.unsqueeze(-1), torch.zeros_like(ticks_since), ticks_since)
        pose_age = torch.clamp(ticks_since / 30.0, 0.0, 2.0)

        fb_y_hold = torch.where(is_fb, gt_y[:, t] / ll, fb_y_hold)
        fb_dirs_hold = torch.where(is_fb.view(B, 1, 1), fb_dirs_q[:, t], fb_dirs_hold)
        fb_vf_hold = torch.where(is_fb, gt_vf[:, t] / ll, fb_vf_hold)
        fb_vl_hold = torch.where(is_fb, gt_vl[:, t] / ll, fb_vl_hold)
        fb_vyaw_hold = torch.where(is_fb, gt_vyaw[:, t], fb_vyaw_hold)
        fb_w = torch.where(is_fb, torch.ones_like(fb_w), torch.where(is_lat, fb_w * 0.35, fb_w * 0.75))

        ax_t, az_t, ay_t = anc_x[:, t], anc_z[:, t], anc_yaw[:, t]
        x_sim = torch.where(arr, ax_t, xp); z_sim = torch.where(arr, az_t, zp); yaw_sim = torch.where(arr, ay_t, yaw_p)
        nex, nez, ney = xvp - ax_t, zvp - az_t, wrap_angle_torch(yvp - ay_t)
        em = torch.sqrt(nex * nex + nez * nez + 1e-8)
        bk = 0.55 * torch.clamp((em - 0.035) / 0.25, 0.0, 1.0)
        yk = 0.55 * torch.clamp((torch.abs(ney) - 0.08) / 0.35, 0.0, 1.0)
        vis_ex = torch.where(arr, nex * bk, vis_ex * 0.45)
        vis_ez = torch.where(arr, nez * bk, vis_ez * 0.45)
        vis_eyaw = torch.where(arr, ney * yk, vis_eyaw * 0.45)

        yn, dp, cl = model._decode_pose(h, z_cached, pose_age)
        ye = yn * (1.0 - fb_w) + fb_y_hold * fb_w
        dm = dp * (1.0 - fb_w.view(B, 1, 1)) + fb_dirs_hold * fb_w.view(B, 1, 1)
        de = dm / torch.clamp(torch.linalg.norm(dm, dim=-1, keepdim=True), min=1e-6)
        ox.append(x_sim + vis_ex); oz.append(z_sim + vis_ez); oy.append(ye * ll)
        oyaw.append(wrap_angle_torch(yaw_sim + vis_eyaw)); od.append(de)
        oc.append(torch.sigmoid(cl)); ofbw.append(fb_w)

    px, pz, py, pyaw, pd = torch.stack(ox, 1), torch.stack(oz, 1), torch.stack(oy, 1), torch.stack(oyaw, 1), torch.stack(od, 1)
    pc, pfb = torch.stack(oc, 1), torch.stack(ofbw, 1)
    pj = fk_from_bone_dirs_torch(px, pz, py, pyaw, pd, rl.unsqueeze(1).expand(B, T, NUM_BONES))
    if enable_contact_ik and model.has_contact_head:
        pj, pd = apply_contact_locked_ik_torch(pj, pd, pyaw, rl, pc, fb_weights=pfb)
    return {"joints": pj, "bone_dirs": pd}


def main():
    model_key = sys.argv[1] if len(sys.argv) > 1 else "medium"
    if model_key == "__preflight__":
        model = SLDCv2(has_contact_head=True).eval()
        # Bias contact head slightly positive on untrained model so Contact-IK actually triggers during pre-flight parity test!
        with torch.no_grad():
            model.pose_out.bias[1 + NUM_BONES * 3:] = 1.2
        out_w = os.path.join(ARTIFACTS_DIR, "sldc_v4_prod.sldcw")
        nbytes = export_sldcw(model, out_w)
        print(f"Exported PREFLIGHT SLDCv4 binary weights ({nbytes/1024:.1f} KB) -> {out_w}")
        export_parity_fixture(model, os.path.join(ARTIFACTS_DIR, "v2_parity_fixture.bin"), lod=0)
        return

    ckpt = torch.load(os.path.join(ARTIFACTS_DIR, f"sldc_v4_{model_key}.pt"), map_location="cpu", weights_only=False)
    model = SLDCv2(**ckpt["config"]).eval()
    model.load_state_dict(ckpt["state_dict"])

    out_w = os.path.join(ARTIFACTS_DIR, "sldc_v4_prod.sldcw")
    nbytes = export_sldcw(model, out_w)
    # Also mirror to sldc_v2_prod.sldcw so legacy paths keep working seamlessly!
    export_sldcw(model, os.path.join(ARTIFACTS_DIR, "sldc_v2_prod.sldcw"))
    print(f"Exported SLDCv4 [{model_key}] binary weights ({nbytes/1024:.1f} KB) -> {out_w}")

    for k in ("small", "medium", "wide"):
        p = os.path.join(ARTIFACTS_DIR, f"sldc_v4_{k}.pt")
        if os.path.exists(p):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m = SLDCv2(**ck["config"]).eval()
            m.load_state_dict(ck["state_dict"])
            export_sldcw(m, os.path.join(ARTIFACTS_DIR, f"sldc_v2_{k}.sldcw"))

    export_parity_fixture(model, os.path.join(ARTIFACTS_DIR, "v2_parity_fixture.bin"), lod=0)


if __name__ == "__main__":
    main()
