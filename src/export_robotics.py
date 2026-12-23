"""
Export trained LatentSync v5 Robotics Codec to:
  1. Compact binary SLDCW v4 weight pack (~220 KB in fp16 for `compact`, zero Python deps)
     for Phase 5 C++ / Rust / Jetson Orin edge runtime.
  2. Optional ONNX decoder step graph (`--onnx`) for ONNX Runtime edge benchmarks.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_robotics import LatentSyncRoboticsCodec, parameter_audit_robotics
from urdf_fk import DEFAULT_EOD_URDF, URDFKinematics

SLDCW_V4_MAGIC = b"SLDCW\0\x04\0"

WEIGHT_LAYER_ORDER = [
    "enc_fc1.weight", "enc_fc1.bias",
    "enc_ln1.weight", "enc_ln1.bias",
    "enc_fc2.weight", "enc_fc2.bias",
    "enc_ln2.weight", "enc_ln2.bias",
    "enc_out.weight", "enc_out.bias",
    "z_mean", "z_var",
    "init_h_fc1.weight", "init_h_fc1.bias",
    "init_h_fc2.weight", "init_h_fc2.bias",
    "dyn_gru.weight_ih", "dyn_gru.bias_ih",
    "dyn_gru.weight_hh", "dyn_gru.bias_hh",
    "vel_fc1.weight", "vel_fc1.bias",
    "vel_out.weight", "vel_out.bias",
    "assim_fc1.weight", "assim_fc1.bias",
    "assim_delta.weight", "assim_delta.bias",
    "assim_gate.weight", "assim_gate.bias",
    "fb_fc1.weight", "fb_fc1.bias",
    "fb_delta.weight", "fb_delta.bias",
    "fb_gate.weight", "fb_gate.bias",
    "pose_fc1.weight", "pose_fc1.bias",
    "pose_fc2.weight", "pose_fc2.bias",
    "pose_out.weight", "pose_out.bias",
    "unc_fc1.weight", "unc_fc1.bias",
    "unc_base.weight", "unc_base.bias",
    "unc_age_slope_raw",
]


def export_robotics_sldcw(
    model: LatentSyncRoboticsCodec,
    out_path: str,
    precision: str = "fp16",
) -> int:
    """
    Serialize LatentSync v5 Robotics Codec weights into deterministic binary SLDCW v4 format.
    Header:
      8B magic ("SLDCW\\0\\x04\\0")
      11 x uint32 LE: [dtype_code(0=fp32, 1=fp16), num_dof, num_feet, z_dims,
                       hidden_dim, enc_h1, enc_h2, pose_mid, assim_mid, vel_mid, unc_mid]
      + URDF joint limits (q_mid[num_dof], q_half[num_dof], dq_limit[num_dof] in fp32)
      + Contiguous weight tensors in WEIGHT_LAYER_ORDER
    """
    assert precision in ("fp16", "fp32"), f"Unsupported precision: {precision}"
    dtype_code = 1 if precision == "fp16" else 0
    np_dtype = "<f2" if precision == "fp16" else "<f4"

    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    buf = bytearray()
    buf.extend(SLDCW_V4_MAGIC)
    buf.extend(struct.pack(
        "<11I",
        dtype_code,
        model.num_dof,
        model.num_feet,
        model.z_dims,
        model.hidden_dim,
        model.enc_h1,
        model.enc_h2,
        model.pose_mid,
        model.assim_mid,
        model.vel_mid,
        model.unc_mid,
    ))
    # Embed URDF normalization bounds so edge runtime needs zero XML parsing in hot path
    buf.extend(np.ascontiguousarray(model.fk.q_mid_np, dtype="<f4").tobytes())
    buf.extend(np.ascontiguousarray(model.fk.q_half_np, dtype="<f4").tobytes())
    buf.extend(np.ascontiguousarray(model.fk.dq_limit_np, dtype="<f4").tobytes())

    for key in WEIGHT_LAYER_ORDER:
        arr = np.ascontiguousarray(sd[key], dtype=np_dtype)
        buf.extend(arr.tobytes())

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(buf)
    os.replace(tmp_path, out_path)
    return len(buf)


def load_robotics_checkpoint(ckpt_path: str, urdf_path: str = DEFAULT_EOD_URDF) -> LatentSyncRoboticsCodec:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fk = URDFKinematics.from_urdf(urdf_path)
    cfg = ckpt["model_config"]
    model = LatentSyncRoboticsCodec(
        fk,
        z_dims=cfg["z_dims"],
        hidden_dim=cfg["hidden_dim"],
        enc_h1=cfg["enc_h1"],
        enc_h2=cfg["enc_h2"],
        pose_mid=cfg["pose_mid"],
        assim_mid=cfg["assim_mid"],
        vel_mid=cfg["vel_mid"],
        unc_mid=cfg["unc_mid"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def export_robotics_parity_fixture(
    model: LatentSyncRoboticsCodec,
    val_dict: dict,
    out_path: str,
    num_frames: int = 180,
) -> int:
    """
    Export binary PyTorch parity fixture (`T`, `num_dof`, Wire v3 packets with 30% bursty loss +
    dynamic 12B/8B/5B switching + 37B OOD fallback, plus expected PyTorch EE pos, sigma, and q)
    so the standalone C++17 edge binary verifies < 1 mm parity vs PyTorch!
    """
    from model_robotics import build_causal_windows_robotics, build_robotics_features
    from wire_v3 import (
        DDILChannelConfig,
        make_dynamic_lod_schedule,
        pack_robotics_fallback_packet,
        pack_robotics_latent_packet,
        simulate_ddil_channel,
        unpack_robotics_packet,
    )

    model = model.eval().cpu()
    fk = model.fk
    T = min(num_frames, int(val_dict["q"].shape[0]))
    ep = {k: torch.as_tensor(val_dict[k][:T], dtype=torch.float32).unsqueeze(0) for k in
          ("base_pos", "base_rpy", "base_lin_vel", "base_ang_vel", "q", "dq", "foot_contacts", "ee_pos", "foot_pos")}

    mask_np, _ = simulate_ddil_channel(1, T, DDILChannelConfig(loss_rate=0.30, mean_burst_len=5.0), seed=314)
    lod_np = make_dynamic_lod_schedule(1, T, mode="step_down_up", seed=314)
    fb_np = np.zeros((1, T), dtype=bool)
    if T > 90:
        mask_np[0, 45] = True; fb_np[0, 45] = True
        mask_np[0, 110] = True; fb_np[0, 110] = True

    with torch.no_grad():
        feats = build_robotics_features(
            fk, ep["base_pos"], ep["base_rpy"], ep["base_lin_vel"], ep["base_ang_vel"],
            ep["q"], ep["dq"], ep["foot_contacts"], ep["ee_pos"]
        )
        z_raw = model.encode_raw(build_causal_windows_robotics(feats))
        z_seq = model.quantize_for_lod_schedule(z_raw, torch.as_tensor(lod_np, dtype=torch.long))

        # Pack exact binary Wire v3 packets and replace fallback frames with their quantized wire values
        # so PyTorch and C++17 receive the EXACT same bytes!
        pkts = []
        ep_dec = {k: v.clone() for k, v in ep.items()}
        for t in range(T):
            if not mask_np[0, t]:
                pkts.append(b"")
                continue
            bp = ep["base_pos"][0, t].numpy()
            br = ep["base_rpy"][0, t].numpy()
            if fb_np[0, t]:
                lv = ep["base_lin_vel"][0, t].numpy()
                av = ep["base_ang_vel"][0, t].numpy()
                qn = fk.normalize_q_np(ep["q"][0, t].numpy())
                fc = ep["foot_contacts"][0, t].numpy()
                pkt = pack_robotics_fallback_packet(t & 63, bp, br, lv, av, qn, fc)
                dec = unpack_robotics_packet(pkt, ref_x=float(bp[0]), ref_y=float(bp[1]), num_dof=fk.num_dof, num_feet=len(fk.foot_link_indices))
                ep_dec["base_pos"][0, t] = torch.as_tensor(dec["base_pos"])
                ep_dec["base_rpy"][0, t] = torch.as_tensor(dec["base_rpy"])
                ep_dec["base_lin_vel"][0, t] = torch.as_tensor(dec["base_lin_vel"])
                ep_dec["base_ang_vel"][0, t] = torch.as_tensor(dec["base_ang_vel"])
                ep_dec["q"][0, t] = torch.as_tensor(fk.denormalize_q_np(dec["q_norm"]))
                ep_dec["foot_contacts"][0, t] = torch.as_tensor(dec["foot_contacts"])
                pkts.append(pkt)
            else:
                lod_t = int(lod_np[0, t])
                pkt = pack_robotics_latent_packet(t & 63, lod_t, float(bp[0]), float(bp[1]), float(br[2]), z_seq[0, t].numpy())
                pkts.append(pkt)

        out = model.forward_rollout(
            ep_dec,
            torch.as_tensor(mask_np, dtype=torch.bool),
            lod_schedule=torch.as_tensor(lod_np, dtype=torch.long),
            fb_mask=torch.as_tensor(fb_np, dtype=torch.bool),
        )
        exp_ee = out["ee_pos"][0].numpy().astype("<f4")
        exp_sig = out["ee_sigma_radius"][0].numpy().astype("<f4")
        exp_q = out["q"][0].numpy().astype("<f4")

    buf = bytearray()
    buf.extend(struct.pack("<2I", T, fk.num_dof))
    buf.extend(bytes([len(p) for p in pkts]))
    for p in pkts:
        buf.extend(p)
    buf.extend(np.ascontiguousarray(exp_ee, dtype="<f4").tobytes())
    buf.extend(np.ascontiguousarray(exp_sig, dtype="<f4").tobytes())
    buf.extend(np.ascontiguousarray(exp_q, dtype="<f4").tobytes())

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(buf)
    return len(buf)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export LatentSync v5 Robotics checkpoint to ~220 KB SLDCW v4 pack.")
    ap.add_argument("--ckpt", required=True, help="Path to trained PyTorch .pt checkpoint")
    ap.add_argument("--out", required=True, help="Output .sldcw path")
    ap.add_argument("--urdf", default=DEFAULT_EOD_URDF)
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--parity-data", default=None, help="Optional .npz dataset to emit C++ parity fixture")
    ap.add_argument("--parity-out", default=None, help="Output path for parity fixture .bin")
    args = ap.parse_args()

    model = load_robotics_checkpoint(args.ckpt, args.urdf)
    pa = parameter_audit_robotics(model)
    nbytes = export_robotics_sldcw(model, args.out, precision=args.precision)
    print(
        f"[export_robotics] Exported {args.out} ({nbytes / 1024.0:.1f} KB, {args.precision}) | "
        f"params={pa['total']:,}"
    )
    if args.parity_data and args.parity_out:
        from robotics_dataset import load_robotics_dataset
        ds = load_robotics_dataset(args.parity_data)
        ep0 = {k: ds["val"][k][0] for k in ("base_pos", "base_rpy", "base_lin_vel", "base_ang_vel", "q", "dq", "foot_contacts", "ee_pos", "foot_pos")}
        fbytes = export_robotics_parity_fixture(model, ep0, args.parity_out)
        print(f"[export_robotics] Exported C++ parity fixture ({fbytes / 1024.0:.1f} KB) -> {args.parity_out}")


if __name__ == "__main__":
    main()
