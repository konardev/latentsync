"""
Export trained PyTorch SLDC weights into compact base64 format for 60 FPS browser JS inference,
and verify numerical parity between float32 PyTorch and quantized-weight inference.

Format strategy:
  - 2D weight matrices -> symmetric per-tensor int8 (base64) + float32 scale (4x smaller!)
  - 1D biases & LayerNorm params -> exact float32 (tiny: < 10 KB total, zero accuracy loss!)
Total exported size: ~225 KB base64 (fits comfortably inline inside standalone HTML & T3 html_render!).
"""

from __future__ import annotations

import base64
import json
import os
from typing import Dict

import numpy as np
import torch

from baselines import compute_metrics
from channel import generate_packet_mask
from model import SemanticLatentDynamicsCodec
from sim_world import ANGLE_CENTER, ANGLE_SCALE, BONE_EDGES, BONE_LENGTHS, STAND_HEIGHT, generate_dataset

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")


def pack_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, dict]:
    packed = {}
    raw_bytes = 0
    for name, tensor in state_dict.items():
        if name in ("angle_center", "angle_scale"):
            continue
        arr = tensor.detach().cpu().numpy().astype(np.float32)
        if arr.ndim >= 2:
            max_abs = float(np.max(np.abs(arr)))
            scale = max_abs / 127.0 if max_abs > 1e-8 else 1.0
            q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            b64 = base64.b64encode(q.tobytes()).decode("ascii")
            raw_bytes += len(b64)
            packed[name] = {
                "dtype": "i8",
                "shape": list(arr.shape),
                "scale": round(scale, 8),
                "data": b64,
            }
        else:
            b64 = base64.b64encode(arr.tobytes()).decode("ascii")
            raw_bytes += len(b64)
            packed[name] = {
                "dtype": "f32",
                "shape": list(arr.shape),
                "data": b64,
            }
    return packed, raw_bytes


def unpack_to_state_dict(packed: Dict[str, dict]) -> Dict[str, torch.Tensor]:
    sd = {}
    for name, info in packed.items():
        raw = base64.b64decode(info["data"])
        if info["dtype"] == "i8":
            arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32) * float(info["scale"])
        else:
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        sd[name] = torch.from_numpy(arr.reshape(info["shape"]))
    sd["angle_center"] = torch.tensor(ANGLE_CENTER, dtype=torch.float32)
    sd["angle_scale"] = torch.tensor(ANGLE_SCALE, dtype=torch.float32)
    return sd


def main():
    ckpt_path = os.path.join(ARTIFACTS_DIR, "sldc_model.pt")
    sd_fp32 = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    packed, b64_bytes = pack_state_dict(sd_fp32)
    sd_q = unpack_to_state_dict(packed)

    # Verify accuracy parity between FP32 and exported Int8-weight model
    m_fp32 = SemanticLatentDynamicsCodec(hidden_dim=96).eval()
    m_fp32.load_state_dict(sd_fp32)
    m_q = SemanticLatentDynamicsCodec(hidden_dim=96).eval()
    m_q.load_state_dict(sd_q)

    ds = generate_dataset(32, 180, base_seed=77777, compute_joints=True)
    mask = generate_packet_mask(32, 180, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, seed=99)
    ds_t = {k: torch.as_tensor(ds[k], dtype=torch.float32) for k in
            ["root_x", "root_z", "root_y", "root_yaw", "angles", "v_fwd", "v_lat", "v_yaw"]}
    mask_t = torch.as_tensor(mask, dtype=torch.bool)

    with torch.no_grad():
        o_fp32 = {k: v.numpy() for k, v in m_fp32(ds_t, mask_t, lod=0).items() if k != "z_seq"}
        o_q = {k: v.numpy() for k, v in m_q(ds_t, mask_t, lod=0).items() if k != "z_seq"}

    met_fp32 = compute_metrics(ds, o_fp32)
    met_q = compute_metrics(ds, o_q)
    diff_cm = float(np.linalg.norm(o_fp32["joints"] - o_q["joints"], axis=-1).mean() * 100.0)

    print(f"Exported weight payload size: {b64_bytes / 1024:.1f} KB (base64)")
    print(f"FP32  30% GE MPJPE: {met_fp32['mpjpe_cm']:.3f} cm | Pose: {met_fp32['pose_err_cm']:.3f} cm")
    print(f"Int8  30% GE MPJPE: {met_q['mpjpe_cm']:.3f} cm | Pose: {met_q['pose_err_cm']:.3f} cm")
    print(f"Mean 3D joint diff (FP32 vs Int8 export): {diff_cm:.3f} cm")

    # Export one real reference trajectory + PyTorch outputs for exact JS parity testing!
    ref_ds = {k: v[:1] for k, v in ds.items()}
    ref_mask = mask[:1]
    ref_t = {k: v[:1] for k, v in ds_t.items()}
    with torch.no_grad():
        ref_out = m_q(ref_t, torch.as_tensor(ref_mask, dtype=torch.bool), lod=0)

    export_payload = {
        "meta": {
            "window_size": 8,
            "feat_dim": 28,
            "latent_dim": 14,
            "hidden_dim": 96,
            "stand_height": STAND_HEIGHT,
            "angle_center": [round(float(x), 5) for x in ANGLE_CENTER],
            "angle_scale": [round(float(x), 5) for x in ANGLE_SCALE],
            "bone_lengths": BONE_LENGTHS,
            "bone_edges": BONE_EDGES,
        },
        "weights": packed,
    }
    out_path = os.path.join(ARTIFACTS_DIR, "sldc_weights_compact.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, separators=(",", ":"))
    print(f"Wrote {out_path} ({os.path.getsize(out_path) / 1024:.1f} KB)")

    # Write parity test fixture
    parity_path = os.path.join(ARTIFACTS_DIR, "js_parity_fixture.json")
    with open(parity_path, "w", encoding="utf-8") as f:
        json.dump({
            "root_x": ref_ds["root_x"][0].tolist(),
            "root_z": ref_ds["root_z"][0].tolist(),
            "root_y": ref_ds["root_y"][0].tolist(),
            "root_yaw": ref_ds["root_yaw"][0].tolist(),
            "v_fwd": ref_ds["v_fwd"][0].tolist(),
            "v_lat": ref_ds["v_lat"][0].tolist(),
            "v_yaw": ref_ds["v_yaw"][0].tolist(),
            "angles": ref_ds["angles"][0].tolist(),
            "pkt_mask": ref_mask[0].tolist(),
            "expected_z": ref_out["z_seq"][0].numpy().tolist(),
            "expected_joints": ref_out["joints"][0].numpy().tolist(),
        }, f)
    print(f"Wrote JS parity test fixture to {parity_path}")


if __name__ == "__main__":
    main()
