"""
Export Real-WASM Interactive 3D Demo Bundle (`demo/wasm_assets.js`):
  - Compiled zero-dependency `latentsync_core.wasm` (base64)
  - Trained SLDC v4 `sldc_v4_prod.sldcw` binary weights (base64)
  - 5 iconic real LAFAN1 Subject 5 clips (sprint, obstacles, dance, fight, jumps)
    + 1 official CMU MoCap Zero-Shot clip (multi_walk_run_punch, zero training on CMU!)
  Works 100% offline via `file://` (double-click demo/index.html) AND over HTTP!
"""

from __future__ import annotations

import base64
import json
import os
import struct

import numpy as np

from cmu_zeroshot import load_cmu_zeroshot
from lafan1_ingest import load_all_lafan1

ROOT = os.path.dirname(os.path.dirname(__file__))
DEMO_DIR = os.path.join(ROOT, "demo")
WASM_PATH = os.path.join(ROOT, "native", "latentsync-core", "target", "wasm32-unknown-unknown", "release", "latentsync_core.wasm")
WEIGHTS_PATH = os.path.join(ROOT, "artifacts", "sldc_v4_prod.sldcw")


def pack_clip(clip: dict, label: str, start_idx: int = 0, length: int = 240) -> dict:
    T = min(length, clip["num_frames"] - start_idx)
    sl = slice(start_idx, start_idx + T)
    rx = clip["root_x"][sl].astype(np.float32).copy()
    rz = clip["root_z"][sl].astype(np.float32).copy()
    # Center trajectory neatly around (0, 0) for crisp 3D camera framing
    rx -= rx.mean()
    rz -= rz.mean()
    ry = clip["root_y"][sl].astype(np.float32)
    ryaw = clip["root_yaw"][sl].astype(np.float32)
    vf = clip["v_fwd"][sl].astype(np.float32)
    vl = clip["v_lat"][sl].astype(np.float32)
    vyaw = clip["v_yaw"][sl].astype(np.float32)
    bdirs = clip["bone_dirs"][sl].astype(np.float32)  # (T, 16, 3)

    # Pack flat little-endian f32 buffer: [rx, rz, ry, ryaw, vf, vl, vyaw, bdirs(48)] * T
    packed = np.empty((T, 55), dtype="<f4")
    packed[:, 0] = rx
    packed[:, 1] = rz
    packed[:, 2] = ry
    packed[:, 3] = ryaw
    packed[:, 4] = vf
    packed[:, 5] = vl
    packed[:, 6] = vyaw
    packed[:, 7:55] = bdirs.reshape(T, 48)

    return {
        "label": label,
        "clip_name": clip["clip_name"],
        "source": "CMU Zero-Shot" if clip["subject"].startswith("cmu_") else "LAFAN1 Subject 5",
        "num_frames": int(T),
        "leg_len": round(float(clip["leg_len"]), 5),
        "rig_lengths": [round(float(x), 5) for x in clip["rig_lengths"]],
        "frames_b64": base64.b64encode(packed.tobytes()).decode("ascii"),
    }


def main():
    os.makedirs(DEMO_DIR, exist_ok=True)
    with open(WASM_PATH, "rb") as f:
        wasm_bytes = f.read()
    with open(WEIGHTS_PATH, "rb") as f:
        weights_bytes = f.read()

    lafan5 = [c for c in load_all_lafan1() if c["subject"] == "subject5"]
    by_fam = {}
    for c in lafan5:
        by_fam.setdefault(c["action_family"], []).append(c)

    demo_clips = []
    picks = [
        ("run", "LAFAN1 Sprint & Run (High Speed)", 300),
        ("obstacles", "LAFAN1 Obstacles (Vault & Turn)", 400),
        ("dance", "LAFAN1 Dance (Expressive)", 250),
        ("fight", "LAFAN1 Fight & Sports (Sudden Jukes)", 350),
        ("jumps", "LAFAN1 Jumps (Airborne & Landing)", 200),
    ]
    for fam, title, st in picks:
        if fam in by_fam:
            c = by_fam[fam][0]
            st_clamped = min(st, max(0, c["num_frames"] - 245))
            demo_clips.append(pack_clip(c, title, start_idx=st_clamped, length=240))

    cmu_clips = load_cmu_zeroshot()
    for cname, clabel, cst in [
        ("86_02", "CMU Zero-Shot 86_02 (Multi-Action Run/Punch)", 300),
        ("13_17", "CMU Zero-Shot 13_17 (Boxing & Footwork)", 200),
    ]:
        cmu_pick = [c for c in cmu_clips if c["clip_name"] == cname]
        if cmu_pick:
            demo_clips.append(pack_clip(cmu_pick[0], clabel, start_idx=cst, length=240))

    payload = {
        "wasm_b64": base64.b64encode(wasm_bytes).decode("ascii"),
        "weights_b64": base64.b64encode(weights_bytes).decode("ascii"),
        "wasm_kb": round(len(wasm_bytes) / 1024.0, 1),
        "weights_kb": round(len(weights_bytes) / 1024.0, 1),
        "clips": demo_clips,
    }

    out_js = os.path.join(DEMO_DIR, "wasm_assets.js")
    with open(out_js, "w", encoding="utf-8") as f:
        f.write("// Auto-generated offline-ready SLDC v4 WebAssembly + LAFAN1/CMU MoCap bundle\n")
        f.write("window.SLDC_DEMO_ASSETS = ")
        json.dump(payload, f, separators=(",", ":"))
        f.write(";\n")

    sz_mb = os.path.getsize(out_js) / (1024 * 1024)
    print(f"Exported Real-WASM Demo Bundle ({sz_mb:.2f} MB | WASM={payload['wasm_kb']} KB, Weights={payload['weights_kb']} KB, {len(demo_clips)} real MoCap clips) -> {out_js}")


if __name__ == "__main__":
    main()
