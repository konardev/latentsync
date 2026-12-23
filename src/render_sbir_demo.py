"""
Phase 2 & 5: 60-Second Split-Screen SBIR Demo & Interactive Offline 3D Digital Twin Viewer.

Produces:
  1. `media/latentsync_sbir_demo_60s.mp4` (1280x720 @ 30fps, 1800 frames = 60.0s):
       - LEFT:  Genuine 3 kbps H.265/x265 jammed camera feed (compressed with real FFmpeg
                `libx265 -b:v 3k` + DDIL freeze artifacts -> unusable slideshow).
       - RIGHT: Smooth real-time 3D Digital Twin of the 19-DoF EOD Quadruped + Arm driven by
                LatentSync v5 (12B/2.88 kbps -> 8B/1.92 kbps -> 5B/1.20 kbps) featuring:
                * Translucent 3D Uncertainty Confidence Sphere ("uncertainty ghost") around the
                  EOD end-effector that expands during 500ms blackouts & snaps tight on arrival
                * Live packet-loss %, active Matryoshka LOD, 4-foot stance contact LEDs,
                  OOD 37B fallback banner, and live Error-vs-2-Sigma telemetry oscilloscope!
  2. `demo/robotics_twin.html`:
       - 100% offline standalone interactive 3D EOD Digital Twin viewer with orbit camera,
         timeline scrubber, uncertainty ghost threshold toggle, and Matryoshka LOD inspector.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from export_robotics import load_robotics_checkpoint
from model_robotics import (
    LatentSyncRoboticsCodec,
    build_causal_windows_robotics,
    build_robotics_features,
)
from robotics_dataset import ROBOT_DT, load_robotics_dataset
from urdf_fk import DEFAULT_EOD_URDF, URDFKinematics
from wire_v3 import DDILChannelConfig, ROBOTICS_LOD_SPECS, simulate_ddil_channel


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ):
        if os.path.isfile(candidate):
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _project_3d(
    pt: np.ndarray, cam_pos: np.ndarray, right: np.ndarray, up: np.ndarray, fwd: np.ndarray,
    w: int, h: int, fov_scale: float = 1.15
) -> Optional[Tuple[float, float, float]]:
    v = pt - cam_pos
    zc = float(np.dot(v, fwd))
    if zc < 0.08:
        return None
    xc = float(np.dot(v, right)) / zc
    yc = float(np.dot(v, up)) / zc
    u = w * 0.5 + xc * (h * fov_scale)
    vv = h * 0.52 - yc * (h * fov_scale)
    return (u, vv, zc)


def _render_eod_panel(
    fk: URDFKinematics,
    links: np.ndarray,
    base_pos: np.ndarray,
    w: int,
    h: int,
    cam_angle: float = -0.68,
    gt_ee: Optional[np.ndarray] = None,
    ee_sigma_m: float = 0.0,
    contacts: Optional[np.ndarray] = None,
    is_ood_fb: bool = False,
    dark_bg: Tuple[int, int, int] = (14, 19, 26),
) -> Image.Image:
    img = Image.new("RGBA", (w, h), (*dark_bg, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    center = base_pos.copy()
    center[2] = 0.36
    dist = 1.65
    cam_pos = center + np.array([dist * math.cos(cam_angle), dist * math.sin(cam_angle), 0.78], dtype=np.float32)
    fwd = center - cam_pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    right /= max(float(np.linalg.norm(right)), 1e-6)
    up = np.cross(right, fwd)

    # Perspective ground tactical grid
    gx0 = math.floor(float(center[0]))
    gy0 = math.floor(float(center[1]))
    for g in range(-3, 5):
        a = _project_3d(np.array([gx0 + g * 0.5, gy0 - 2.0, 0.0], np.float32), cam_pos, right, up, fwd, w, h)
        b = _project_3d(np.array([gx0 + g * 0.5, gy0 + 2.5, 0.0], np.float32), cam_pos, right, up, fwd, w, h)
        if a and b:
            draw.line([(a[0], a[1]), (b[0], b[1])], fill=(38, 52, 68, 170), width=1)
        c = _project_3d(np.array([gx0 - 2.0, gy0 + g * 0.5, 0.0], np.float32), cam_pos, right, up, fwd, w, h)
        d = _project_3d(np.array([gx0 + 2.5, gy0 + g * 0.5, 0.0], np.float32), cam_pos, right, up, fwd, w, h)
        if c and d:
            draw.line([(c[0], c[1]), (d[0], d[1])], fill=(38, 52, 68, 170), width=1)

    pts = [_project_3d(links[i], cam_pos, right, up, fwd, w, h) for i in range(fk.num_links)]

    # Draw ground shadow polygon under chassis
    hip_ids = [fk.link_to_idx[n] for n in ("FL_hip_link", "FR_hip_link", "RR_hip_link", "RL_hip_link") if n in fk.link_to_idx]
    if len(hip_ids) == 4:
        sh_pts = []
        ch_pts = []
        for hi in hip_ids:
            p_g = links[hi].copy(); p_g[2] = 0.002
            sg = _project_3d(p_g, cam_pos, right, up, fwd, w, h)
            if sg: sh_pts.append((sg[0], sg[1]))
            if pts[hi]: ch_pts.append((pts[hi][0], pts[hi][1]))
        if len(sh_pts) == 4:
            draw.polygon(sh_pts, fill=(6, 10, 14, 150))
        if len(ch_pts) == 4:
            ch_col = (220, 75, 65, 190) if is_ood_fb else (46, 125, 175, 190)
            draw.polygon(ch_pts, fill=ch_col, outline=(130, 220, 255, 230))

    # Draw links (legs in tactical cyan, 6-DoF EOD arm in high-vis amber)
    for ci, pi in enumerate(fk.link_parent_idx):
        if pi >= 0 and pts[pi] and pts[ci]:
            ln = fk.link_names[ci].lower()
            is_arm = ("arm" in ln) or ("ee" in ln) or ("grip" in ln)
            col = (255, 176, 46, 255) if is_arm else (86, 214, 255, 255)
            width = 5 if is_arm else 4
            draw.line([(pts[pi][0], pts[pi][1]), (pts[ci][0], pts[ci][1])], fill=col, width=width)
            r = 4 if is_arm else 3
            draw.ellipse([pts[ci][0] - r, pts[ci][1] - r, pts[ci][0] + r, pts[ci][1] + r], fill=(235, 245, 255, 255))

    # Foot ground-contact contact rings
    if contacts is not None:
        for fi, cval in zip(fk.foot_link_indices, contacts):
            p = pts[fi]
            if p and cval >= 0.5:
                draw.ellipse([p[0] - 9, p[1] - 5, p[0] + 9, p[1] + 5], outline=(62, 240, 148, 220), width=2)

    # Translucent 3D Uncertainty Confidence Envelope ("Uncertainty Ghost") around EE tool-tip!
    ee_p = pts[fk.ee_link_idx]
    if ee_p is not None:
        if ee_sigma_m > 0.0:
            # Project 2-sigma (95%) confidence sphere radius into screen pixels
            r_world = 2.0 * ee_sigma_m
            r_px = max(6.0, min(140.0, (r_world / max(ee_p[2], 0.2)) * (h * 1.15)))
            hazard = ee_sigma_m > 0.06  # > 6 cm 1-sigma -> amber/red caution envelope
            fill_c = (255, 72, 72, 68) if hazard else (52, 230, 175, 52)
            edge_c = (255, 110, 96, 220) if hazard else (82, 248, 195, 210)
            draw.ellipse([ee_p[0] - r_px, ee_p[1] - r_px, ee_p[0] + r_px, ee_p[1] + r_px], fill=fill_c, outline=edge_c, width=2)
            # Subtle meridian ellipse for 3D spherical depth cue
            draw.ellipse([ee_p[0] - r_px, ee_p[1] - r_px * 0.35, ee_p[0] + r_px, ee_p[1] + r_px * 0.35], outline=(*edge_c[:3], 125), width=1)

        # Ground-truth EE ghost crosshair for verification
        if gt_ee is not None:
            gp = _project_3d(gt_ee, cam_pos, right, up, fwd, w, h)
            if gp:
                draw.line([(gp[0] - 6, gp[1]), (gp[0] + 6, gp[1])], fill=(255, 255, 255, 210), width=2)
                draw.line([(gp[0], gp[1] - 6), (gp[0], gp[1] + 6)], fill=(255, 255, 255, 210), width=2)

        # Predicted EE tool-tip marker
        draw.ellipse([ee_p[0] - 5, ee_p[1] - 5, ee_p[0] + 5, ee_p[1] + 5], fill=(255, 80, 60, 255), outline=(255, 255, 255, 255), width=1)

    return img.convert("RGB")


def _write_interactive_html(
    fk: URDFKinematics,
    frames_data: Dict,
    out_html: str,
) -> None:
    """Emit a 100% offline standalone interactive 3D EOD Digital Twin viewer with Uncertainty Ghost."""
    payload_json = json.dumps(frames_data, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>LatentSync v5 — 19-DoF EOD Robotic Digital Twin (Sub-3 kbps DDIL Codec)</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, monospace; }}
  body {{ background: #0b1017; color: #e6f0fa; overflow: hidden; display: flex; flex-direction: column; height: 100vh; }}
  header {{ display: flex; justify-content: space-between; align-items: center; padding: 10px 18px; background: #111924; border-bottom: 1px solid #223247; }}
  .title {{ font-size: 16px; font-weight: 700; letter-spacing: 0.4px; color: #7cd4ff; }}
  .badges {{ display: flex; gap: 10px; font-size: 12px; }}
  .badge {{ padding: 4px 10px; border-radius: 6px; background: #1a2738; border: 1px solid #2d4360; }}
  .badge.warn {{ background: #3b1c1c; border-color: #d64545; color: #ffb4b4; }}
  .badge.ok {{ background: #133126; border-color: #29b378; color: #9effd0; }}
  main {{ flex: 1; position: relative; }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  footer {{ padding: 10px 18px; background: #111924; border-top: 1px solid #223247; display: flex; gap: 14px; align-items: center; font-size: 13px; }}
  button {{ background: #1f334d; color: #e6f0fa; border: 1px solid #355780; padding: 6px 12px; border-radius: 6px; cursor: pointer; }}
  button:hover {{ background: #294466; }}
  input[type=range] {{ flex: 1; accent-color: #56d6ff; }}
</style>
</head>
<body>
<header>
  <div class="title">LatentSync v5 — 19-DoF EOD Quadruped + Arm Digital Twin</div>
  <div class="badges">
    <div id="b-lod" class="badge ok">LOD: 12B (2.88 kbps)</div>
    <div id="b-link" class="badge ok">LINK: OK</div>
    <div id="b-ee" class="badge">EE Err: 0.0 cm</div>
    <div id="b-sig" class="badge">2σ Envelope: 0.0 cm</div>
  </div>
</header>
<main><canvas id="cv"></canvas></main>
<footer>
  <button id="playBtn">Pause</button>
  <label><input type="checkbox" id="ghostChk" checked/> Show 2σ Uncertainty Ghost</label>
  <label><input type="checkbox" id="gtChk" checked/> Show Ground Truth Wireframe</label>
  <input type="range" id="scrub" min="0" max="100" value="0"/>
  <span id="timeLbl">0.00s</span>
</footer>
<script>
const DATA = {payload_json};
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
let frame = 0, playing = true, yaw = -0.68, pitch = 0.42, dist = 1.75;
let dragging = false, lx = 0, ly = 0;

const scrub = document.getElementById('scrub');
scrub.max = DATA.T - 1;
document.getElementById('playBtn').onclick = () => {{ playing = !playing; document.getElementById('playBtn').textContent = playing ? 'Pause' : 'Play'; }};
scrub.oninput = () => {{ frame = parseInt(scrub.value, 10); }};
cv.onmousedown = e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }};
window.onmouseup = () => dragging = false;
window.onmousemove = e => {{
  if (!dragging) return;
  yaw += (e.clientX - lx) * 0.008;
  pitch = Math.max(0.12, Math.min(1.25, pitch + (e.clientY - ly) * 0.006));
  lx = e.clientX; ly = e.clientY;
}};
cv.onwheel = e => {{ dist = Math.max(0.9, Math.min(3.5, dist + e.deltaY * 0.001)); }};

function project(pt, cam, right, up, fwd, w, h) {{
  const vx = pt[0]-cam[0], vy = pt[1]-cam[1], vz = pt[2]-cam[2];
  const zc = vx*fwd[0] + vy*fwd[1] + vz*fwd[2];
  if (zc < 0.08) return null;
  const xc = (vx*right[0] + vy*right[1] + vz*right[2]) / zc;
  const yc = (vx*up[0] + vy*up[1] + vz*up[2]) / zc;
  return [w*0.5 + xc*h*1.15, h*0.52 - yc*h*1.15, zc];
}}

function draw() {{
  const w = cv.width = cv.clientWidth, h = cv.height = cv.clientHeight;
  ctx.fillStyle = '#0d141d'; ctx.fillRect(0, 0, w, h);
  const f = frame;
  const links = DATA.pred_links[f], gtLinks = DATA.gt_links[f];
  const base = links[0];
  const center = [base[0], base[1], 0.36];
  const cam = [
    center[0] + dist * Math.cos(pitch) * Math.cos(yaw),
    center[1] + dist * Math.cos(pitch) * Math.sin(yaw),
    center[2] + dist * Math.sin(pitch)
  ];
  let fwd = [center[0]-cam[0], center[1]-cam[1], center[2]-cam[2]];
  let fn = Math.hypot(...fwd); fwd = fwd.map(v => v/fn);
  let right = [fwd[1]*1 - fwd[2]*0, fwd[2]*0 - fwd[0]*1, 0];
  right = [fwd[1], -fwd[0], 0];
  let rn = Math.hypot(...right) || 1; right = right.map(v => v/rn);
  const up = [right[1]*fwd[2]-right[2]*fwd[1], right[2]*fwd[0]-right[0]*fwd[2], right[0]*fwd[1]-right[1]*fwd[0]];

  // Ground grid
  ctx.strokeStyle = 'rgba(55, 78, 104, 0.45)'; ctx.lineWidth = 1;
  const gx0 = Math.floor(center[0]), gy0 = Math.floor(center[1]);
  for (let g = -3; g <= 4; g++) {{
    const a = project([gx0+g*0.5, gy0-2, 0], cam, right, up, fwd, w, h);
    const b = project([gx0+g*0.5, gy0+2.5, 0], cam, right, up, fwd, w, h);
    if (a && b) {{ ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }}
    const c = project([gx0-2, gy0+g*0.5, 0], cam, right, up, fwd, w, h);
    const d = project([gx0+2.5, gy0+g*0.5, 0], cam, right, up, fwd, w, h);
    if (c && d) {{ ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.stroke(); }}
  }}

  const drawSkel = (arr, isGt) => {{
    const pts = arr.map(p => project(p, cam, right, up, fwd, w, h));
    for (let ci = 0; ci < DATA.parents.length; ci++) {{
      const pi = DATA.parents[ci];
      if (pi >= 0 && pts[pi] && pts[ci]) {{
        const isArm = DATA.is_arm[ci];
        ctx.strokeStyle = isGt ? 'rgba(255,255,255,0.28)' : (isArm ? '#ffb02e' : '#56d6ff');
        ctx.lineWidth = isGt ? 2 : (isArm ? 5 : 4);
        ctx.beginPath(); ctx.moveTo(pts[pi][0], pts[pi][1]); ctx.lineTo(pts[ci][0], pts[ci][1]); ctx.stroke();
      }}
    }}
    return pts;
  }};

  if (document.getElementById('gtChk').checked) drawSkel(gtLinks, true);
  const pts = drawSkel(links, false);

  // Translucent 2-sigma Uncertainty Ghost Sphere around EE tool-tip
  const eePt = pts[DATA.ee_idx];
  const sig = DATA.ee_sigma[f];
  if (eePt && document.getElementById('ghostChk').checked) {{
    const rPx = Math.max(7, Math.min(150, (2.0 * sig / Math.max(eePt[2], 0.2)) * h * 1.15));
    const haz = sig > 0.06;
    ctx.fillStyle = haz ? 'rgba(255, 72, 72, 0.28)' : 'rgba(52, 230, 175, 0.22)';
    ctx.strokeStyle = haz ? 'rgba(255, 110, 96, 0.90)' : 'rgba(82, 248, 195, 0.85)';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(eePt[0], eePt[1], rPx, 0, Math.PI*2); ctx.fill(); ctx.stroke();
  }}
  if (eePt) {{
    ctx.fillStyle = '#ff503c';
    ctx.beginPath(); ctx.arc(eePt[0], eePt[1], 5, 0, Math.PI*2); ctx.fill();
  }}

  const lodNames = ['12B (2.88 kbps)', '8B (1.92 kbps)', '5B (1.20 kbps)'];
  document.getElementById('b-lod').textContent = 'LOD: ' + lodNames[DATA.lods[f]];
  const dropped = !DATA.pkt_arr[f];
  const bLink = document.getElementById('b-link');
  bLink.textContent = DATA.ood_fb[f] ? 'OOD FALLBACK (37B)' : (dropped ? 'PACKET DROP (KALMAN COAST)' : 'LINK: LOCKED');
  bLink.className = 'badge ' + ((dropped || DATA.ood_fb[f]) ? 'warn' : 'ok');
  document.getElementById('b-ee').textContent = 'EE Err: ' + DATA.ee_err_cm[f].toFixed(1) + ' cm';
  document.getElementById('b-sig').textContent = '2σ Ghost: ' + (200*sig).toFixed(1) + ' cm';
  document.getElementById('timeLbl').textContent = (f / 30).toFixed(2) + 's';
  scrub.value = f;

  if (playing) frame = (frame + 1) % DATA.T;
  requestAnimationFrame(draw);
}}
requestAnimationFrame(draw);
</script>
</body>
</html>"""
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 60s Split-Screen SBIR Demo & Interactive 3D Viewer.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--urdf", default=DEFAULT_EOD_URDF)
    ap.add_argument("--out-mp4", default="media/latentsync_sbir_demo_60s.mp4")
    ap.add_argument("--out-html", default="demo/robotics_twin.html")
    ap.add_argument("--duration-s", type=float, default=60.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_robotics_checkpoint(args.ckpt, args.urdf).to(device)
    model.eval()
    fk = model.fk
    ds = load_robotics_dataset(args.data)

    # Concatenate 5 diverse validation episodes + 1 OOD anomaly episode to cover 60s (1800 frames @ 30fps)!
    target_T = int(round(args.duration_s * 30))
    eps = []
    # Pick 1 episode from each regime in val + 1 from ood
    val_regs = ds["val"].get("regimes", None)
    picked = []
    if val_regs is not None:
        seen = set()
        for idx, r in enumerate(val_regs):
            if str(r) not in seen:
                picked.append((ds["val"], idx, str(r)))
                seen.add(str(r))
    else:
        for idx in range(min(5, len(ds["val"]["q"]))):
            picked.append((ds["val"], idx, f"ep{idx}"))
    if "ood" in ds and len(ds["ood"]["q"]) > 0:
        picked.append((ds["ood"], 0, "ood_anomaly"))

    fields = ("base_pos", "base_rpy", "base_lin_vel", "base_ang_vel", "q", "dq", "foot_contacts", "ee_pos", "foot_pos")
    cat = {k: [] for k in fields}
    regime_labels: List[str] = []
    total = 0
    ep_cursor = 0
    while total < target_T:
        sp_dict, idx, rname = picked[ep_cursor % len(picked)]
        ep_len = sp_dict["q"].shape[1]
        take = min(ep_len, target_T - total)
        for k in fields:
            cat[k].append(sp_dict[k][idx, :take])
        regime_labels.extend([rname] * take)
        total += take
        ep_cursor += 1

    seq = {k: torch.as_tensor(np.concatenate(cat[k], axis=0), dtype=torch.float32, device=device).unsqueeze(0) for k in fields}
    T = target_T

    # Realistic 60s EW Jamming Scenario:
    #   0-15s:  12B (2.88 kbps), 10% bursty loss
    #  15-30s:  12B (2.88 kbps), 30% bursty loss + 500ms blackout @ 22s
    #  30-42s:   8B (1.92 kbps), 30% bursty loss + 500ms blackout @ 36s
    #  42-52s:   5B (1.20 kbps), 50% severe EW jamming
    #  52-60s:  12B + OOD Anomaly 37B Fallback trigger
    mask_np = np.ones((1, T), dtype=bool)
    lod_np = np.zeros((1, T), dtype=np.int64)
    loss_profile = np.zeros(T, dtype=np.float32)

    m1, _ = simulate_ddil_channel(1, 450, DDILChannelConfig(loss_rate=0.10, mean_burst_len=3.5), seed=11)
    m2, _ = simulate_ddil_channel(1, 450, DDILChannelConfig(loss_rate=0.30, mean_burst_len=5.0, blackout_window=(210, 228)), seed=22)
    m3, _ = simulate_ddil_channel(1, 360, DDILChannelConfig(loss_rate=0.30, mean_burst_len=5.0, blackout_window=(180, 198)), seed=33)
    m4, _ = simulate_ddil_channel(1, 300, DDILChannelConfig(loss_rate=0.50, mean_burst_len=6.0), seed=44)
    m5, _ = simulate_ddil_channel(1, max(1, T - 1560), DDILChannelConfig(loss_rate=0.25, mean_burst_len=4.0), seed=55)

    segs = [(0, 450, m1, 0, 10.0), (450, 900, m2, 0, 30.0), (900, 1260, m3, 1, 30.0), (1260, 1560, m4, 2, 50.0), (1560, T, m5, 0, 25.0)]
    for s0, s1, mseg, lv, lp in segs:
        s1c = min(T, s1)
        if s0 >= T: break
        mask_np[0, s0:s1c] = mseg[0, : s1c - s0]
        lod_np[0, s0:s1c] = lv
        loss_profile[s0:s1c] = lp

    with torch.no_grad():
        lod_t = torch.as_tensor(lod_np, dtype=torch.long, device=device)
        ood_flag, _, _ = model.encoder_ood_check(seq, lod_t, ee_err_thresh_m=0.12)
        out = model.forward_rollout(seq, torch.as_tensor(mask_np, dtype=torch.bool, device=device), lod_schedule=lod_t, fb_mask=ood_flag)
        gt_links = fk.fk_torch(seq["base_pos"], seq["base_rpy"], seq["q"])[0].cpu().numpy()
        pred_links = out["link_pos"][0].cpu().numpy()
        pred_bp = out["base_pos"][0].cpu().numpy()
        gt_bp = seq["base_pos"][0].cpu().numpy()
        ee_err_cm = (torch.linalg.norm(out["ee_pos"][0] - seq["ee_pos"][0], dim=-1) * 100.0).cpu().numpy()
        ee_sigma_m = out["ee_sigma_radius"][0].cpu().numpy()
        contact_probs = torch.sigmoid(out["contact_logits"][0]).cpu().numpy()
        ood_np = ood_flag[0].cpu().numpy()

    # 1. Export interactive offline HTML viewer (first 600 frames = 20s slice to keep HTML snappy & <3MB)
    html_T = min(T, 600)
    html_data = {
        "T": html_T,
        "ee_idx": fk.ee_link_idx,
        "parents": fk.link_parent_idx,
        "is_arm": [("arm" in n.lower() or "ee" in n.lower() or "grip" in n.lower()) for n in fk.link_names],
        "pred_links": np.round(pred_links[:html_T], 3).tolist(),
        "gt_links": np.round(gt_links[:html_T], 3).tolist(),
        "ee_sigma": np.round(ee_sigma_m[:html_T], 4).tolist(),
        "ee_err_cm": np.round(ee_err_cm[:html_T], 2).tolist(),
        "lods": lod_np[0, :html_T].tolist(),
        "pkt_arr": mask_np[0, :html_T].tolist(),
        "ood_fb": ood_np[:html_T].tolist(),
    }
    _write_interactive_html(fk, html_data, args.out_html)
    print(f"[demo] Wrote interactive 3D EOD Digital Twin viewer -> {args.out_html}")

    # 2. Generate genuine 3 kbps H.265/x265 jammed left-panel video via FFmpeg
    if shutil.which("ffmpeg") is None:
        print("[demo] WARNING: ffmpeg not found, skipping MP4 render.")
        return

    panel_w, panel_h = 620, 490
    full_w, full_h = 1280, 720
    f_title = _load_font(20)
    f_hud = _load_font(15)
    f_sm = _load_font(13)

    print(f"[demo] Rendering {T} frames ({args.duration_s:.0f}s) of raw camera feed for real 3 kbps H.265 encoding...")
    with tempfile.TemporaryDirectory() as tmpd:
        raw_cam_path = os.path.join(tmpd, "cam_raw.mp4")
        jammed_cam_path = os.path.join(tmpd, "cam_3kbps_h265.mp4")

        p_raw = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{panel_w}x{panel_h}", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", raw_cam_path,
            ],
            stdin=subprocess.PIPE,
        )
        for t in range(T):
            ang = -0.68 + 0.25 * math.sin(t * 0.012)
            cam_img = _render_eod_panel(fk, gt_links[t], gt_bp[t], panel_w, panel_h, cam_angle=ang, dark_bg=(22, 27, 32))
            p_raw.stdin.write(cam_img.tobytes())
        p_raw.stdin.close()
        p_raw.wait()

        # Compress camera feed at genuine 3 kbps with libx265 (strict tactical link VBV!)
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-i", raw_cam_path,
                "-c:v", "libx265", "-preset", "fast",
                "-b:v", "3k", "-maxrate", "3k", "-bufsize", "6k",
                "-x265-params", "log-level=error:keyint=120",
                "-pix_fmt", "yuv420p", jammed_cam_path,
            ],
            check=True,
        )
        real_kbps = (os.path.getsize(jammed_cam_path) * 8.0) / (args.duration_s * 1000.0)
        print(f"[demo] Real H.265 jammed feed encoded at {real_kbps:.2f} kbps. Decoding & compositing 60s split-screen MP4...")

        p_dec = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-i", jammed_cam_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE,
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.out_mp4)), exist_ok=True)
        p_out = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{full_w}x{full_h}", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", args.out_mp4,
            ],
            stdin=subprocess.PIPE,
        )

        frame_bytes = panel_w * panel_h * 3
        last_left = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
        last_drop_hold = 0

        for t in range(T):
            raw_b = p_dec.stdout.read(frame_bytes)
            if len(raw_b) == frame_bytes:
                # Simulate jammed video stall during bursty drops (video stalls until I-frame!)
                if mask_np[0, t] and last_drop_hold == 0:
                    last_left = np.frombuffer(raw_b, dtype=np.uint8).reshape(panel_h, panel_w, 3).copy()
                elif not mask_np[0, t]:
                    last_drop_hold = 18  # GOP stall penalty
                else:
                    last_drop_hold = max(0, last_drop_hold - 1)

            ang = -0.68 + 0.25 * math.sin(t * 0.012)
            right_img = _render_eod_panel(
                fk, pred_links[t], pred_bp[t], panel_w, panel_h, cam_angle=ang,
                gt_ee=gt_links[t, fk.ee_link_idx], ee_sigma_m=float(ee_sigma_m[t]),
                contacts=contact_probs[t], is_ood_fb=bool(ood_np[t]),
            )

            canvas = Image.new("RGB", (full_w, full_h), (10, 14, 20))
            canvas.paste(Image.fromarray(last_left), (14, 62))
            canvas.paste(right_img, (646, 62))
            draw = ImageDraw.Draw(canvas)

            # Top Banner
            draw.rectangle([0, 0, full_w, 54], fill=(16, 24, 34))
            draw.text((18, 15), "LATENTSYNC v5  |  19-DoF EOD ROBOTIC TELEOPERATION UNDER DDIL EW JAMMING", fill=(124, 212, 255), font=f_title)
            draw.text((1140, 17), f"T = {t*ROBOT_DT:05.2f}s / {args.duration_s:.0f}s", fill=(210, 225, 240), font=f_hud)

            # Panel Headers
            draw.rectangle([14, 62, 14 + panel_w, 92], fill=(42, 18, 22))
            draw.text((24, 69), f"BASELINE: H.265 / x265 VIDEO ({real_kbps:.1f} kbps) — NO 3D DEPTH / SLIDESHOW", fill=(255, 145, 145), font=f_sm)

            lod_i = int(lod_np[0, t])
            spec = ROBOTICS_LOD_SPECS[lod_i]
            draw.rectangle([646, 62, 646 + panel_w, 92], fill=(16, 42, 34))
            draw.text(
                (656, 69),
                f"LATENTSYNC v5 DIGITAL TWIN: {spec.total_bytes}B/tick ({spec.kbps_at(30.0):.2f} kbps) | {regime_labels[t].upper()}",
                fill=(120, 250, 190), font=f_sm,
            )

            # Live Drop / Blackout / OOD Alert Badge on Right Panel
            if ood_np[t]:
                draw.rectangle([660, 102, 955, 130], fill=(185, 42, 42))
                draw.text((670, 108), "OOD ANOMALY DETECTED -> 37B FALLBACK", fill=(255, 255, 255), font=f_sm)
            elif not mask_np[0, t]:
                draw.rectangle([660, 102, 955, 130], fill=(168, 92, 20))
                draw.text((670, 108), f"LINK DROP ({loss_profile[t]:.0f}% EW) -> KALMAN COAST", fill=(255, 255, 255), font=f_sm)
            else:
                draw.rectangle([660, 102, 910, 130], fill=(20, 74, 52))
                draw.text((670, 108), f"EW LOSS {loss_profile[t]:.0f}% | MATRYOSHKA {spec.total_bytes}B", fill=(160, 255, 210), font=f_sm)

            # Bottom Telemetry & Oscilloscope Strip (EE Error vs 2-Sigma Uncertainty Envelope)
            draw.rectangle([14, 562, full_w - 14, full_h - 12], fill=(15, 22, 31), outline=(38, 56, 78))
            draw.text(
                (28, 572),
                f"EE 3D Error: {ee_err_cm[t]:5.2f} cm  |  Predicted 2σ Ghost Bound: {200.0*ee_sigma_m[t]:5.2f} cm  |  "
                f"Feet Contact: FL={'ON' if contact_probs[t,0]>=0.5 else '--'} FR={'ON' if contact_probs[t,1]>=0.5 else '--'} "
                f"RL={'ON' if contact_probs[t,2]>=0.5 else '--'} RR={'ON' if contact_probs[t,3]>=0.5 else '--'}",
                fill=(215, 232, 248), font=f_hud,
            )

            # Scrolling 180-tick (6s) oscilloscope of True EE Error vs 2-sigma Envelope
            gx0, gy0, gw, gh = 28, 600, full_w - 56, 98
            draw.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=(10, 15, 22), outline=(32, 46, 64))
            win_n = 180
            t_start = max(0, t - win_n + 1)
            pts_err, pts_sig = [], []
            for k in range(t_start, t + 1):
                px = gx0 + int(((k - t_start) / max(win_n - 1, 1)) * gw)
                if not mask_np[0, k]:
                    draw.line([(px, gy0), (px, gy0 + gh)], fill=(65, 24, 28), width=2)
                ey = gy0 + gh - int(min(ee_err_cm[k], 30.0) / 30.0 * (gh - 6)) - 3
                sy = gy0 + gh - int(min(200.0 * ee_sigma_m[k], 30.0) / 30.0 * (gh - 6)) - 3
                pts_err.append((px, ey))
                pts_sig.append((px, sy))
            if len(pts_sig) >= 2:
                draw.line(pts_sig, fill=(72, 240, 185), width=2)
                draw.line(pts_err, fill=(255, 176, 56), width=2)
            draw.text((gx0 + 8, gy0 + 4), "ORANGE = True EE Error (cm)   |   GREEN = Predicted 2σ Confidence Envelope   |   RED BARS = Packet Drops / Blackouts", fill=(155, 178, 200), font=f_sm)

            p_out.stdin.write(canvas.tobytes())

        p_dec.stdout.close(); p_dec.wait()
        p_out.stdin.close(); p_out.wait()

    mb = os.path.getsize(args.out_mp4) / (1024.0 * 1024.0)
    print(f"[demo] Rendered 60s SBIR split-screen demo ({mb:.2f} MB) -> {args.out_mp4}")


if __name__ == "__main__":
    main()
