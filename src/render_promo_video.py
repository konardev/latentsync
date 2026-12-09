"""
Studio-Grade Social Media Motion Graphic Renderer for LatentSync SLDC v4
  - Resolution: 1920x1080 @ 60 fps (42.0 seconds = 2,520 frames, H.264 High Profile yuv420p +faststart)
  - Real Data: Runs actual trained `artifacts/sldc_v4_medium.pt` on real LAFAN1 Subject 5 + Official CMU Zero-Shot
    streams, comparing Ground Truth vs SLDC v4 (23B + Contact-IK) vs Curvilinear-DR (38B) under 30% GE loss & 500ms blackout.
  - Visuals: Anti-aliased Windows TrueType typography, depth-sorted tapered 3D bone capsules, dynamic shadows,
    glowing floor foot-skid trails, live data charts, 10,240-avatar LOD stadium pullback, RTX 4090 GPU optical bloom.
  - Audio: Custom beat-synced (120 BPM) 48 kHz stereo synth + motion-design SFX soundtrack muxed via FFmpeg.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import wave
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from channel import generate_packet_mask
from cmu_zeroshot import load_cmu_zeroshot
from lafan1_ingest import (
    CANONICAL_PARENTS,
    DT,
    NUM_BONES,
    fk_from_bone_dirs_np,
    load_all_lafan1,
)
from metrics_v2 import evaluate_classical_dr_v2
from model_v2 import SLDCv2
from train_v2 import to_gpu_v2

ROOT = os.path.dirname(os.path.dirname(__file__))
ART = os.path.join(ROOT, "artifacts")
MEDIA = os.path.join(ROOT, "media")
FONTS_DIR = r"C:\Windows\Fonts"

W, H = 1920, 1080
FPS = 60
DURATION = 42.0
TOTAL_FRAMES = int(DURATION * FPS)

# Palette (RGB)
BG_TOP = (6, 10, 20)
BG_BOT = (11, 17, 32)
CYAN = (56, 189, 248)
EMERALD = (34, 197, 94)
EMERALD_HI = (74, 222, 128)
VIOLET = (168, 85, 247)
CRIMSON = (239, 68, 68)
AMBER = (245, 158, 11)
WHITE = (248, 250, 252)
SLATE = (148, 163, 184)
MUTED = (100, 116, 139)
CARD_BG = (15, 23, 42, 212)
CARD_BORDER = (51, 65, 85, 220)


# =============================================================================
# Easing & Math Utilities
# =============================================================================
def clamp(x: float, a: float = 0.0, b: float = 1.0) -> float:
    return a if x < a else (b if x > b else x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_quint(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 5


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def ease_out_back(t: float) -> float:
    t = clamp(t)
    c1, c3 = 1.45, 2.45
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp((x - edge0) / max(1e-6, edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def rgba(rgb: Tuple[int, int, int], a: float) -> Tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(clamp(a) * 255))


# =============================================================================
# Font Cache
# =============================================================================
_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    key = (kind, size)
    if key not in _FONT_CACHE:
        files = {
            "bold": "segoeuib.ttf",
            "semi": "seguisb.ttf" if os.path.exists(os.path.join(FONTS_DIR, "seguisb.ttf")) else "segoeuib.ttf",
            "reg": "segoeui.ttf",
            "light": "segoeuil.ttf",
            "mono": "consolab.ttf",
            "monoreg": "consola.ttf",
            "display": "bahnschrift.ttf",
        }
        p = os.path.join(FONTS_DIR, files.get(kind, "segoeui.ttf"))
        _FONT_CACHE[key] = ImageFont.truetype(p, size)
    return _FONT_CACHE[key]


# =============================================================================
# Real MoCap Data Preparation (Trained SLDC v4 + LAFAN1 Subject 5 + CMU Zero-Shot)
# =============================================================================
def prepare_real_mocap_streams(device: torch.device) -> dict:
    print("Preparing real LAFAN1 Subject 5 & CMU Zero-Shot streams through trained SLDC v4...", flush=True)
    ck = torch.load(os.path.join(ART, "sldc_v4_medium.pt"), map_location=device, weights_only=False)
    model = SLDCv2(**ck["config"]).to(device).eval()
    model.load_state_dict(ck["state_dict"])

    lafan5 = [c for c in load_all_lafan1() if c["subject"] == "subject5"]
    # Pick energetic high-speed LAFAN1 Subject 5 clip (`run` or `obstacles`)
    run_clips = [c for c in lafan5 if c["action_family"] == "run"]
    obs_clips = [c for c in lafan5 if c["action_family"] == "obstacles"]
    hero_clip = obs_clips[0] if obs_clips else run_clips[0]
    run_clip = run_clips[0] if run_clips else hero_clip

    def slice_clip(c: dict, start: int, length: int) -> dict:
        s = min(start, max(0, c["num_frames"] - length - 1))
        sl = slice(s, s + length)
        rx = c["root_x"][sl].astype(np.float32).copy()
        rz = c["root_z"][sl].astype(np.float32).copy()
        rx -= rx[0]
        rz -= rz[0]
        ds = {
            "root_x": rx[None],
            "root_z": rz[None],
            "root_y": c["root_y"][sl].astype(np.float32)[None],
            "root_yaw": c["root_yaw"][sl].astype(np.float32)[None],
            "v_fwd": c["v_fwd"][sl].astype(np.float32)[None],
            "v_lat": c["v_lat"][sl].astype(np.float32)[None],
            "v_yaw": c["v_yaw"][sl].astype(np.float32)[None],
            "bone_dirs": c["bone_dirs"][sl].astype(np.float32)[None],
            "rig_lengths": c["rig_lengths"].astype(np.float32)[None],
            "leg_len": np.array([c["leg_len"]], dtype=np.float32),
        }
        ds["joints"] = fk_from_bone_dirs_np(
            ds["root_x"], ds["root_z"], ds["root_y"], ds["root_yaw"],
            ds["bone_dirs"], ds["rig_lengths"][:, None, :],
        )
        return ds

    # 1) Hero Stage Clip (10.5 seconds = 315 ticks @ 30 Hz) with 30% GE loss + 500ms blackout at ticks 120..135!
    T_hero = 330
    hero_ds = slice_clip(hero_clip, start=420, length=T_hero)
    hero_gpu = to_gpu_v2(hero_ds, device)
    # Use 10Hz-30Hz mix or 30% GE bursty loss with explicit 500ms blackout at ticks [120, 135)
    mask_hero = generate_packet_mask(1, T_hero, 0.30, "gilbert_elliott", 5.0, send_stride=1, blackout_window=(120, 135), seed=404)
    with torch.no_grad():
        sldc_hero = model.forward_rollout(hero_gpu, torch.as_tensor(mask_hero, device=device), lod=0, smooth_blend=True, enable_contact_ik=True)
        sldc_hero_j = sldc_hero["joints"][0].cpu().numpy()
        sldc_hero_c = torch.sigmoid(sldc_hero["contact_logits"][0]).cpu().numpy()
    curv_hero_j = evaluate_classical_dr_v2(hero_ds, mask_hero, curvilinear=True)["joints"][0]
    gt_hero_j = hero_ds["joints"][0]

    # 2) Opening Hook Sprinter Clip (210 ticks @ 30 Hz)
    hook_ds = slice_clip(run_clip, start=310, length=210)
    hook_j = hook_ds["joints"][0]

    # 3) Official CMU Zero-Shot Clip (86_02 multi-action, 240 ticks @ 30 Hz, 30% GE loss, 0% fine-tuning!)
    cmu_clips = load_cmu_zeroshot()
    cmu_pick = [c for c in cmu_clips if c["clip_name"] == "86_02"][0]
    T_cmu = 240
    cmu_ds = slice_clip(cmu_pick, start=340, length=T_cmu)
    cmu_gpu = to_gpu_v2(cmu_ds, device)
    mask_cmu = generate_packet_mask(1, T_cmu, 0.30, "gilbert_elliott", 5.0, send_stride=1, seed=707)
    with torch.no_grad():
        sldc_cmu = model.forward_rollout(cmu_gpu, torch.as_tensor(mask_cmu, device=device), lod=0, smooth_blend=True, enable_contact_ik=True)
        sldc_cmu_j = sldc_cmu["joints"][0].cpu().numpy()
    gt_cmu_j = cmu_ds["joints"][0]

    # 4) Cross-Rig & Crowd Base Pose Sequence (bone_dirs + root_y + root_yaw from LAFAN1 run/obstacles)
    crowd_ds = slice_clip(run_clip, start=260, length=300)

    # Load verified metrics JSONs
    with open(os.path.join(ART, "hardening_results.json"), "r", encoding="utf-8") as f:
        hard = json.load(f)
    with open(os.path.join(ART, "phase5_verification.json"), "r", encoding="utf-8") as f:
        p5 = json.load(f)

    return {
        "hook_j": hook_j,
        "hero_gt": gt_hero_j,
        "hero_sldc": sldc_hero_j,
        "hero_curv": curv_hero_j,
        "hero_mask": mask_hero[0],
        "hero_contact": sldc_hero_c,
        "cmu_gt": gt_cmu_j,
        "cmu_sldc": sldc_cmu_j,
        "cmu_mask": mask_cmu[0],
        "crowd_ds": crowd_ds,
        "hard": hard,
        "p5": p5,
    }


def sample_joints_interp(arr: np.ndarray, t_sec: float, hz: float = 30.0) -> np.ndarray:
    """Smooth linear frame interpolation from 30 Hz MoCap to 60 fps video."""
    f = (t_sec * hz) % (len(arr) - 1)
    i0 = int(f)
    i1 = min(i0 + 1, len(arr) - 1)
    a = f - i0
    return arr[i0] * (1.0 - a) + arr[i1] * a


def compute_rig_skeleton(crowd_ds: dict, t_sec: float, arm_m: float, leg_m: float, torso_m: float, invert_y: bool = False) -> np.ndarray:
    T = crowd_ds["root_x"].shape[1]
    f = (t_sec * 30.0) % (T - 1)
    i0 = int(f)
    i1 = min(i0 + 1, T - 1)
    a = f - i0
    bd = crowd_ds["bone_dirs"][0, i0] * (1.0 - a) + crowd_ds["bone_dirs"][0, i1] * a
    bd = bd / np.maximum(np.linalg.norm(bd, axis=-1, keepdims=True), 1e-6)
    if invert_y:
        bd = bd.copy()
        bd[:, 1] = -bd[:, 1]
    lens = crowd_ds["rig_lengths"][0].copy()
    lens[0:4] *= torso_m
    lens[4:10] *= arm_m
    lens[10:16] *= leg_m
    new_ll = 0.5 * ((lens[11] + lens[12]) + (lens[14] + lens[15]))
    ratio = new_ll / float(crowd_ds["leg_len"][0])
    ry = (1.12 if invert_y else float(crowd_ds["root_y"][0, i0] * (1 - a) + crowd_ds["root_y"][0, i1] * a)) * ratio
    yaw = float(crowd_ds["root_yaw"][0, i0])
    j = fk_from_bone_dirs_np(
        np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32),
        np.array([ry], dtype=np.float32), np.array([yaw], dtype=np.float32),
        bd[None], lens[None],
    )[0]
    return j


# =============================================================================
# 3D Perspective Camera & Glowing Volumetric Skeleton Renderer
# =============================================================================
class Cam3D:
    def __init__(self, cx: float, cy: float, cz: float, yaw: float, pitch: float, dist: float, focal: float, sx: float, sy: float):
        self.cx, self.cy, self.cz = cx, cy, cz
        self.cyaw, self.syaw = math.cos(yaw), math.sin(yaw)
        self.cp, self.sp = math.cos(pitch), math.sin(pitch)
        self.dist, self.focal = dist, focal
        self.sx, self.sy = sx, sy

    def project(self, x: float, y: float, z: float) -> Tuple[float, float, float] | None:
        dx, dy, dz = x - self.cx, y - self.cy, z - self.cz
        rx = dx * self.cyaw - dz * self.syaw
        rz1 = dx * self.syaw + dz * self.cyaw
        ry = dy * self.cp - rz1 * self.sp
        rz = dy * self.sp + rz1 * self.cp + self.dist
        if rz < 0.25:
            return None
        inv = self.focal / rz
        return (self.sx + rx * inv, self.sy - ry * inv, rz)


def draw_floor_grid(
    draw: ImageDraw.ImageDraw, cam: Cam3D, radius: float = 7.0, step: float = 0.75,
    color=CYAN, alpha: float = 0.16, y_lvl: float = 0.0,
    clip_box: Tuple[int, int, int, int] | None = None,
):
    gx0 = math.floor(cam.cx / step) * step
    gz0 = math.floor(cam.cz / step) * step
    n = int(radius / step)

    def draw_seg(p1, p2, col):
        if not (p1 and p2):
            return
        x1, y1, _ = p1
        x2, y2, _ = p2
        if clip_box is not None:
            bx0, by0, bx1, by1 = clip_box
            # Simple Cohen-Sutherland / segment clip via parametric t
            dx, dy = x2 - x1, y2 - y1
            t0, t1 = 0.0, 1.0
            for p, q in ((-dx, x1 - bx0), (dx, bx1 - x1), (-dy, y1 - by0), (dy, by1 - y1)):
                if abs(p) < 1e-8:
                    if q < 0:
                        return
                else:
                    r = q / p
                    if p < 0:
                        if r > t1: return
                        if r > t0: t0 = r
                    else:
                        if r < t0: return
                        if r < t1: t1 = r
            nx1, ny1 = x1 + t0 * dx, y1 + t0 * dy
            nx2, ny2 = x1 + t1 * dx, y1 + t1 * dy
            draw.line([nx1, ny1, nx2, ny2], fill=col, width=1)
        else:
            draw.line([x1, y1, x2, y2], fill=col, width=1)

    for i in range(-n, n + 1):
        fade = max(0.0, 1.0 - abs(i) / (n + 0.5))
        col = rgba(color, alpha * (0.35 + 0.65 * fade))
        x = gx0 + i * step
        draw_seg(cam.project(x, y_lvl, gz0 - radius), cam.project(x, y_lvl, gz0 + radius), col)
        z = gz0 + i * step
        draw_seg(cam.project(gx0 - radius, y_lvl, z), cam.project(gx0 + radius, y_lvl, z), col)


def draw_skeleton_3d(
    base_draw: ImageDraw.ImageDraw,
    glow_draw: ImageDraw.ImageDraw,
    cam: Cam3D,
    joints: np.ndarray,
    color: Tuple[int, int, int],
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    thickness: float = 1.0,
    alpha: float = 1.0,
    shadow: bool = True,
    highlight_feet: Tuple[float, float] | None = None,
):
    ox, oy, oz = offset
    # Soft ground contact shadow under pelvis + feet
    if shadow:
        px, pz = float(joints[0, 0]) + ox, float(joints[0, 2]) + oz
        sh_pts = []
        for ang_i in range(16):
            ang = ang_i * (2 * math.pi / 16)
            pr = cam.project(px + 0.34 * math.cos(ang), 0.005, pz + 0.34 * math.sin(ang))
            if pr:
                sh_pts.append((pr[0], pr[1]))
        if len(sh_pts) >= 4:
            base_draw.polygon(sh_pts, fill=(2, 5, 12, int(130 * alpha)))

    # Project all 17 joints
    proj = [cam.project(float(joints[j, 0]) + ox, float(joints[j, 1]) + oy, float(joints[j, 2]) + oz) for j in range(17)]

    # Depth-sort bones back-to-front (painter's algorithm)
    bones = []
    for c in range(1, 17):
        p = CANONICAL_PARENTS[c]
        if proj[p] and proj[c]:
            avg_z = 0.5 * (proj[p][2] + proj[c][2])
            bones.append((avg_z, p, c))
    bones.sort(key=lambda t: -t[0])

    bright = tuple(min(255, int(v * 1.25 + 35)) for v in color)
    for avg_z, p, c in bones:
        x1, y1, _ = proj[p]
        x2, y2, _ = proj[c]
        scale = clamp(cam.focal / max(avg_z, 1.0) / 170.0, 0.45, 2.2)
        w_outer = max(2, int(round((8.5 if c <= 3 else 6.2) * thickness * scale)))
        w_core = max(1, int(round(w_outer * 0.48)))
        base_draw.line([x1, y1, x2, y2], fill=rgba(color, 0.92 * alpha), width=w_outer)
        base_draw.line([x1, y1, x2, y2], fill=rgba(bright, 0.95 * alpha), width=w_core)
        if alpha > 0.55:
            glow_draw.line([x1, y1, x2, y2], fill=rgba(color, 0.72 * alpha), width=max(2, int(w_outer * 1.15)))

    # Head & key joints
    for j in (0, 2, 4, 7, 10, 12, 13, 15, 16):
        if proj[j]:
            x, y, z = proj[j]
            scale = clamp(cam.focal / max(z, 1.0) / 170.0, 0.45, 2.2)
            rad = (12.0 if j == 4 else 5.2) * thickness * scale
            base_draw.ellipse([x - rad, y - rad, x + rad, y + rad], fill=rgba(bright, alpha))
            if j == 4 and alpha > 0.5:
                glow_draw.ellipse([x - rad * 1.1, y - rad * 1.1, x + rad * 1.1, y + rad * 1.1], fill=rgba(color, 0.8 * alpha))

    # Optional glowing ground contact ring under locked stance feet!
    if highlight_feet is not None:
        for fi, prob in ((13, highlight_feet[0]), (16, highlight_feet[1])):
            if prob > 0.52:
                fx, fz = float(joints[fi, 0]) + ox, float(joints[fi, 2]) + oz
                ring = []
                rad_m = 0.14 + 0.04 * (1.0 - prob)
                for k in range(18):
                    a = k * (2 * math.pi / 18)
                    pr = cam.project(fx + rad_m * math.cos(a), 0.015, fz + rad_m * math.sin(a))
                    if pr:
                        ring.append((pr[0], pr[1]))
                if len(ring) >= 6:
                    ring.append(ring[0])
                    glow_draw.line(ring, fill=rgba(EMERALD_HI, 0.95 * prob), width=3)
                    base_draw.line(ring, fill=rgba(WHITE, 0.85 * prob), width=2)


# =============================================================================
# Reusable Glass UI Primitives
# =============================================================================
def draw_card(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], radius: int = 18, border_col=CARD_BORDER, fill_col=CARD_BG, border_w: int = 2):
    draw.rounded_rectangle(box, radius=radius, fill=fill_col, outline=border_col, width=border_w)


def draw_pill(draw: ImageDraw.ImageDraw, cx: int, cy: int, text: str, col: Tuple[int, int, int], fnt=None, alpha: float = 1.0, glow_draw=None):
    if fnt is None:
        fnt = font("mono", 22)
    bb = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = 22, 10
    box = (cx - tw // 2 - px, cy - th // 2 - py, cx + tw // 2 + px, cy + th // 2 + py)
    draw.rounded_rectangle(box, radius=999, fill=(col[0] // 7, col[1] // 7, col[2] // 7, int(220 * alpha)), outline=rgba(col, 0.85 * alpha), width=2)
    if glow_draw is not None:
        glow_draw.rounded_rectangle(box, radius=999, outline=rgba(col, 0.45 * alpha), width=3)
    draw.text((cx - tw // 2, cy - th // 2 - 2), text, font=fnt, fill=rgba(col, alpha))


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: int, y: int, text: str, font, fill):
    bb = draw.textbbox((0, 0), text, font=font)
    tw = bb[2] - bb[0]
    draw.text((cx - tw // 2, y), text, font=font, fill=fill)


# =============================================================================
# GPU Optical Bloom & Atmospheric Background (PyTorch RTX 4090)
# =============================================================================
class GpuCompositor:
    def __init__(self, device: torch.device):
        self.device = device
        # Precompute sleek vertical obsidian gradient + subtle dual radial glow background
        yy = torch.linspace(0, 1, H, device=device).view(H, 1, 1)
        xx = torch.linspace(0, 1, W, device=device).view(1, W, 1)
        top = torch.tensor(BG_TOP, dtype=torch.float32, device=device).view(1, 1, 3)
        bot = torch.tensor(BG_BOT, dtype=torch.float32, device=device).view(1, 1, 3)
        bg = top * (1 - yy) + bot * yy

        # Ambient cyan + emerald + violet soft volumetric vignette
        d1 = ((xx - 0.22) * 1.6) ** 2 + (yy - 0.35) ** 2
        d2 = ((xx - 0.78) * 1.6) ** 2 + (yy - 0.68) ** 2
        bg = bg + torch.exp(-d1 * 3.8) * torch.tensor([10.0, 34.0, 56.0], device=device)
        bg = bg + torch.exp(-d2 * 3.6) * torch.tensor([24.0, 14.0, 44.0], device=device)

        # Soft cinema vignette
        rv = ((xx - 0.5) * 1.35) ** 2 + ((yy - 0.5) * 1.15) ** 2
        vig = torch.clamp(1.0 - 0.42 * rv, 0.55, 1.0)
        self.bg = (bg * vig).clamp(0, 255)  # (H, W, 3)

        # Separable 1D Gaussian kernels for blazing-fast GPU bloom at 1/4 resolution (480x270)
        ks = 25
        sigma = 6.5
        ax = torch.arange(ks, device=device, dtype=torch.float32) - ks // 2
        k1 = torch.exp(-0.5 * (ax / sigma) ** 2)
        k1 = k1 / k1.sum()
        self.kx = k1.view(1, 1, 1, ks).repeat(3, 1, 1, 1)
        self.ky = k1.view(1, 1, ks, 1).repeat(3, 1, 1, 1)

    @torch.no_grad()
    def composite(self, fg_rgba: Image.Image, glow_rgba: Image.Image, bloom_gain: float = 0.85, fade_mul: float = 1.0) -> bytes:
        fg_np = np.array(fg_rgba, dtype=np.uint8, copy=True)
        gl_np = np.array(glow_rgba, dtype=np.uint8, copy=True)

        fg_t = torch.from_numpy(fg_np).to(self.device, dtype=torch.float32)
        gl_t = torch.from_numpy(gl_np).to(self.device, dtype=torch.float32)

        # Alpha-composite fg over static gradient bg
        a_fg = fg_t[:, :, 3:4] * (1.0 / 255.0)
        out = self.bg * (1.0 - a_fg) + fg_t[:, :, :3] * a_fg

        # Add multi-scale optical bloom from glow layer (downsampled 4x -> separable Gaussian -> upsampled)
        gl_rgb = (gl_t[:, :, :3] * (gl_t[:, :, 3:4] * (1.0 / 255.0))).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
        small = F.avg_pool2d(gl_rgb, kernel_size=4, stride=4)
        b1 = F.conv2d(small, self.kx, padding=(0, 12), groups=3)
        b1 = F.conv2d(b1, self.ky, padding=(12, 0), groups=3)
        b2 = F.conv2d(b1, self.kx, padding=(0, 12), groups=3)
        b2 = F.conv2d(b2, self.ky, padding=(12, 0), groups=3)
        bloom = F.interpolate(b1 * 0.65 + b2 * 0.55, size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)

        out = (out + bloom * bloom_gain) * fade_mul
        return out.clamp(0.0, 255.0).to(torch.uint8).cpu().numpy().tobytes()


# =============================================================================
# Scene Renderers
# =============================================================================
def render_scene_1_hook(t: float, fg: ImageDraw.ImageDraw, gl: ImageDraw.ImageDraw, D: dict):
    """0.0s - 5.5s: Scroll-stopping hook — real running LAFAN1 sprinter + 816B -> 23B packet compression."""
    p = t / 5.5
    # 3D real LAFAN1 sprinter centered slightly right
    j = sample_joints_interp(D["hook_j"], t * 1.15)
    cam = Cam3D(
        cx=float(j[0, 0]) - 0.75, cy=0.95, cz=float(j[0, 2]),
        yaw=0.55 + t * 0.14, pitch=0.33, dist=4.8 - 0.35 * ease_out_cubic(p),
        focal=1180, sx=W * 0.66, sy=H * 0.54,
    )
    draw_floor_grid(fg, cam, radius=8.5, step=0.75, color=CYAN, alpha=0.22)
    draw_skeleton_3d(fg, gl, cam, j, EMERALD_HI, thickness=1.25, alpha=1.0)

    # Top-left eyebrow pill
    a0 = ease_out_cubic(t / 0.45)
    draw_pill(fg, 250, 96, "LATENTSYNC · SLDC v4", CYAN, font("mono", 22), alpha=a0, glow_draw=gl)

    # Giant kinetic headline (left side)
    slide1 = int((1.0 - ease_out_quint(t / 0.65)) * 60)
    fg.text((92, 168 + slide1), "STREAMING", font=font("bold", 96), fill=rgba(WHITE, ease_out_cubic(t / 0.45)))
    fg.text((92, 266 + slide1), "3D HUMANS.", font=font("bold", 96), fill=rgba(EMERALD_HI, ease_out_cubic((t - 0.15) / 0.45)))
    gl.text((92, 266 + slide1), "3D HUMANS.", font=font("bold", 96), fill=rgba(EMERALD, 0.55 * ease_out_cubic((t - 0.15) / 0.45)))

    # Animated byte compression visualization (816 B -> 23 B)
    if t > 0.7:
        tp = ease_out_quint((t - 0.7) / 1.1)
        fg.text((96, 404), "Not video. Not giant transform matrices.", font=font("reg", 34), fill=rgba(SLATE, tp))

        # Left card: Raw 816 B fading/shrinking vs Hero 23 B glowing
        y_box = 492
        draw_card(fg, (92, y_box, 470, y_box + 178), radius=18, border_col=rgba(CRIMSON, 0.65 * tp))
        fg.text((120, y_box + 22), "RAW 3D MATRICES", font=font("mono", 20), fill=rgba(CRIMSON, tp))
        fg.text((120, y_box + 56), "816 B", font=font("bold", 62), fill=rgba(WHITE, 0.55 * tp))
        fg.text((120, y_box + 130), "195.8 kbps · explodes on loss", font=font("mono", 18), fill=rgba(MUTED, tp))
        # Strikethrough slash across 816 B once compressed
        if t > 1.8:
            st = ease_out_cubic((t - 1.8) / 0.35)
            fg.line([116, y_box + 95, int(lerp(116, 305, st)), y_box + 95], fill=rgba(CRIMSON, 0.9), width=6)

        # Animated compression arrow + flying glowing packets
        if t > 1.6:
            ta = ease_out_quint((t - 1.6) / 0.7)
            for k in range(4):
                frac = ((t * 1.8 + k * 0.25) % 1.0)
                px = int(lerp(485, 575, frac))
                py = y_box + 88
                fg.ellipse([px - 6, py - 6, px + 6, py + 6], fill=rgba(EMERALD_HI, ta))
                gl.ellipse([px - 8, py - 8, px + 8, py + 8], fill=rgba(EMERALD, 0.9 * ta))

            draw_card(fg, (590, y_box, 985, y_box + 178), radius=18, border_col=rgba(EMERALD, 0.95 * ta), border_w=3)
            gl.rounded_rectangle((590, y_box, 985, y_box + 178), radius=18, outline=rgba(EMERALD, 0.55 * ta), width=4)
            fg.text((618, y_box + 22), "SLDC v4 LATENT", font=font("mono", 20), fill=rgba(EMERALD_HI, ta))
            fg.text((618, y_box + 56), "23 B", font=font("bold", 66), fill=rgba(WHITE, ta))
            fg.text((795, y_box + 74), "35× smaller", font=font("mono", 24), fill=rgba(EMERALD_HI, ta))
            fg.text((618, y_box + 130), "5.52 kbps @30Hz · 1.84k @10Hz", font=font("mono", 18), fill=rgba(CYAN, ta))

    # Bottom punchline strip
    if t > 2.6:
        tb = ease_out_quint((t - 2.6) / 0.7)
        draw_card(fg, (92, 725, 985, 845), radius=16, border_col=rgba(CYAN, 0.45 * tb))
        fg.text((124, 748), "Opus / EnCodec for live 3D articulated motion.", font=font("bold", 32), fill=rgba(WHITE, tb))
        fg.text((124, 794), "1,000× smaller than video  ·  Survives 50% bursty UDP loss  ·  Zero-dep Rust & WASM", font=font("mono", 19), fill=rgba(SLATE, tb))

    # Live caption under 3D sprinter
    fg.text((W - 480, H - 72), "REAL UBISOFT LAFAN1 MOCAP · UNSEEN ACTOR", font=font("mono", 17), fill=rgba(SLATE, 0.85))


def render_scene_2_trilemma(t: float, fg: ImageDraw.ImageDraw, gl: ImageDraw.ImageDraw, D: dict):
    """5.5s - 11.5s: The Broadcast Scalability Trilemma — 0% -> 50% Loss Crossover Chart + Live Packet Loss Channel."""
    lt = t - 5.5
    enter = ease_out_quint(lt / 0.6)

    # Header
    draw_pill(fg, 250, 74, "THE PACKET LOSS PROBLEM", CRIMSON, font("mono", 20), alpha=enter, glow_draw=gl)
    fg.text((92, 114), "Classical Delta Coding Collapses Under Bursty Loss.", font=font("bold", 54), fill=rgba(WHITE, enter))
    fg.text((92, 180), "Official LAFAN1 Subject 5 (256 episodes)  ·  Gilbert-Elliott bursty UDP drops (0% → 50%)", font=font("reg", 26), fill=rgba(SLATE, enter))

    # LEFT BIG CARD: Animated 0% -> 50% Loss Crossover Chart
    cx0, cy0, cx1, cy1 = 92, 240, 1230, 960
    draw_card(fg, (cx0, cy0, cx1, cy1), radius=22, border_col=rgba(CYAN, 0.35 * enter))

    pad_l, pad_r, pad_t, pad_b = 115, 55, 65, 95
    gx0, gy0, gx1, gy1 = cx0 + pad_l, cy0 + pad_t, cx1 - pad_r, cy1 - pad_b
    gw, gh = gx1 - gx0, gy1 - gy0
    y_max = 26.0

    def sx(pct: float) -> float:
        return gx0 + (pct / 50.0) * gw

    def sy(cm: float) -> float:
        return gy1 - (cm / y_max) * gh

    # Grid lines & labels
    for pct in (0, 10, 20, 30, 40, 50):
        x = sx(pct)
        fg.line([x, gy0, x, gy1], fill=(51, 65, 85, 110), width=1)
        draw_centered_text(fg, int(x), gy1 + 16, f"{pct}%", font("mono", 22), rgba(SLATE, enter))
    for gy_v in (0, 5, 10, 15, 20, 25):
        y = sy(gy_v)
        fg.line([gx0, y, gx1, y], fill=(51, 65, 85, 110), width=1)
        fg.text((gx0 - 78, y - 13), f"{gy_v:2d}cm", font=font("mono", 20), fill=rgba(SLATE, enter))
    draw_centered_text(fg, (gx0 + gx1) // 2, cy1 - 38, "Bursty UDP Packet Loss (%)", font("semi", 22), rgba(SLATE, enter))

    # Animated curve reveal progress from 0% -> 50% over 3.2 seconds
    reveal_pct = ease_in_out_cubic((lt - 0.35) / 3.2) * 50.0
    sweep = D["hard"]["phase1_lafan1"]["loss_sweep"]

    def draw_series(key: str, col: Tuple[int, int, int], width: int, glow_it: bool = False):
        pts = []
        hit_top = False
        for i in range(len(sweep) - 1):
            p0, p1 = float(sweep[i]["loss_pct"]), float(sweep[i + 1]["loss_pct"])
            v0, v1 = float(sweep[i][key]["mpjpe_cm"]), float(sweep[i + 1][key]["mpjpe_cm"])
            if p0 > reveal_pct or v0 > y_max:
                break
            if not pts:
                pts.append((sx(p0), sy(v0)))
            if reveal_pct >= p1:
                if v1 > y_max:
                    f_top = (y_max - v0) / max(1e-6, v1 - v0)
                    pts.append((sx(lerp(p0, p1, f_top)), gy0))
                    hit_top = True
                    break
                pts.append((sx(p1), sy(v1)))
            else:
                frac = (reveal_pct - p0) / max(1e-6, p1 - p0)
                vp = lerp(v0, v1, frac)
                pp = lerp(p0, p1, frac)
                if vp > y_max:
                    f_top = (y_max - v0) / max(1e-6, v1 - v0)
                    pts.append((sx(lerp(p0, p1, f_top)), gy0))
                    hit_top = True
                else:
                    pts.append((sx(pp), sy(vp)))
                break
        if len(pts) >= 2:
            fg.line(pts, fill=rgba(col, 0.96), width=width)
            if glow_it:
                gl.line(pts, fill=rgba(col, 0.72), width=width + 3)
            for idx_p, (px, py) in enumerate(pts):
                if not (hit_top and idx_p == len(pts) - 1):
                    fg.ellipse([px - 6, py - 6, px + 6, py + 6], fill=rgba(col, 1.0))
            if hit_top:
                tx, ty = pts[-1]
                tri = [(tx, ty - 6), (tx - 10, ty + 14), (tx + 10, ty + 14)]
                fg.polygon(tri, fill=rgba(col, 1.0))
                gl.polygon(tri, fill=rgba(col, 0.9))

    draw_series("delta_gop15_30hz", CRIMSON, 6, glow_it=True)
    draw_series("curv_dr_10hz", AMBER, 4, glow_it=False)
    draw_series("curv_dr_30hz", VIOLET, 4, glow_it=False)
    draw_series("sldc_v4_10hz", CYAN, 5, glow_it=True)
    draw_series("sldc_v4_30hz", EMERALD_HI, 7, glow_it=True)

    # Callout badges cleanly positioned in open chart space (zero overlap!)
    if reveal_pct > 34:
        a_col = ease_out_cubic((reveal_pct - 34) / 10.0)
        draw_pill(fg, int(sx(40.5)), int(sy(17.5)), "GOP-15 DELTA (23B): 42.7 cm @ 50%", CRIMSON, font("mono", 19), alpha=a_col, glow_draw=gl)
    if reveal_pct > 42:
        a_win = ease_out_cubic((reveal_pct - 42) / 8.0)
        draw_pill(fg, int(sx(38.5)), int(sy(2.2)), "SLDC v4 (23B): 5.05 cm @ 50% LOSS", EMERALD_HI, font("mono", 20), alpha=a_win, glow_draw=gl)

    # Legend inside top-left of chart
    leg_items = [
        ("Broadcast GOP-15 Delta (23B)", CRIMSON),
        ("Curvilinear-DR @10Hz (38B)", AMBER),
        ("Curvilinear-DR @30Hz (38B)", VIOLET),
        ("SLDC v4 @10Hz (23B · 1.84k)", CYAN),
        ("SLDC v4 @30Hz (23B · 5.52k)", EMERALD_HI),
    ]
    for idx, (lbl, col) in enumerate(leg_items):
        ly = gy0 + 10 + idx * 34
        fg.rounded_rectangle((gx0 + 18, ly + 4, gx0 + 40, ly + 22), radius=5, fill=rgba(col, 1.0))
        fg.text((gx0 + 52, ly), lbl, font=font("mono", 20), fill=rgba(WHITE, 0.92 * enter))

    # RIGHT PANEL: Animated UDP Channel Visualization + 3 Takeaway Cards
    rx0, rx1 = 1270, 1830
    # Live animated packet pipe card
    draw_card(fg, (rx0, 240, rx1, 485), radius=20, border_col=rgba(CRIMSON, 0.55 * enter))
    fg.text((rx0 + 28, 264), "LIVE 30% BURSTY UDP CHANNEL", font=font("mono", 20), fill=rgba(CYAN, enter))
    # Server -> Client nodes
    fg.rounded_rectangle((rx0 + 28, 325, rx0 + 128, 415), radius=14, fill=(24, 38, 66, 230), outline=rgba(CYAN, 0.8), width=2)
    draw_centered_text(fg, rx0 + 78, 355, "SRV", font("mono", 26), WHITE)
    fg.rounded_rectangle((rx1 - 128, 325, rx1 - 28, 415), radius=14, fill=(14, 48, 34, 230), outline=rgba(EMERALD_HI, 0.9), width=2)
    draw_centered_text(fg, rx1 - 78, 355, "CLI", font("mono", 26), EMERALD_HI)
    fg.line([rx0 + 130, 370, rx1 - 130, 370], fill=(51, 65, 85, 180), width=3)

    # Flying packets (some shatter red in the middle, surviving ones glow emerald!)
    for k in range(7):
        pf = ((lt * 0.85 + k * 0.143) % 1.0)
        is_drop = (k in (2, 5))
        px = int(lerp(rx0 + 140, rx1 - 140, pf))
        if is_drop and pf > 0.48:
            # Crimson shatter burst!
            bf = clamp((pf - 0.48) / 0.25)
            bx = int(lerp(rx0 + 140, rx1 - 140, 0.50))
            for ang_i in range(6):
                a = ang_i * math.pi / 3.0 + 0.3
                r = 12 + bf * 36
                sx_p = bx + int(math.cos(a) * r)
                sy_p = 370 + int(math.sin(a) * r)
                fg.ellipse([sx_p - 4, sy_p - 4, sx_p + 4, sy_p + 4], fill=rgba(CRIMSON, 1.0 - bf))
                gl.ellipse([sx_p - 6, sy_p - 6, sx_p + 6, sy_p + 6], fill=rgba(CRIMSON, (1.0 - bf) * 0.8))
            if bf < 0.75:
                draw_centered_text(fg, bx, 316, "DROP", font("mono", 16), rgba(CRIMSON, 1.0 - bf))
        else:
            col = CRIMSON if is_drop else EMERALD_HI
            fg.rounded_rectangle((px - 18, 356, px + 18, 384), radius=7, fill=rgba(col, 0.95))
            gl.rounded_rectangle((px - 20, 354, px + 20, 386), radius=8, fill=rgba(col, 0.65))
    fg.text((rx0 + 28, 438), "Every SLDC packet is 100% self-contained & stateless", font=font("mono", 17), fill=rgba(SLATE, enter))

    # 3 crisp verdict cards on right
    cards = [
        ("BROADCAST GOP-15 DELTA", "17.4 cm @ 30% loss", "One dropped P-frame breaks the whole GOP", CRIMSON, 0.8),
        ("UNICAST RTT-ACK DELTA", "32.4 B · No Broadcast", "Per-client state breaks 1-to-N crowds", VIOLET, 1.4),
        ("SLDC v4 (23 B STATELESS)", "3.85 cm · 13.9 cm/s skate", "Beats 38B Curv-DR at 42% lower bitrate", EMERALD_HI, 2.0),
    ]
    for i, (k, big, sub, col, delay) in enumerate(cards):
        ca = ease_out_quint((lt - delay) / 0.65)
        y0 = 515 + i * 152
        draw_card(fg, (rx0, y0, rx1, y0 + 132), radius=18, border_col=rgba(col, (0.9 if i == 2 else 0.45) * ca), border_w=(3 if i == 2 else 2))
        if i == 2:
            gl.rounded_rectangle((rx0, y0, rx1, y0 + 132), radius=18, outline=rgba(col, 0.45 * ca), width=3)
        fg.text((rx0 + 26, y0 + 18), k, font=font("mono", 18), fill=rgba(col, ca))
        fg.text((rx0 + 26, y0 + 46), big, font=font("bold", 34), fill=rgba(WHITE, ca))
        fg.text((rx0 + 26, y0 + 92), sub, font=font("reg", 20), fill=rgba(SLATE, ca))


def render_scene_3_hero_3d(t: float, fg: ImageDraw.ImageDraw, gl: ImageDraw.ImageDraw, D: dict):
    """11.5s - 21.0s: THE SHOWSTOPPER — Real LAFAN1 Subject 5 Side-by-Side 3D + Foot-Skid Trails + 500ms Blackout!"""
    lt = t - 11.5
    enter = ease_out_quint(lt / 0.55)

    # Play through real LAFAN1 ticks 15 -> 300 smoothly (ticks 120..135 = 500ms TOTAL BLACKOUT right at lt ≈ 3.5s..4.0s!)
    tick_f = 15.0 + lt * 30.0
    tick_i = min(int(tick_f), len(D["hero_gt"]) - 1)
    in_blackout = (120 <= tick_i < 135)
    after_blackout = (135 <= tick_i < 165)

    gt_j = sample_joints_interp(D["hero_gt"], tick_f / 30.0)
    sl_j = sample_joints_interp(D["hero_sldc"], tick_f / 30.0)
    dr_j = sample_joints_interp(D["hero_curv"], tick_f / 30.0)
    c_prob = D["hero_contact"][tick_i]

    # Gentle cinematic camera orbit following the real human actor with crisp 3D floor perspective!
    cx, cz = float(gt_j[0, 0]), float(gt_j[0, 2])
    cam_yaw = 0.42 + math.sin(lt * 0.45) * 0.28
    cam_l = Cam3D(cx, 0.90, cz, cam_yaw, 0.36, 4.45, 1140, W * 0.27, H * 0.56)
    cam_r = Cam3D(cx, 0.90, cz, cam_yaw, 0.36, 4.45, 1140, W * 0.73, H * 0.56)

    # Split stage frames
    box_l = (46, 152, W // 2 - 14, H - 125)
    box_r = (W // 2 + 14, 152, W - 46, H - 125)
    draw_card(fg, box_l, radius=24, border_col=rgba(EMERALD_HI if not in_blackout else AMBER, 0.75 * enter), border_w=3)
    draw_card(fg, box_r, radius=24, border_col=rgba(VIOLET if not in_blackout else CRIMSON, 0.75 * enter), border_w=3)

    # Clipped 3D floor grids inside each split card
    draw_floor_grid(fg, cam_l, radius=4.8, step=0.65, color=EMERALD, alpha=0.18, clip_box=(box_l[0] + 6, box_l[1] + 6, box_l[2] - 6, box_l[3] - 6))
    draw_floor_grid(fg, cam_r, radius=4.8, step=0.65, color=VIOLET, alpha=0.18, clip_box=(box_r[0] + 6, box_r[1] + 6, box_r[2] - 6, box_r[3] - 6))

    # Glowing floor foot-skid trails over trailing 36 ticks (1.2 seconds)
    t_start = max(1, tick_i - 36)
    for k in range(t_start, tick_i):
        age = 1.0 - (tick_i - k) / 36.0
        for fi in (13, 16):
            # Only plot when GT foot is planted!
            gv = float(np.hypot(D["hero_gt"][k, fi, 0] - D["hero_gt"][k - 1, fi, 0], D["hero_gt"][k, fi, 2] - D["hero_gt"][k - 1, fi, 2]) / DT)
            if D["hero_gt"][k, fi, 1] < 0.14 and gv < 0.24:
                p_sl = cam_l.project(float(D["hero_sldc"][k, fi, 0]), 0.015, float(D["hero_sldc"][k, fi, 2]))
                p_dr = cam_r.project(float(D["hero_curv"][k, fi, 0]), 0.015, float(D["hero_curv"][k, fi, 2]))
                if p_sl:
                    r = 4.5
                    fg.ellipse([p_sl[0] - r, p_sl[1] - r, p_sl[0] + r, p_sl[1] + r], fill=rgba(EMERALD_HI, 0.85 * age))
                    gl.ellipse([p_sl[0] - r * 1.4, p_sl[1] - r * 1.4, p_sl[0] + r * 1.4, p_sl[1] + r * 1.4], fill=rgba(EMERALD, 0.65 * age))
                if p_dr:
                    # Connect consecutive planted Curv-DR foot positions to visibly show ice-skating streaks!
                    p_dr_prev = cam_r.project(float(D["hero_curv"][k - 1, fi, 0]), 0.015, float(D["hero_curv"][k - 1, fi, 2]))
                    if p_dr_prev:
                        fg.line([p_dr_prev[0], p_dr_prev[1], p_dr[0], p_dr[1]], fill=rgba(VIOLET, 0.9 * age), width=6)
                        gl.line([p_dr_prev[0], p_dr_prev[1], p_dr[0], p_dr[1]], fill=rgba(CRIMSON, 0.7 * age), width=8)

    # Render Ground Truth cyan ghosts + Reconstructed skeletons
    draw_skeleton_3d(fg, gl, cam_l, gt_j, CYAN, thickness=0.72, alpha=0.38, shadow=False)
    draw_skeleton_3d(fg, gl, cam_l, sl_j, EMERALD_HI, thickness=1.22, alpha=1.0, shadow=True, highlight_feet=(float(c_prob[0]), float(c_prob[1])))

    draw_skeleton_3d(fg, gl, cam_r, gt_j, CYAN, thickness=0.72, alpha=0.38, shadow=False)
    draw_skeleton_3d(fg, gl, cam_r, dr_j, VIOLET, thickness=1.22, alpha=1.0, shadow=True)

    # Top Title Bar
    fg.text((54, 34), "REAL LAFAN1 MOCAP · LIVE 30% BURSTY PACKET LOSS", font=font("bold", 38), fill=rgba(WHITE, enter))
    fg.text((54, 86), "Cyan Ghost = Ground Truth Human  ·  Floor Dots/Streaks = Planted Stance Foot Drift", font=font("mono", 21), fill=rgba(SLATE, enter))

    # Stage Badges
    draw_pill(fg, 275, 204, "SLDC v4 · 23 B + CONTACT-IK", EMERALD_HI, font("mono", 22), alpha=enter, glow_draw=gl)
    draw_pill(fg, W // 2 + 295, 204, "CURVILINEAR-DR · 38 B CLASSICAL", VIOLET, font("mono", 22), alpha=enter, glow_draw=gl)

    # Live per-frame 3D error meters inside each stage!
    err_sl = float(np.linalg.norm(sl_j - gt_j, axis=-1).mean() * 100.0)
    err_dr = float(np.linalg.norm(dr_j - gt_j, axis=-1).mean() * 100.0)
    fg.text((W // 2 - 280, 188), f"LIVE ERR: {err_sl:4.1f} cm", font=font("mono", 24), fill=EMERALD_HI)
    fg.text((W - 310, 188), f"LIVE ERR: {err_dr:4.1f} cm", font=font("mono", 24), fill=(CRIMSON if err_dr > 12 else VIOLET))

    # Contact-IK status pill on left stage
    c_str = f"CONTACT LOCK: L={c_prob[0]*100:2.0f}%  R={c_prob[1]*100:2.0f}%"
    fg.text((82, H - 170), c_str, font=font("mono", 20), fill=EMERALD_HI)
    fg.text((W // 2 + 48, H - 170), "NO CONTACT INTENT · LINEAR VELOCITY EXTRAPOLATION", font=font("mono", 20), fill=SLATE)

    # DRAMATIC 500ms BLACKOUT BANNER cleanly positioned in top-right header (zero card overlap!)
    if in_blackout:
        pulse = 0.72 + 0.28 * math.sin(lt * 24.0)
        bx0, by0, bx1, by1 = W - 790, 38, W - 46, 102
        fg.rounded_rectangle((bx0, by0, bx1, by1), radius=999, fill=(95, 14, 18, 240), outline=rgba(CRIMSON, pulse), width=3)
        gl.rounded_rectangle((bx0, by0, bx1, by1), radius=999, outline=rgba(CRIMSON, 0.9 * pulse), width=5)
        draw_centered_text(fg, (bx0 + bx1) // 2, 54, "ALERT: 500 ms BLACKOUT — 0 PACKETS RECEIVED", font("mono", 23), WHITE)
    elif after_blackout:
        bx0, by0, bx1, by1 = W - 760, 38, W - 46, 102
        fg.rounded_rectangle((bx0, by0, bx1, by1), radius=999, fill=(10, 58, 34, 240), outline=rgba(EMERALD_HI, 0.95), width=3)
        gl.rounded_rectangle((bx0, by0, bx1, by1), radius=999, outline=rgba(EMERALD, 0.75), width=4)
        draw_centered_text(fg, (bx0 + bx1) // 2, 54, "SIGNAL RESTORED · SLDC PEAK DRIFT -35% LOWER", font("mono", 22), EMERALD_HI)
    else:
        pkt_ok = bool(D["hero_mask"][tick_i])
        col = EMERALD_HI if pkt_ok else CRIMSON
        lbl = "UDP LINK: 23 B PACKET RECEIVED" if pkt_ok else "UDP LINK: PACKET DROPPED (GRU PREDICTING)"
        draw_pill(fg, W - 360, 70, lbl, col, font("mono", 19), alpha=0.95, glow_draw=gl)

    # Bottom KPI bar comparing verified dataset totals
    kpis = [
        ("WIRE BITRATE", "5.52 vs 9.12 kbps", "42% lower bandwidth", CYAN),
        ("TAIL ERROR (p95)", "10.8 vs 17.4 cm", "38% tighter worst-case", EMERALD_HI),
        ("FOOT-SKATE (30Hz)", "13.9 vs 56.1 cm/s", "4.0× less ice-skating", EMERALD_HI),
        ("FOOT-SKATE (10Hz)", "18.3 vs 97.5 cm/s", "5.3× less at 1.84 kbps!", AMBER),
    ]
    kw = (W - 92 - 3 * 18) // 4
    for i, (k, v, s, col) in enumerate(kpis):
        x0 = 46 + i * (kw + 18)
        draw_card(fg, (x0, H - 106, x0 + kw, H - 22), radius=14, border_col=rgba(col, 0.45 * enter))
        fg.text((x0 + 20, H - 98), k, font=font("mono", 15), fill=SLATE)
        fg.text((x0 + 20, H - 76), v, font=font("bold", 26), fill=col)
        fg.text((x0 + 20, H - 44), s, font=font("mono", 15), fill=MUTED)


def render_scene_4_ablation_cmu(t: float, fg: ImageDraw.ImageDraw, gl: ImageDraw.ImageDraw, D: dict):
    """21.0s - 27.5s: Formal Ablation (Why Neural Contact-IK crushes Heuristic IK) + Zero-Shot Official CMU MoCap!"""
    lt = t - 21.0
    enter = ease_out_quint(lt / 0.55)

    draw_pill(fg, 285, 72, "FORMAL ABLATION & ZERO-SHOT", EMERALD_HI, font("mono", 20), alpha=enter, glow_draw=gl)
    fg.text((64, 110), "Neural Contact Intent Beats Post-Hoc IK — Even Zero-Shot.", font=font("bold", 50), fill=rgba(WHITE, enter))

    # LEFT CARD: Animated Foot-Skate Ablation Bar Race
    lx0, ly0, lx1, ly1 = 64, 196, 1020, 995
    draw_card(fg, (lx0, ly0, lx1, ly1), radius=22, border_col=rgba(EMERALD, 0.45 * enter))
    fg.text((lx0 + 34, ly0 + 28), "LAFAN1 SUBJECT 5 · FOOT-SKATE ABLATION (30% LOSS)", font=font("mono", 22), fill=CYAN)
    fg.text((lx0 + 34, ly0 + 62), "Why heuristics fail during packet drops vs. GRU contact intent", font=font("reg", 24), fill=SLATE)

    ab_items = [
        ("Curvilinear-DR (38B Classical)", 56.1, CRIMSON, "Baseline"),
        ("A1: SLDC v3 (Uniform Loss)", 31.9, VIOLET, "-43%"),
        ("A2: SLDC v4 Raw (+EE Loss)", 29.0, SLATE, "-14% Hand/Foot"),
        ("A3: v4 + Post-Hoc Heuristic IK", 25.3, AMBER, "Fails on drops!"),
        ("A4: v4 + Neural Contact-IK [FULL]", 13.9, EMERALD_HI, "4.0× LESS SKATE"),
        ("Ground Truth Real Human", 5.4, CYAN, "Physical floor"),
    ]
    bar_x0 = lx0 + 36
    bar_max_w = (lx1 - lx0) - 220
    for idx, (lbl, val, col, note) in enumerate(ab_items):
        delay = 0.25 + idx * 0.26
        prog = ease_out_quint((lt - delay) / 0.80)
        y = ly0 + 114 + idx * 92
        fg.text((bar_x0, y), lbl, font=font("bold" if idx == 4 else "semi", 22), fill=rgba(WHITE if idx == 4 else SLATE, clamp(prog * 2)))
        bw = max(6, int((val / 60.0) * bar_max_w * prog))
        by = y + 32
        # Track background
        fg.rounded_rectangle((bar_x0, by, bar_x0 + bar_max_w, by + 32), radius=9, fill=(24, 34, 54, 170))
        fg.rounded_rectangle((bar_x0, by, bar_x0 + bw, by + 32), radius=9, fill=rgba(col, 0.94))
        if idx == 4:
            gl.rounded_rectangle((bar_x0, by, bar_x0 + bw, by + 32), radius=9, fill=rgba(EMERALD, 0.85 * prog))
        fg.text((bar_x0 + bw + 16, by + 2), f"{val * prog:4.1f} cm/s", font=font("mono", 22), fill=rgba(col, clamp(prog * 2)))
        if prog > 0.7 and idx in (3, 4):
            draw_pill(fg, lx1 - 145, y + 10, note, col, font("mono", 16), alpha=clamp((prog - 0.7) / 0.3))

    # Bottom proof bar inside left card (generous clearance below 6th bar!)
    draw_card(fg, (lx0 + 32, ly1 - 92, lx1 - 32, ly1 - 22), radius=14, border_col=rgba(EMERALD_HI, 0.55 * enter))
    fg.text((lx0 + 50, ly1 - 78), "Closed-Form 2-Bone IK:  0.0000 mm bone err  ·  0 iterations  ·  0 extra AVX-512 tiles", font=font("mono", 16), fill=EMERALD_HI)
    fg.text((lx0 + 50, ly1 - 49), "Learned Contact-Intent Accuracy under 30% bursty loss:  91.7% @30Hz  /  91.1% @10Hz", font=font("mono", 16), fill=WHITE)

    # RIGHT CARD: Live Official CMU MoCap Zero-Shot 3D Skeleton (0% Fine-Tuning!)
    rx0, ry0, rx1, ry1 = 1055, 196, 1856, 995
    draw_card(fg, (rx0, ry0, rx1, ry1), radius=22, border_col=rgba(CYAN, 0.65 * enter), border_w=2)
    draw_pill(fg, (rx0 + rx1) // 2, ry0 + 46, "OFFICIAL CMU MOCAP · 0% FINE-TUNING (ZERO-SHOT)", CYAN, font("mono", 20), alpha=enter, glow_draw=gl)
    draw_centered_text(fg, (rx0 + rx1) // 2, ry0 + 84, "LAFAN1-only weights across unseen Vicon studio, actors & actions", font=font("reg", 22), fill=SLATE)

    cmu_gt = sample_joints_interp(D["cmu_gt"], lt * 1.15)
    cmu_sl = sample_joints_interp(D["cmu_sldc"], lt * 1.15)
    cam_c = Cam3D(
        float(cmu_gt[0, 0]), 0.90, float(cmu_gt[0, 2]),
        0.55 + lt * 0.25, 0.34, 4.35, 1080, (rx0 + rx1) * 0.5, ry0 + 375,
    )
    draw_floor_grid(fg, cam_c, radius=4.2, step=0.6, color=CYAN, alpha=0.18, clip_box=(rx0 + 8, ry0 + 115, rx1 - 8, ry1 - 165))
    draw_skeleton_3d(fg, gl, cam_c, cmu_gt, CYAN, thickness=0.72, alpha=0.35, shadow=False)
    draw_skeleton_3d(fg, gl, cam_c, cmu_sl, EMERALD_HI, thickness=1.22, alpha=1.0, shadow=True)

    # 3 crisp Zero-Shot CMU metric boxes along bottom of right card
    cmu_stats = [
        ("CLEAN ERROR", "3.00 cm", "4.8 cm/s skate (GT 4.2)", CYAN),
        ("ZERO-SHOT CONTACT", "91.3%", "Under 30% bursty loss", EMERALD_HI),
        ("CMU FOOT-SKATE", "6.7 cm/s", "3.8×–4.8× less vs DR", EMERALD_HI),
    ]
    sw = (rx1 - rx0 - 64 - 28) // 3
    for i, (k, v, s, col) in enumerate(cmu_stats):
        bx = rx0 + 32 + i * (sw + 14)
        by = ry1 - 152
        draw_card(fg, (bx, by, bx + sw, ry1 - 26), radius=14, border_col=rgba(col, 0.55 * enter))
        fg.text((bx + 16, by + 16), k, font=font("mono", 15), fill=SLATE)
        fg.text((bx + 16, by + 42), v, font=font("bold", 34), fill=col)
        fg.text((bx + 16, by + 90), s, font=font("mono", 14), fill=MUTED)


def render_scene_5_scale_and_rig(t: float, fg: ImageDraw.ImageDraw, gl: ImageDraw.ImageDraw, D: dict):
    """27.5s - 35.5s: Part A (27.5-31.3s) Live Cross-Rig Morph + 1-Bit OOD Fallback -> Part B (31.3-35.5s) 10,240-Human Crowd!"""
    lt = t - 27.5
    if lt < 3.8:
        # PART A: Live Cross-Rig Morphing + 1-Bit OOD Ragdoll Fallback!
        enter = ease_out_quint(lt / 0.45)
        fade_out = 1.0 - smoothstep(3.35, 3.8, lt)
        a = enter * fade_out

        # Morph stages: 0.70x Child -> 1.00x Adult -> 1.35x Giant -> Asymmetric Mech -> OOD Ragdoll!
        is_ood = (2.45 <= lt < 3.35)
        if lt < 0.9:
            arm_m = leg_m = torso_m = lerp(0.70, 1.00, ease_in_out_cubic(lt / 0.9))
            rig_lbl = "0.70× CHILD → 1.00× ADULT RIG"
        elif lt < 1.7:
            arm_m = leg_m = torso_m = lerp(1.00, 1.35, ease_in_out_cubic((lt - 0.9) / 0.8))
            rig_lbl = "1.35× GIANT RIG · SINGLE WEIGHTS"
        elif lt < 2.45:
            u = ease_in_out_cubic((lt - 1.7) / 0.75)
            arm_m, leg_m, torso_m = lerp(1.35, 1.45, u), lerp(1.35, 0.80, u), lerp(1.35, 1.15, u)
            rig_lbl = "ASYMMETRIC MECH (1.45× ARMS / 0.80× LEGS)"
        else:
            arm_m, leg_m, torso_m = 1.0, 1.0, 1.0
            rig_lbl = "OOD ALERT: RAGDOLL → 1-BIT 45 B FALLBACK"

        j = compute_rig_skeleton(D["crowd_ds"], lt * 1.1, arm_m, leg_m, torso_m, invert_y=is_ood)
        cam = Cam3D(0.0, 0.95, 0.0, 0.45 + lt * 0.42, 0.33, 4.5, 1180, W * 0.68, H * 0.55)
        draw_floor_grid(fg, cam, radius=6.5, step=0.7, color=(AMBER if is_ood else CYAN), alpha=0.22 * a)
        draw_skeleton_3d(fg, gl, cam, j, (AMBER if is_ood else EMERALD_HI), thickness=1.28, alpha=a)

        draw_pill(fg, 290, 92, "BUILT FOR PRODUCTION SAFETY", (AMBER if is_ood else CYAN), font("mono", 21), alpha=a, glow_draw=gl)
        fg.text((92, 148), "One Weight File.", font=font("bold", 78), fill=rgba(WHITE, a))
        fg.text((92, 232), "Any Character Rig.", font=font("bold", 78), fill=rgba(EMERALD_HI, a))
        fg.text((96, 338), "Scale-invariant unit bones + spawn-time RigParams", font=font("reg", 28), fill=rgba(SLATE, a))

        draw_pill(fg, int(W * 0.68), H - 102, rig_lbl, (AMBER if is_ood else EMERALD_HI), font("mono", 22), alpha=a, glow_draw=gl)

        # Two crisp safety cards on left
        draw_card(fg, (92, 430, 860, 610), radius=18, border_col=rgba(EMERALD, 0.65 * a))
        fg.text((124, 454), "CROSS-RIG GENERALIZATION (0.70× → 1.45×)", font=font("mono", 20), fill=rgba(EMERALD_HI, a))
        fg.text((124, 490), "0.0002–0.0005 mm bone error", font=font("bold", 40), fill=rgba(WHITE, a))
        fg.text((124, 548), "Zero retraining · 3.8×–4.9× less skate across all body types", font=font("mono", 19), fill=rgba(SLATE, a))

        draw_card(fg, (92, 640, 860, 840), radius=18, border_col=rgba(AMBER, (0.98 if is_ood else 0.55) * a), border_w=(3 if is_ood else 2))
        if is_ood:
            gl.rounded_rectangle((92, 640, 860, 840), radius=18, outline=rgba(AMBER, 0.7 * a), width=4)
        fg.text((124, 664), "1-BIT ENCODER-SIDE OOD HYBRID FALLBACK", font=font("mono", 20), fill=rgba(AMBER, a))
        fg.text((124, 700), "3.6% ID Trigger · 34.3 cm OOD p99", font=font("bold", 38), fill=rgba(WHITE, a))
        fg.text((124, 756), "Tighter than Classical DR (36.7 cm) on unseen fall/dance/jumps", font=font("mono", 19), fill=rgba(SLATE, a))
        fg.text((124, 788), "Automatic 45 B exact octahedral keyframe on any ragdoll hit", font=font("mono", 19), fill=rgba(AMBER, a))
    else:
        # PART B (31.3s - 35.5s): 10,240-HUMAN MASSIVE AVX-512 CROWD STADIUM PULLBACK!
        ct = lt - 3.8
        enter = ease_out_quint(ct / 0.55)
        zoom = ease_out_cubic(ct / 3.8)

        # Massive glowing stadium of 120 live real LAFAN1 articulated avatars in 4 LOD tiers!
        cam = Cam3D(
            cx=0.0, cy=1.4, cz=0.0,
            yaw=0.38 + ct * 0.14,
            pitch=lerp(0.28, 0.50, zoom),
            dist=lerp(9.5, 22.0, zoom),
            focal=1220, sx=W * 0.50, sy=H * 0.56,
        )
        draw_floor_grid(fg, cam, radius=18.0, step=1.8, color=CYAN, alpha=0.14 * enter)

        lod_cols = [EMERALD_HI, CYAN, AMBER, SLATE]
        # Pre-sample 12 phase-shifted real LAFAN1 poses per frame for fast 120-avatar crowd rendering
        poses = [sample_joints_interp(D["hook_j"], (ct * 1.2 + ph * 0.27)) for ph in range(12)]
        poses = [p - np.array([p[0, 0], 0.0, p[0, 2]], dtype=np.float32) for p in poses]

        # Render 10x12 = 120 live articulated avatars back-to-front
        grid_ents = []
        for r in range(-5, 5):
            for c_i in range(-6, 6):
                gx = c_i * 2.15 + (0.6 if r % 2 else 0.0)
                gz = r * 2.15
                pr = cam.project(gx, 0.9, gz)
                if pr:
                    dist_r = math.hypot(gx, gz)
                    lod = 0 if dist_r < 4.5 else (1 if dist_r < 8.5 else (2 if dist_r < 12.5 else 3))
                    grid_ents.append((pr[2], gx, gz, lod, (r * 7 + c_i * 3) % 12))
        grid_ents.sort(key=lambda e: -e[0])

        for _, gx, gz, lod, ph in grid_ents:
            draw_skeleton_3d(
                fg, gl, cam, poses[ph], lod_cols[lod],
                offset=(gx, 0.0, gz), thickness=0.85, alpha=0.92 * enter, shadow=False,
            )

        # Top glass hero banner with animated counter up to 10,240!
        cnt = int(lerp(2048, 10240, ease_out_quint(ct / 1.4)))
        draw_card(fg, (160, 42, W - 160, 212), radius=24, border_col=rgba(EMERALD_HI, 0.75 * enter), border_w=2)
        draw_centered_text(fg, W // 2, 62, f"{cnt:,} SIMULTANEOUS 3D HUMANS  ·  3.42 ms / TICK", font("bold", 52), rgba(WHITE, enter))
        gl.text((W // 2 - 580, 62), f"{cnt:,}", font=font("bold", 52), fill=rgba(EMERALD, 0.45 * enter))
        draw_centered_text(fg, W // 2, 134, "50.9 Million Joints/sec on 8 CPU Cores (Rust AVX-512)  ·  0 Heap Allocations  ·  4-Tier LOD (23B → 7B)", font=font("mono", 22), fill=rgba(EMERALD_HI, enter))

        # Bottom 4 Systems Verification Badges
        badges = [
            ("2,048 HUMANS (1 CORE)", "1.620 ms", "Under 2.0ms exit gate", EMERALD_HI),
            ("3-WAY BIT-EXACT PARITY", "0.000011 cm", "PyTorch ↔ AVX-512 ↔ WASM", CYAN),
            ("BROWSER WASM BUILD", "114.2 KB", "Zero deps · 128 avatars live", AMBER),
            ("1.0-HR LIVE UDP SOAK", "0 NaNs", "108k ticks · 862k datagrams", EMERALD_HI),
        ]
        bw = (W - 120 - 3 * 18) // 4
        for i, (k, v, s, col) in enumerate(badges):
            ba = ease_out_quint((ct - 0.3 - i * 0.14) / 0.55)
            bx = 60 + i * (bw + 18)
            draw_card(fg, (bx, H - 150, bx + bw, H - 32), radius=16, border_col=rgba(col, 0.65 * ba))
            fg.text((bx + 22, H - 138), k, font=font("mono", 16), fill=rgba(SLATE, ba))
            fg.text((bx + 22, H - 110), v, font=font("bold", 38), fill=rgba(col, ba))
            fg.text((bx + 22, H - 62), s, font=font("mono", 16), fill=rgba(WHITE, 0.85 * ba))


def render_scene_6_outro(t: float, fg: ImageDraw.ImageDraw, gl: ImageDraw.ImageDraw, D: dict):
    """35.5s - 42.0s: Crisp Apple-Keynote Open-Source Outro Card."""
    lt = t - 35.5
    enter = ease_out_quint(lt / 0.8)

    # Subtle background glowing 3D horizon grid + distant wireframe runner silhouette off-center right
    j = sample_joints_interp(D["hook_j"], lt * 0.85)
    cam = Cam3D(float(j[0, 0]), 1.0, float(j[0, 2]), 0.65 + lt * 0.12, 0.34, 6.4, 1100, W * 0.80, H * 0.62)
    draw_floor_grid(fg, cam, radius=11.0, step=0.9, color=CYAN, alpha=0.11 * enter)
    draw_skeleton_3d(fg, gl, cam, j, EMERALD, thickness=0.95, alpha=0.25 * enter, shadow=False)

    # Center luminous brand icon (3 concentric neural-wave rings + core dot)
    cy_icon = 260
    for r, col, w in ((54, CYAN, 3), (38, EMERALD_HI, 4), (16, WHITE, 0)):
        if w > 0:
            fg.ellipse([W // 2 - r, cy_icon - r, W // 2 + r, cy_icon + r], outline=rgba(col, enter), width=w)
            gl.ellipse([W // 2 - r, cy_icon - r, W // 2 + r, cy_icon + r], outline=rgba(col, 0.8 * enter), width=w + 2)
        else:
            fg.ellipse([W // 2 - r, cy_icon - r, W // 2 + r, cy_icon + r], fill=rgba(EMERALD_HI, enter))
            gl.ellipse([W // 2 - r, cy_icon - r, W // 2 + r, cy_icon + r], fill=rgba(EMERALD, enter))

    draw_centered_text(fg, W // 2, 342, "LatentSync", font("bold", 108), rgba(WHITE, enter))
    gl.text((W // 2 - 260, 342), "LatentSync", font=font("bold", 108), fill=rgba(CYAN, 0.30 * enter))
    draw_centered_text(fg, W // 2, 474, "Opus for live 3D articulated motion.", font("reg", 42), rgba(EMERALD_HI, ease_out_cubic((lt - 0.25) / 0.6)))

    # 4 crisp tech pills
    pills = [("Rust AVX-512", EMERALD_HI), ("Drop-In C-ABI", CYAN), ("114 KB WASM", AMBER), ("Open Source", VIOLET)]
    for i, (txt, col) in enumerate(pills):
        pa = ease_out_quint((lt - 0.55 - i * 0.12) / 0.5)
        px = W // 2 - 390 + i * 260
        draw_pill(fg, px, 588, txt, col, font("mono", 23), alpha=pa, glow_draw=gl)

    # GitHub CTA Glass Pill
    cta_a = ease_out_quint((lt - 1.1) / 0.65)
    bx0, by0, bx1, by1 = W // 2 - 440, 684, W // 2 + 440, 816
    draw_card(fg, (bx0, by0, bx1, by1), radius=22, border_col=rgba(EMERALD_HI, 0.9 * cta_a), border_w=3)
    gl.rounded_rectangle((bx0, by0, bx1, by1), radius=22, outline=rgba(EMERALD, 0.6 * cta_a), width=5)
    draw_centered_text(fg, W // 2, 706, "github.com/konardev/latentsync", font("mono", 40), rgba(WHITE, cta_a))
    draw_centered_text(fg, W // 2, 764, "Trained weights · Rust/WASM/C-ABI runtime · Live 3D browser demo · Technical Report", font("reg", 22), rgba(SLATE, cta_a))


# =============================================================================
# Procedural 120 BPM Stereo Synth + Motion-Design SFX Soundtrack (48 kHz)
# =============================================================================
def synthesize_soundtrack(out_wav: str):
    sr = 48000
    N = int(DURATION * sr)
    t = np.arange(N, dtype=np.float64) / sr
    L = np.zeros(N, dtype=np.float64)
    R = np.zeros(N, dtype=np.float64)

    # Chord progression in C minor / Eb major (120 BPM -> 2.0 s per bar)
    # Warm modern tech pulse: Cm9 -> AbMaj7 -> EbMaj7 -> Bb(add9)
    chords = [
        (65.41, [261.63, 311.13, 392.00, 466.16, 587.33]),  # Cm9
        (51.91, [207.65, 261.63, 311.13, 392.00, 466.16]),  # AbMaj7
        (77.78, [233.08, 311.13, 392.00, 466.16, 587.33]),  # EbMaj7
        (58.27, [233.08, 293.66, 349.23, 466.16, 523.25]),  # Bbadd9
    ]

    # 1) Warm evolving analog pad + deep sub bass
    bar_len = 2.0
    for bi in range(int(DURATION / bar_len) + 1):
        i0 = int(bi * bar_len * sr)
        i1 = min(N, int((bi + 1) * bar_len * sr))
        if i0 >= N:
            break
        tt = t[i0:i1] - bi * bar_len
        env = np.minimum(tt / 0.12, 1.0) * np.minimum((bar_len - tt) / 0.15, 1.0)
        bass_f, notes = chords[bi % len(chords)]
        # Pulsing side-chained sub bass (quarter note 120 BPM pump)
        pump = 0.55 + 0.45 * (1.0 - np.exp(-((tt % 0.5) * 9.0)))
        sub = (0.20 * np.sin(2 * np.pi * bass_f * t[i0:i1]) + 0.06 * np.sin(2 * np.pi * bass_f * 2 * t[i0:i1])) * env * pump
        L[i0:i1] += sub
        R[i0:i1] += sub
        # Detuned stereo shimmer pad
        for ni, f in enumerate(notes):
            det = 1.0 + (0.0022 if ni % 2 == 0 else -0.0022)
            pad_l = 0.024 * np.sin(2 * np.pi * f * t[i0:i1]) * env
            pad_r = 0.024 * np.sin(2 * np.pi * f * det * t[i0:i1]) * env
            L[i0:i1] += pad_l
            R[i0:i1] += pad_r

    # 2) Crisp 16th-note muted tech synth arpeggio (120 BPM -> 0.125s/step)
    step = 0.125
    for si in range(int(DURATION / step)):
        ts = si * step
        if ts >= 37.5:
            break  # Let final outro resolve cleanly into warm chord!
        i0 = int(ts * sr)
        i1 = min(N, i0 + int(0.18 * sr))
        tt = np.arange(i1 - i0, dtype=np.float64) / sr
        _, notes = chords[int(ts / bar_len) % len(chords)]
        f = notes[(si * 2 + (si // 4)) % len(notes)] * (2.0 if (si % 8 == 6) else 1.0)
        env = np.exp(-tt * 22.0) * np.minimum(tt / 0.004, 1.0)
        pluck = (0.065 * np.sin(2 * np.pi * f * tt) + 0.022 * np.sin(2 * np.pi * f * 2 * tt)) * env
        pan = 0.5 + 0.30 * math.sin(si * 0.9)
        L[i0:i1] += pluck * (1.0 - pan) * 1.4
        R[i0:i1] += pluck * pan * 1.4

    # 3) Clean soft electronic kick pulse on beats (120 BPM) during active middle scenes
    for bi in range(int(36.0 / 0.5)):
        ts = bi * 0.5
        if 15.0 <= ts < 16.0:
            continue  # Drop kick during 500ms blackout for tension!
        i0 = int(ts * sr)
        i1 = min(N, i0 + int(0.14 * sr))
        tt = np.arange(i1 - i0, dtype=np.float64) / sr
        freq_sweep = 48.0 + 105.0 * np.exp(-tt * 34.0)
        phase = 2 * np.pi * np.cumsum(freq_sweep) / sr
        kick = 0.22 * np.sin(phase) * np.exp(-tt * 24.0)
        L[i0:i1] += kick
        R[i0:i1] += kick

    # 4) Cinematic transition whooshes & crystalline UI chimes on scene cuts & blackout!
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, N)
    # Smooth lowpass noise for silky whooshes
    kern = np.exp(-np.linspace(-2, 2, 45) ** 2); kern /= kern.sum()
    soft_noise = np.convolve(noise, kern, mode="same")

    for cut_t in (0.0, 5.5, 11.5, 21.0, 27.5, 31.3, 35.5):
        i0 = max(0, int((cut_t - 0.18) * sr))
        i1 = min(N, int((cut_t + 0.30) * sr))
        if i1 > i0:
            tt = np.linspace(0, 1, i1 - i0)
            wenv = np.sin(np.pi * tt) ** 2
            whoosh = soft_noise[i0:i1] * wenv * 0.16
            L[i0:i1] += whoosh
            R[i0:i1] += whoosh * 0.95
        # Subtle high-tech chime ping right on the cut
        c0 = int(cut_t * sr)
        c1 = min(N, c0 + int(0.45 * sr))
        if c1 > c0:
            tt = np.arange(c1 - c0, dtype=np.float64) / sr
            chime = (0.06 * np.sin(2 * np.pi * 1046.5 * tt) + 0.03 * np.sin(2 * np.pi * 1567.98 * tt)) * np.exp(-tt * 8.5)
            L[c0:c1] += chime
            R[c0:c1] += chime

    # 5) Subtle blackout glitch/alert pulse at 15.0s - 15.5s + satisfying lock chime at 15.5s
    b0, b1 = int(15.0 * sr), int(15.5 * sr)
    bt = np.arange(b1 - b0, dtype=np.float64) / sr
    glitch = 0.08 * np.sin(2 * np.pi * 180.0 * bt) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 16.0 * bt)))
    L[b0:b1] += glitch
    R[b0:b1] += glitch

    # Master fade-in (0.15s) and smooth fade-out (2.0s) + gentle soft limiter
    fade_in = np.minimum(t / 0.15, 1.0)
    fade_out = np.clip((DURATION - t) / 2.2, 0.0, 1.0) ** 1.5
    L = np.tanh(L * fade_in * fade_out * 1.15) * 0.88
    R = np.tanh(R * fade_in * fade_out * 1.15) * 0.88

    stereo = np.stack([L, R], axis=-1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print(f"Synthesized 48 kHz stereo soundtrack ({DURATION:.1f}s) -> {out_wav}", flush=True)


# =============================================================================
# Main Streaming Render Pipeline -> FFmpeg H.264 High Profile MP4
# =============================================================================
def main():
    os.makedirs(MEDIA, exist_ok=True)
    keyframes_only = "--keyframes-only" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    preview_dir = args[0] if args else ""
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = prepare_real_mocap_streams(device)
    comp = GpuCompositor(device)

    snap_times = {
        int(3.6 * FPS): "scene1_hook.png",
        int(9.8 * FPS): "scene2_trilemma.png",
        int(15.2 * FPS): "scene3_blackout_3d.png",
        int(25.2 * FPS): "scene4_ablation_cmu.png",
        int(30.2 * FPS): "scene5a_rig_ood.png",
        int(34.2 * FPS): "scene5b_10k_crowd.png",
        int(39.0 * FPS): "scene6_outro.png",
    }

    if keyframes_only:
        assert preview_dir, "Pass preview_dir when using --keyframes-only"
        for fi, fname in sorted(snap_times.items()):
            t = fi / FPS
            fg_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            gl_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            fg = ImageDraw.Draw(fg_img, "RGBA")
            gl = ImageDraw.Draw(gl_img, "RGBA")
            if t < 5.5: render_scene_1_hook(t, fg, gl, D)
            elif t < 11.5: render_scene_2_trilemma(t, fg, gl, D)
            elif t < 21.0: render_scene_3_hero_3d(t, fg, gl, D)
            elif t < 27.5: render_scene_4_ablation_cmu(t, fg, gl, D)
            elif t < 35.5: render_scene_5_scale_and_rig(t, fg, gl, D)
            else: render_scene_6_outro(t, fg, gl, D)
            frame_bytes = comp.composite(fg_img, gl_img, bloom_gain=0.88, fade_mul=1.0)
            Image.frombytes("RGB", (W, H), frame_bytes).save(os.path.join(preview_dir, fname))
        print(f"Rendered {len(snap_times)} verification keyframes -> {preview_dir}", flush=True)
        return

    tmp_wav = os.path.join(MEDIA, "_promo_audio.wav")
    out_mp4 = os.path.join(MEDIA, "latentsync_promo.mp4")
    synthesize_soundtrack(tmp_wav)

    # Stream raw RGB24 frames straight to FFmpeg + mux stereo AAC audio
    # Write ffmpeg stderr to a log file (NOT subprocess.PIPE!) to avoid Windows pipe deadlocks.
    ff_log_path = os.path.join(MEDIA, "_ffmpeg.log")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", tmp_wav,
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.2",
        "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        "-shortest",
        out_mp4,
    ]
    print(f"Rendering {TOTAL_FRAMES} frames ({W}x{H} @ {FPS}fps, {DURATION:.1f}s) directly to {out_mp4}...", flush=True)
    ff_log = open(ff_log_path, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ff_log)

    t0 = time.perf_counter()
    for fi in range(TOTAL_FRAMES):
        t = fi / FPS
        fg_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gl_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        fg = ImageDraw.Draw(fg_img, "RGBA")
        gl = ImageDraw.Draw(gl_img, "RGBA")

        # Smooth brief fade multiplier across major scene cuts + end fade-out
        fade = 1.0
        for cut in (5.5, 11.5, 21.0, 27.5, 35.5):
            if abs(t - cut) < 0.14:
                fade = min(fade, abs(t - cut) / 0.14)
        if t > DURATION - 0.8:
            fade *= clamp((DURATION - t) / 0.8)

        if t < 5.5:
            render_scene_1_hook(t, fg, gl, D)
        elif t < 11.5:
            render_scene_2_trilemma(t, fg, gl, D)
        elif t < 21.0:
            render_scene_3_hero_3d(t, fg, gl, D)
        elif t < 27.5:
            render_scene_4_ablation_cmu(t, fg, gl, D)
        elif t < 35.5:
            render_scene_5_scale_and_rig(t, fg, gl, D)
        else:
            render_scene_6_outro(t, fg, gl, D)

        frame_bytes = comp.composite(fg_img, gl_img, bloom_gain=0.88, fade_mul=fade)
        proc.stdin.write(frame_bytes)

        if preview_dir and fi in snap_times:
            im = Image.frombytes("RGB", (W, H), frame_bytes)
            im.save(os.path.join(preview_dir, snap_times[fi]))

        if (fi + 1) % 300 == 0 or fi + 1 == TOTAL_FRAMES:
            el = time.perf_counter() - t0
            fps_r = (fi + 1) / max(el, 1e-6)
            print(f"  Frame {fi + 1:4d}/{TOTAL_FRAMES} ({100*(fi+1)/TOTAL_FRAMES:5.1f}%) | {fps_r:5.1f} fps | elapsed {el:5.1f}s", flush=True)

    proc.stdin.close()
    rc = proc.wait()
    ff_log.close()
    err = ""
    if os.path.exists(ff_log_path):
        with open(ff_log_path, "r", encoding="utf-8", errors="ignore") as lf:
            err = lf.read()
        os.remove(ff_log_path)
    if os.path.exists(tmp_wav):
        os.remove(tmp_wav)
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed (rc={rc}):\n{err}")

    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"RENDER COMPLETE! {out_mp4} ({sz_mb:.2f} MB | {W}x{H} @ {FPS}fps | {DURATION:.1f}s | H.264 High + AAC Stereo)", flush=True)


if __name__ == "__main__":
    main()
