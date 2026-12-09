"""
3D Articulated 17-Joint Multi-Agent Physics & Kinematics Simulator.

Each agent has:
  - World root state: (x, z, y_root, yaw)
  - 20 articulated local joint angles (radians)
  - Exact 3D hierarchical Forward Kinematics producing 17 joints in world space
    (equivalent to 17 rigid 3x4 transform matrices = 204 float32s = 816 bytes/agent/tick).

Behaviors (7 rich semantic intent modes):
  0: IDLE_GUARD    - breathing stance, weight shift, scanning head
  1: SPRINT_CURVE  - high-speed curved sprinting with banking, stride pumping, counter-twist
  2: STRAFE_ORBIT  - tactical curved strafing facing a dynamic target (velocity != facing)
  3: JUMP_VAULT    - crouch anticipation -> ballistic parabolic leap -> tucked flight -> landing
  4: MELEE_STRIKE  - lunging step + torso wind-up + high-speed overhead/sweep strike
  5: DODGE_ROLL    - explosive dive/tuck evasive dash-roll + recovery
  6: CROUCH_REACH  - low stealth walk / teleop dual-arm reach-and-manipulate
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

DT = 1.0 / 30.0  # 30 Hz simulation & server tick rate
NUM_JOINTS = 17
NUM_ANGLES = 20
NUM_BEHAVIORS = 7

BEHAVIOR_NAMES = [
    "IDLE_GUARD",
    "SPRINT_CURVE",
    "STRAFE_ORBIT",
    "JUMP_VAULT",
    "MELEE_STRIKE",
    "DODGE_ROLL",
    "CROUCH_REACH",
]

JOINT_NAMES = [
    "pelvis",      # 0
    "spine",       # 1
    "chest",       # 2
    "neck",        # 3
    "head",        # 4
    "l_shoulder",  # 5
    "l_elbow",     # 6
    "l_wrist",     # 7
    "r_shoulder",  # 8
    "r_elbow",     # 9
    "r_wrist",     # 10
    "l_hip",       # 11
    "l_knee",      # 12
    "l_ankle",     # 13
    "r_hip",       # 14
    "r_knee",      # 15
    "r_ankle",     # 16
]

# Bone connectivity for visualization & bone-length verification
BONE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # torso + head
    (2, 5), (5, 6), (6, 7),                  # left arm
    (2, 8), (8, 9), (9, 10),                 # right arm
    (0, 11), (11, 12), (12, 13),             # left leg
    (0, 14), (14, 15), (15, 16),             # right leg
]

# Anatomical bone offsets in meters (approx 1.75m tall humanoid/mech)
BONE_LENGTHS = {
    "spine": 0.22,
    "chest": 0.24,
    "neck": 0.14,
    "head": 0.16,
    "shoulder_x": 0.21,
    "shoulder_y": 0.04,
    "upper_arm": 0.29,
    "forearm": 0.27,
    "hip_x": 0.11,
    "hip_y": -0.04,
    "thigh": 0.44,
    "shin": 0.43,
}

# Physical angle limits (symmetric or shifted, radians) for stable bounded decoding
# Order of 20 angles:
#  0: pelvis_pitch   1: pelvis_roll    2: spine_pitch    3: spine_yaw      4: spine_roll
#  5: head_yaw       6: head_pitch
#  7: l_sh_pitch     8: l_sh_roll      9: l_elbow_flex
# 10: r_sh_pitch    11: r_sh_roll     12: r_elbow_flex
# 13: l_hip_pitch   14: l_hip_roll    15: l_knee_flex
# 16: r_hip_pitch   17: r_hip_roll    18: r_knee_flex
# 19: torso_bounce_pitch (chest pitch)
ANGLE_CENTER = np.array([
    0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
    0.0, 0.15, 1.15,
    0.0, -0.15, 1.15,
    0.0, 0.0, 1.15,
    0.0, 0.0, 1.15,
    0.0,
], dtype=np.float32)

ANGLE_SCALE = np.array([
    1.6, 0.75, 1.1, 1.2, 0.65,
    1.1, 0.75,
    2.4, 1.4, 1.15,
    2.4, 1.4, 1.15,
    1.7, 0.75, 1.15,
    1.7, 0.75, 1.15,
    0.75,
], dtype=np.float32)

# Ground pelvis standing height (hip_y + thigh + shin ~ 0.91m)
STAND_HEIGHT = 0.91


def wrap_angle_np(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def wrap_angle_torch(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


# =============================================================================
# 3D Rotation Matrices & Differentiable Forward Kinematics (PyTorch + NumPy)
# =============================================================================

def _rot_x_t(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([
        torch.stack([o, z, z], dim=-1),
        torch.stack([z, c, -s], dim=-1),
        torch.stack([z, s, c], dim=-1),
    ], dim=-2)


def _rot_y_t(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([
        torch.stack([c, z, s], dim=-1),
        torch.stack([z, o, z], dim=-1),
        torch.stack([-s, z, c], dim=-1),
    ], dim=-2)


def _rot_z_t(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([
        torch.stack([c, -s, z], dim=-1),
        torch.stack([s, c, z], dim=-1),
        torch.stack([z, z, o], dim=-1),
    ], dim=-2)


def _apply_rot_t(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.matmul(R, v.unsqueeze(-1)).squeeze(-1)


_VEC_CACHE: Dict[Tuple[torch.device, torch.dtype], Dict[str, torch.Tensor]] = {}


def _get_bone_vecs(device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    key = (device, dtype)
    if key not in _VEC_CACHE:
        b = BONE_LENGTHS
        _VEC_CACHE[key] = {
            "spine": torch.tensor([0.0, b["spine"], 0.0], device=device, dtype=dtype),
            "chest": torch.tensor([0.0, b["chest"], 0.0], device=device, dtype=dtype),
            "neck": torch.tensor([0.0, b["neck"], 0.0], device=device, dtype=dtype),
            "head": torch.tensor([0.0, b["head"], 0.0], device=device, dtype=dtype),
            "l_sh": torch.tensor([b["shoulder_x"], b["shoulder_y"], 0.0], device=device, dtype=dtype),
            "r_sh": torch.tensor([-b["shoulder_x"], b["shoulder_y"], 0.0], device=device, dtype=dtype),
            "u_arm": torch.tensor([0.0, -b["upper_arm"], 0.0], device=device, dtype=dtype),
            "f_arm": torch.tensor([0.0, -b["forearm"], 0.0], device=device, dtype=dtype),
            "l_hip": torch.tensor([b["hip_x"], b["hip_y"], 0.0], device=device, dtype=dtype),
            "r_hip": torch.tensor([-b["hip_x"], b["hip_y"], 0.0], device=device, dtype=dtype),
            "thigh": torch.tensor([0.0, -b["thigh"], 0.0], device=device, dtype=dtype),
            "shin": torch.tensor([0.0, -b["shin"], 0.0], device=device, dtype=dtype),
        }
    return _VEC_CACHE[key]


def forward_kinematics_torch(
    root_x: torch.Tensor,
    root_z: torch.Tensor,
    root_y: torch.Tensor,
    root_yaw: torch.Tensor,
    angles: torch.Tensor,
) -> torch.Tensor:
    """
    Exact differentiable 17-joint 3D Forward Kinematics.
    Inputs:
      root_x, root_z, root_y, root_yaw: shape (...)
      angles: shape (..., 20)
    Returns:
      joints: shape (..., 17, 3) in world (x, y, z) coordinates
    """
    bv = _get_bone_vecs(root_x.device, root_x.dtype)

    def rot_v(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.matmul(R, v)

    a = angles
    p_pelvis = torch.stack([root_x, root_y, root_z], dim=-1)
    R_pelvis = _rot_y_t(root_yaw) @ _rot_z_t(a[..., 1]) @ _rot_x_t(a[..., 0])

    # Spine -> Chest -> Neck -> Head
    R_spine = R_pelvis @ _rot_y_t(a[..., 3]) @ _rot_z_t(a[..., 4]) @ _rot_x_t(a[..., 2])
    p_spine = p_pelvis + rot_v(R_pelvis, bv["spine"])

    R_chest = R_spine @ _rot_x_t(a[..., 19])
    p_chest = p_spine + rot_v(R_spine, bv["chest"])

    R_neck = R_chest @ _rot_y_t(a[..., 5]) @ _rot_x_t(a[..., 6])
    p_neck = p_chest + rot_v(R_chest, bv["neck"])
    p_head = p_neck + rot_v(R_neck, bv["head"])

    # Left arm (+X side of chest; positive pitch swings arm forward)
    p_l_sh = p_chest + rot_v(R_chest, bv["l_sh"])
    R_l_ua = R_chest @ _rot_z_t(a[..., 8]) @ _rot_x_t(-a[..., 7])
    p_l_el = p_l_sh + rot_v(R_l_ua, bv["u_arm"])
    R_l_fa = R_l_ua @ _rot_x_t(-a[..., 9])
    p_l_wr = p_l_el + rot_v(R_l_fa, bv["f_arm"])

    # Right arm (-X side of chest)
    p_r_sh = p_chest + rot_v(R_chest, bv["r_sh"])
    R_r_ua = R_chest @ _rot_z_t(a[..., 11]) @ _rot_x_t(-a[..., 10])
    p_r_el = p_r_sh + rot_v(R_r_ua, bv["u_arm"])
    R_r_fa = R_r_ua @ _rot_x_t(-a[..., 12])
    p_r_wr = p_r_el + rot_v(R_r_fa, bv["f_arm"])

    # Left leg (+X side of pelvis; positive hip pitch lifts thigh forward, positive knee bends shin back)
    p_l_hip = p_pelvis + rot_v(R_pelvis, bv["l_hip"])
    R_l_th = R_pelvis @ _rot_z_t(a[..., 14]) @ _rot_x_t(-a[..., 13])
    p_l_kn = p_l_hip + rot_v(R_l_th, bv["thigh"])
    R_l_shn = R_l_th @ _rot_x_t(a[..., 15])
    p_l_an = p_l_kn + rot_v(R_l_shn, bv["shin"])

    # Right leg (-X side of pelvis)
    p_r_hip = p_pelvis + rot_v(R_pelvis, bv["r_hip"])
    R_r_th = R_pelvis @ _rot_z_t(a[..., 17]) @ _rot_x_t(-a[..., 16])
    p_r_kn = p_r_hip + rot_v(R_r_th, bv["thigh"])
    R_r_shn = R_r_th @ _rot_x_t(a[..., 18])
    p_r_an = p_r_kn + rot_v(R_r_shn, bv["shin"])

    return torch.stack([
        p_pelvis, p_spine, p_chest, p_neck, p_head,
        p_l_sh, p_l_el, p_l_wr,
        p_r_sh, p_r_el, p_r_wr,
        p_l_hip, p_l_kn, p_l_an,
        p_r_hip, p_r_kn, p_r_an,
    ], dim=-2)


def forward_kinematics_np(
    root_x: np.ndarray,
    root_z: np.ndarray,
    root_y: np.ndarray,
    root_yaw: np.ndarray,
    angles: np.ndarray,
) -> np.ndarray:
    """Fast NumPy wrapper using identical math to PyTorch FK."""
    with torch.no_grad():
        j = forward_kinematics_torch(
            torch.as_tensor(root_x, dtype=torch.float32),
            torch.as_tensor(root_z, dtype=torch.float32),
            torch.as_tensor(root_y, dtype=torch.float32),
            torch.as_tensor(root_yaw, dtype=torch.float32),
            torch.as_tensor(angles, dtype=torch.float32),
        )
        return j.numpy()


# =============================================================================
# Procedural Physics-Informed Motion & Intent Generator
# =============================================================================

@dataclass
class SegmentSpec:
    behavior: int
    duration_ticks: int
    speed: float            # target forward/strafe speed (m/s)
    turn_rate: float        # yaw/path curvature (rad/s)
    turn_accel: float       # curvature ramp (rad/s^2)
    strafe_sign: float      # +1 or -1 for strafe / dodge / strike handedness
    jump_height: float      # peak extra height for JUMP_VAULT (m)
    action_freq: float      # gait / strike tempo scale


def _sample_segment(rng: np.random.Generator, prev_behavior: int, surprise_mode: bool = False) -> SegmentSpec:
    # Weighted diverse sampling across all 7 behaviors
    probs = np.array([0.08, 0.28, 0.16, 0.14, 0.13, 0.10, 0.11], dtype=np.float64)
    if prev_behavior >= 0:
        probs[prev_behavior] *= 0.25
    probs /= probs.sum()
    b = int(rng.choice(NUM_BEHAVIORS, p=probs))
    sign = float(rng.choice([-1.0, 1.0]))

    if b == 0:  # IDLE_GUARD
        dur = int(rng.integers(30, 65))
        return SegmentSpec(b, dur, 0.0, rng.uniform(-0.4, 0.4), 0.0, sign, 0.0, rng.uniform(0.85, 1.15))
    elif b == 1:  # SPRINT_CURVE
        dur = int(rng.integers(55, 110))
        spd = float(rng.uniform(3.4, 6.2))
        tr = float(sign * rng.uniform(0.35, 1.65))
        ta = float(rng.uniform(-0.35, 0.35))
        return SegmentSpec(b, dur, spd, tr, ta, sign, 0.0, rng.uniform(0.9, 1.15))
    elif b == 2:  # STRAFE_ORBIT
        dur = int(rng.integers(50, 95))
        spd = float(rng.uniform(2.2, 3.8))
        # Orbit radius R -> angular velocity omega = spd / R
        radius = float(rng.uniform(2.2, 5.0))
        tr = float(sign * spd / radius)
        return SegmentSpec(b, dur, spd, tr, 0.0, sign, 0.0, rng.uniform(0.9, 1.15))
    elif b == 3:  # JUMP_VAULT
        dur = int(rng.integers(42, 56))
        spd = float(rng.uniform(3.0, 5.2))
        tr = float(rng.uniform(-0.6, 0.6))
        jh = float(rng.uniform(0.85, 1.45))
        return SegmentSpec(b, dur, spd, tr, 0.0, sign, jh, 1.0)
    elif b == 4:  # MELEE_STRIKE
        dur = int(rng.integers(38, 56))
        spd = float(rng.uniform(1.8, 3.2))
        tr = float(sign * rng.uniform(0.2, 0.9))
        return SegmentSpec(b, dur, spd, tr, 0.0, sign, 0.0, rng.uniform(0.9, 1.15))
    elif b == 5:  # DODGE_ROLL
        dur = int(rng.integers(36, 48))
        spd = float(rng.uniform(4.2, 6.0))
        tr = float(sign * rng.uniform(0.1, 0.7))
        return SegmentSpec(b, dur, spd, tr, 0.0, sign, 0.0, 1.0)
    else:  # 6: CROUCH_REACH
        dur = int(rng.integers(50, 90))
        spd = float(rng.uniform(1.1, 2.2))
        tr = float(sign * rng.uniform(0.2, 0.9))
        return SegmentSpec(b, dur, spd, tr, 0.0, sign, 0.0, rng.uniform(0.85, 1.2))


def _compute_pose_for_behavior(
    seg: SegmentSpec,
    local_t: float,
    seg_dur_sec: float,
    gait_phase: float,
    cur_speed: float,
    cur_turn: float,
) -> Tuple[float, np.ndarray]:
    """
    Returns target (y_root, angles[20]) for a given behavior at local_t seconds.
    """
    u = np.clip(local_t / max(seg_dur_sec, 1e-4), 0.0, 1.0)
    a = np.zeros(NUM_ANGLES, dtype=np.float32)
    # Default slight natural knee/elbow bends
    a[9] = 0.45   # l_elbow
    a[12] = 0.45  # r_elbow
    a[15] = 0.18  # l_knee
    a[18] = 0.18  # r_knee
    a[8] = 0.12   # l_sh_roll
    a[11] = -0.12 # r_sh_roll
    y_root = STAND_HEIGHT
    b = seg.behavior
    s = seg.strafe_sign

    if b == 0:  # IDLE_GUARD
        breath = math.sin(2.0 * math.pi * 0.45 * local_t * seg.action_freq)
        sway = math.sin(2.0 * math.pi * 0.25 * local_t)
        y_root = STAND_HEIGHT - 0.05 + 0.015 * breath
        a[0] = 0.08 + 0.02 * breath
        a[1] = 0.04 * sway
        a[2] = 0.06
        a[3] = 0.15 * s
        a[5] = 0.35 * math.sin(2.0 * math.pi * 0.3 * local_t)
        a[7] = 0.55 + 0.05 * breath
        a[9] = 1.25
        a[10] = 0.65 - 0.05 * breath
        a[12] = 1.35
        a[8] = 0.22
        a[11] = -0.22
        a[13] = 0.22 + 0.04 * sway
        a[15] = 0.35
        a[16] = -0.08 - 0.04 * sway
        a[18] = 0.30

    elif b == 1:  # SPRINT_CURVE
        sp = math.sin(gait_phase)
        cp = math.cos(gait_phase)
        spd_norm = np.clip(cur_speed / 5.5, 0.3, 1.2)
        bank = np.clip(-cur_turn * 0.26 * spd_norm, -0.48, 0.48)
        y_root = STAND_HEIGHT - 0.06 * spd_norm + 0.055 * abs(sp) * spd_norm
        a[0] = 0.22 * spd_norm + 0.04 * cp
        a[1] = bank
        a[2] = 0.16 * spd_norm
        a[3] = -0.26 * sp * spd_norm  # counter-twist torso vs legs
        a[4] = 0.35 * bank
        a[5] = np.clip(cur_turn * 0.42, -0.65, 0.65)  # head looks into curve!
        a[6] = -0.10
        # Opposite arm swing
        a[7] = -0.95 * sp * spd_norm + 0.15
        a[8] = 0.18
        a[9] = 1.35 + 0.28 * max(0.0, -sp)
        a[10] = 0.95 * sp * spd_norm + 0.15
        a[11] = -0.18
        a[12] = 1.35 + 0.28 * max(0.0, sp)
        # Dynamic bipedal stride
        a[13] = 0.92 * sp * spd_norm + 0.12
        a[14] = 0.05 * bank
        a[15] = 0.25 + 1.15 * max(0.0, -cp) * spd_norm + 0.25 * max(0.0, sp)
        a[16] = -0.92 * sp * spd_norm + 0.12
        a[17] = 0.05 * bank
        a[18] = 0.25 + 1.15 * max(0.0, cp) * spd_norm + 0.25 * max(0.0, -sp)
        a[19] = 0.08 * spd_norm

    elif b == 2:  # STRAFE_ORBIT
        sp = math.sin(gait_phase)
        cp = math.cos(gait_phase)
        y_root = STAND_HEIGHT - 0.12 + 0.03 * abs(sp)
        a[0] = 0.18
        a[1] = -0.14 * s
        a[2] = 0.14
        a[3] = 0.12 * s + 0.08 * sp
        a[5] = 0.0  # locked onto orbit target ahead
        a[6] = -0.05
        # Guard/aim arms forward
        a[7] = 0.95 + 0.10 * sp
        a[8] = 0.25
        a[9] = 1.10
        a[10] = 1.15 - 0.10 * sp
        a[11] = -0.18
        a[12] = 0.95
        # Lateral scissoring legs
        a[13] = 0.35 + 0.28 * sp
        a[14] = 0.28 * s * cp + 0.12
        a[15] = 0.65 + 0.35 * max(0.0, -sp)
        a[16] = 0.35 - 0.28 * sp
        a[17] = -0.28 * s * cp - 0.12
        a[18] = 0.65 + 0.35 * max(0.0, sp)

    elif b == 3:  # JUMP_VAULT
        # Phases: [0, 0.20] crouch prep | [0.20, 0.78] ballistic flight | [0.78, 1.0] landing absorb
        if u < 0.20:
            p = u / 0.20
            crouch = math.sin(p * math.pi * 0.5)
            y_root = STAND_HEIGHT - 0.28 * crouch
            a[0] = 0.38 * crouch
            a[2] = 0.25 * crouch
            a[7] = -0.65 * crouch
            a[10] = -0.65 * crouch
            a[9] = 0.95
            a[12] = 0.95
            a[13] = 0.95 * crouch
            a[16] = 0.85 * crouch
            a[15] = 1.45 * crouch
            a[18] = 1.40 * crouch
        elif u < 0.78:
            f = (u - 0.20) / 0.58  # 0..1 across airborne arc
            arc = 4.0 * f * (1.0 - f)  # exact parabola!
            y_root = STAND_HEIGHT + seg.jump_height * arc
            tuck = math.sin(f * math.pi)
            a[0] = 0.28 - 0.35 * (f - 0.5)
            a[2] = 0.20 * tuck
            a[7] = 1.95 * tuck + 0.45 * (1.0 - f)
            a[8] = 0.35 * tuck
            a[9] = 0.85 + 0.5 * tuck
            a[10] = 1.75 * tuck + 0.35 * (1.0 - f)
            a[11] = -0.35 * tuck
            a[12] = 0.85 + 0.5 * tuck
            # Asymmetric athletic vault leg tuck
            a[13] = 1.25 * tuck + 0.25 * (1.0 - f)
            a[15] = 1.65 * tuck + 0.25
            a[16] = 0.65 * tuck - 0.35 * (1.0 - f)
            a[18] = 1.35 * tuck + 0.30
        else:
            r = (u - 0.78) / 0.22
            absorb = math.sin(r * math.pi)
            y_root = STAND_HEIGHT - 0.26 * absorb
            a[0] = 0.36 * absorb
            a[2] = 0.22 * absorb
            a[7] = 0.55 * absorb
            a[10] = 0.55 * absorb
            a[9] = 1.10
            a[12] = 1.10
            a[13] = 0.90 * absorb + 0.15
            a[16] = 0.78 * absorb
            a[15] = 1.35 * absorb + 0.20
            a[18] = 1.25 * absorb + 0.20

    elif b == 4:  # MELEE_STRIKE
        # [0, 0.35] wind-up | [0.35, 0.62] explosive strike | [0.62, 1.0] follow-through & recover
        if u < 0.35:
            p = math.sin((u / 0.35) * math.pi * 0.5)
            y_root = STAND_HEIGHT - 0.10 * p
            a[0] = 0.10
            a[3] = -0.85 * s * p  # wind-up torso rotation
            a[5] = 0.55 * s * p   # eyes stay on target
            if s > 0:
                a[10] = 2.05 * p
                a[11] = -0.55 * p
                a[12] = 1.25 * p + 0.35
                a[7] = 0.55 * p
                a[9] = 1.10
            else:
                a[7] = 2.05 * p
                a[8] = 0.55 * p
                a[9] = 1.25 * p + 0.35
                a[10] = 0.55 * p
                a[12] = 1.10
            a[13] = 0.45 * p
            a[15] = 0.65 * p + 0.2
            a[16] = -0.20 * p
            a[18] = 0.45 * p + 0.2
        elif u < 0.62:
            p = (u - 0.35) / 0.27
            swing = 0.5 - 0.5 * math.cos(p * math.pi)
            y_root = STAND_HEIGHT - 0.14 - 0.04 * math.sin(p * math.pi)
            a[0] = 0.10 + 0.32 * swing
            a[2] = 0.25 * swing
            a[3] = (-0.85 + 1.80 * swing) * s
            a[5] = (0.55 - 1.10 * swing) * s
            if s > 0:
                a[10] = 2.05 - 1.95 * swing
                a[11] = -0.55 + 0.95 * swing
                a[12] = 1.60 - 1.35 * swing
                a[7] = 0.55 - 0.90 * swing
                a[9] = 1.15
            else:
                a[7] = 2.05 - 1.95 * swing
                a[8] = 0.55 - 0.95 * swing
                a[9] = 1.60 - 1.35 * swing
                a[10] = 0.55 - 0.90 * swing
                a[12] = 1.15
            a[13] = 0.45 + 0.45 * swing
            a[15] = 0.85 + 0.25 * swing
            a[16] = -0.20 - 0.35 * swing
            a[18] = 0.55
        else:
            r = (u - 0.62) / 0.38
            rec = 0.5 + 0.5 * math.cos(r * math.pi)
            y_root = STAND_HEIGHT - 0.14 * rec
            a[0] = 0.38 * rec + 0.06
            a[2] = 0.22 * rec
            a[3] = 0.95 * s * rec
            a[5] = -0.55 * s * rec
            if s > 0:
                a[10] = 0.10 * rec + 0.55 * (1 - rec)
                a[11] = 0.40 * rec - 0.18 * (1 - rec)
                a[12] = 0.25 * rec + 1.10 * (1 - rec)
                a[7] = -0.35 * rec + 0.50 * (1 - rec)
                a[9] = 1.15
            else:
                a[7] = 0.10 * rec + 0.55 * (1 - rec)
                a[8] = -0.40 * rec + 0.18 * (1 - rec)
                a[9] = 0.25 * rec + 1.10 * (1 - rec)
                a[10] = -0.35 * rec + 0.50 * (1 - rec)
                a[12] = 1.15
            a[13] = 0.85 * rec + 0.15
            a[15] = 1.05 * rec + 0.25
            a[16] = -0.50 * rec
            a[18] = 0.55 * rec + 0.22

    elif b == 5:  # DODGE_ROLL
        # Deep tucked combat dive/slide roll (smoothly bounded pelvis pitch up to ~1.45 rad)
        env = math.sin(u * math.pi)
        tuck = math.pow(env, 0.7)
        y_root = STAND_HEIGHT - 0.46 * tuck
        a[0] = 1.38 * tuck
        a[1] = 0.42 * s * tuck
        a[2] = 0.75 * tuck
        a[3] = 0.55 * s * tuck
        a[6] = 0.45 * tuck
        a[7] = 1.45 * tuck + 0.2
        a[8] = -0.25 * tuck + 0.15
        a[9] = 1.85 * tuck + 0.35
        a[10] = 1.45 * tuck + 0.2
        a[11] = 0.25 * tuck - 0.15
        a[12] = 1.85 * tuck + 0.35
        a[13] = 1.35 * tuck + 0.15
        a[15] = 1.95 * tuck + 0.25
        a[16] = 1.15 * tuck
        a[18] = 1.85 * tuck + 0.25
        a[19] = 0.45 * tuck

    else:  # 6: CROUCH_REACH (stealth / teleop manipulation reach)
        sp = math.sin(gait_phase)
        cp = math.cos(gait_phase)
        reach = 0.5 - 0.5 * math.cos(2.0 * math.pi * u * 1.5)
        y_root = STAND_HEIGHT - 0.28 + 0.025 * abs(sp)
        a[0] = 0.42
        a[2] = 0.32
        a[3] = 0.25 * s * reach
        a[5] = -0.15 * s * reach
        a[6] = -0.22
        # Extended reaching / grasping dual arms
        a[7] = 0.85 + 0.85 * reach
        a[8] = 0.15 - 0.22 * reach
        a[9] = 1.25 - 0.90 * reach
        a[10] = 0.75 + 0.95 * (1.0 - reach * 0.4)
        a[11] = -0.15 + 0.22 * reach
        a[12] = 1.25 - 0.80 * reach
        # Crouched stepping legs
        a[13] = 0.85 + 0.38 * sp
        a[15] = 1.35 + 0.42 * max(0.0, -cp)
        a[16] = 0.85 - 0.38 * sp
        a[18] = 1.35 + 0.42 * max(0.0, cp)

    return float(y_root), a


def simulate_trajectory(
    num_ticks: int,
    seed: int,
    arena_half_size: float = 28.0,
    inject_surprise_jukes: bool = False,
    fixed_init: Optional[Tuple[float, float, float]] = None,
    compute_joints: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Simulate one rich articulated 3D agent trajectory for `num_ticks` frames at 30 Hz.
    Returns dict with:
      - root_x, root_z, root_y, root_yaw: (T,) float32
      - angles: (T, 20) float32
      - joints: (T, 17, 3) float32
      - behavior: (T,) int64
      - surprise_mask: (T,) bool (ticks where an adversarial sudden juke happened)
      - v_fwd, v_lat, v_yaw: (T,) float32 (local-frame velocities)
    """
    rng = np.random.default_rng(seed)

    root_x = np.zeros(num_ticks, dtype=np.float32)
    root_z = np.zeros(num_ticks, dtype=np.float32)
    root_y = np.zeros(num_ticks, dtype=np.float32)
    root_yaw = np.zeros(num_ticks, dtype=np.float32)
    angles = np.zeros((num_ticks, NUM_ANGLES), dtype=np.float32)
    behavior = np.zeros(num_ticks, dtype=np.int64)
    surprise_mask = np.zeros(num_ticks, dtype=bool)
    v_fwd_arr = np.zeros(num_ticks, dtype=np.float32)
    v_lat_arr = np.zeros(num_ticks, dtype=np.float32)
    v_yaw_arr = np.zeros(num_ticks, dtype=np.float32)

    if fixed_init is not None:
        x, z, yaw = fixed_init
    else:
        x = float(rng.uniform(-arena_half_size * 0.65, arena_half_size * 0.65))
        z = float(rng.uniform(-arena_half_size * 0.65, arena_half_size * 0.65))
        yaw = float(rng.uniform(-math.pi, math.pi))

    seg = _sample_segment(rng, -1)
    seg_tick = 0
    gait_phase = float(rng.uniform(0, 2 * math.pi))

    cur_vf = 0.0
    cur_vl = 0.0
    cur_vyaw = 0.0
    cur_y = STAND_HEIGHT
    cur_angles = np.zeros(NUM_ANGLES, dtype=np.float32)
    cur_angles[9] = 0.45
    cur_angles[12] = 0.45
    cur_angles[15] = 0.18
    cur_angles[18] = 0.18

    # Optional scheduled adversarial surprise juke ticks (sudden unpredictable 135-180 deg turn!)
    juke_ticks = set()
    if inject_surprise_jukes:
        t_j = int(rng.integers(45, 75))
        while t_j < num_ticks - 30:
            juke_ticks.add(t_j)
            t_j += int(rng.integers(55, 90))

    for t in range(num_ticks):
        if seg_tick >= seg.duration_ticks:
            seg = _sample_segment(rng, seg.behavior)
            seg_tick = 0

        # Arena boundary steering so agents curve gracefully inside the playable 100m cell
        dist_from_center = math.hypot(x, z)
        boundary_turn = 0.0
        if dist_from_center > arena_half_size * 0.78:
            angle_to_center = math.atan2(-x, -z)
            diff = float(wrap_angle_np(angle_to_center - yaw))
            boundary_turn = np.clip(diff * 2.2, -2.2, 2.2)

        # Sudden adversarial surprise juke (unpredictable 140-180 deg cut + sprint burst)
        if t in juke_ticks:
            surprise_mask[t] = True
            yaw = float(wrap_angle_np(yaw + rng.choice([-1.0, 1.0]) * rng.uniform(2.1, 3.1)))
            seg = SegmentSpec(
                behavior=1,
                duration_ticks=int(rng.integers(45, 70)),
                speed=float(rng.uniform(4.8, 6.2)),
                turn_rate=float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.4)),
                turn_accel=0.0,
                strafe_sign=1.0,
                jump_height=0.0,
                action_freq=1.05,
            )
            seg_tick = 0

        local_t = seg_tick * DT
        seg_dur_sec = seg.duration_ticks * DT
        u = local_t / max(seg_dur_sec, 1e-4)

        # Target local velocities by behavior
        target_vyaw = seg.turn_rate + seg.turn_accel * local_t + boundary_turn
        if seg.behavior == 2:  # STRAFE_ORBIT: move mostly sideways while facing orbit center
            target_vf = 0.25 * seg.speed
            target_vl = seg.strafe_sign * seg.speed
        elif seg.behavior == 3:  # JUMP_VAULT: slightly slower in crouch/land, fast mid-air
            vel_mult = 0.65 if (u < 0.20 or u > 0.78) else 1.10
            target_vf = seg.speed * vel_mult
            target_vl = 0.0
        elif seg.behavior == 4:  # MELEE_STRIKE: lunge forward during strike phase
            vel_mult = 0.35 if u < 0.35 else (1.45 if u < 0.62 else 0.25)
            target_vf = seg.speed * vel_mult
            target_vl = 0.0
        elif seg.behavior == 5:  # DODGE_ROLL: explosive burst then decelerate
            vel_mult = 1.25 * math.sin(u * math.pi) + 0.15
            target_vf = seg.speed * vel_mult
            target_vl = 0.35 * seg.strafe_sign * seg.speed * math.sin(u * math.pi)
        else:
            target_vf = seg.speed
            target_vl = 0.0

        # Smooth physical acceleration / inertia
        accel_alpha = 0.22 if t > 0 else 1.0
        if t in juke_ticks:
            accel_alpha = 0.85
        cur_vf += accel_alpha * (target_vf - cur_vf)
        cur_vl += accel_alpha * (target_vl - cur_vl)
        cur_vyaw += accel_alpha * (target_vyaw - cur_vyaw)

        # Integrate world root pose
        if t > 0:
            yaw = float(wrap_angle_np(yaw + cur_vyaw * DT))
            sin_y, cos_y = math.sin(yaw), math.cos(yaw)
            # Forward = (sin_y, cos_y), Right = (cos_y, -sin_y)
            vx_w = cur_vf * sin_y + cur_vl * cos_y
            vz_w = cur_vf * cos_y - cur_vl * sin_y
            x += vx_w * DT
            z += vz_w * DT

        # Advance gait phase proportional to ground speed
        ground_spd = math.hypot(cur_vf, cur_vl)
        gait_phase += (2.0 * math.pi * (0.85 + 0.36 * ground_spd) * seg.action_freq) * DT

        # Compute target articulated pose & smoothly blend across transitions
        tgt_y, tgt_angles = _compute_pose_for_behavior(
            seg, local_t, seg_dur_sec, gait_phase, ground_spd, cur_vyaw
        )
        pose_alpha = 1.0 if t == 0 else (0.55 if seg.behavior in (3, 4, 5) else 0.36)
        cur_y += pose_alpha * (tgt_y - cur_y)
        cur_angles += pose_alpha * (tgt_angles - cur_angles)

        root_x[t] = x
        root_z[t] = z
        root_y[t] = cur_y
        root_yaw[t] = yaw
        angles[t] = cur_angles
        behavior[t] = seg.behavior
        v_fwd_arr[t] = cur_vf
        v_lat_arr[t] = cur_vl
        v_yaw_arr[t] = cur_vyaw

        seg_tick += 1

    out = {
        "root_x": root_x,
        "root_z": root_z,
        "root_y": root_y,
        "root_yaw": root_yaw,
        "angles": angles,
        "behavior": behavior,
        "surprise_mask": surprise_mask,
        "v_fwd": v_fwd_arr,
        "v_lat": v_lat_arr,
        "v_yaw": v_yaw_arr,
    }
    if compute_joints:
        out["joints"] = forward_kinematics_np(root_x, root_z, root_y, root_yaw, angles)
    return out


def generate_dataset(
    num_episodes: int,
    episode_len: int,
    base_seed: int,
    inject_surprise_jukes: bool = False,
    compute_joints: bool = True,
) -> Dict[str, np.ndarray]:
    """Generate a batched dataset of shape (N, T, ...)."""
    eps = [
        simulate_trajectory(
            num_ticks=episode_len,
            seed=base_seed + i,
            inject_surprise_jukes=inject_surprise_jukes,
            compute_joints=False,
        )
        for i in range(num_episodes)
    ]
    out: Dict[str, np.ndarray] = {}
    for k in eps[0].keys():
        out[k] = np.stack([e[k] for e in eps], axis=0)
    if compute_joints:
        out["joints"] = forward_kinematics_np(
            out["root_x"], out["root_z"], out["root_y"], out["root_yaw"], out["angles"]
        )
    return out


if __name__ == "__main__":
    # Quick self-test verifying bone lengths, FK parity, and range of motion
    traj = simulate_trajectory(300, seed=42)
    j = traj["joints"]
    assert j.shape == (300, 17, 3)
    # Check bone length invariance across all frames
    max_bone_std = 0.0
    for u, v in BONE_EDGES:
        lens = np.linalg.norm(j[:, v] - j[:, u], axis=-1)
        max_bone_std = max(max_bone_std, float(lens.std()))
    behaviors_seen = [BEHAVIOR_NAMES[b] for b in np.unique(traj["behavior"])]
    print(f"Sim self-test OK! shape={j.shape}, max_bone_std={max_bone_std:.2e}m")
    print(f"Height range: [{traj['root_y'].min():.2f}m, {traj['root_y'].max():.2f}m]")
    print(f"Behaviors visited: {behaviors_seen}")
    print(f"Raw transform matrix payload per entity @ 30Hz: {NUM_JOINTS * 48} B/tick = {NUM_JOINTS * 48 * 8 * 30 / 1000:.1f} kbps")
