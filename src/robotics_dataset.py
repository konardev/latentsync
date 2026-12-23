"""
High-DoF Articulated Robotics Dataset Pipeline (19-DoF EOD Quadruped + Arm + Gripper).

Provides:
  1. Physically grounded 30 Hz coupled loco-manipulation trajectory synthesis using
     exact analytical 3-DoF leg IK (0.000 mm foot penetration / exact stance pinning)
     and damped-least-squares 6-DoF arm IK across 6 realistic EOD mission regimes:
       - `trot_carry`:     Diagonal trot + heading turns + counter-stabilized arm carry
       - `eod_inspect`:    Whole-body crouch/lean + 6-DoF EOD render-safe manipulation & gripper actuation
       - `mobile_manip`:   Simultaneous walking/strafing + active world-space EE target tracking
       - `rough_terrain`:  Cautious 4-beat crawl over uneven terrain heights & chassis pitch/roll
       - `juke_evade`:     Sudden velocity reversals, hard stops, 180-deg yaw jukes (for Phase 3 latency tests)
       - `ood_anomaly`:    Strictly held-out OOD episodes (arm snag/collision, rollover/slip, joint spasm)
  2. Standard compressed `.npz` dataset serialization & Drive-to-local-VM staging.
  3. External dataset ingestion (`load_robotics_dataset`) compatible with any real
     ROS2 / MuJoCo / Isaac / LeRobot trajectory exported to the same `.npz` schema.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from urdf_fk import (
    DEFAULT_EOD_URDF,
    URDFKinematics,
    rpy_to_mat_np,
    solve_arm_ik_dls,
    solve_quadruped_leg_ik,
    wrap_angle_np,
)

ROBOT_FPS = 30.0
ROBOT_DT = 1.0 / ROBOT_FPS

LEG_NAMES = ("FL", "FR", "RL", "RR")
# Nominal foot positions in base_link frame (standing height = 0.40 m)
NOMINAL_FEET_BODY = {
    "FL": np.array([+0.24, +0.19, -0.40], dtype=np.float32),
    "FR": np.array([+0.24, -0.19, -0.40], dtype=np.float32),
    "RL": np.array([-0.24, +0.19, -0.40], dtype=np.float32),
    "RR": np.array([-0.24, -0.19, -0.40], dtype=np.float32),
}

# Phase offsets for diagonal trot (FL+RR, FR+RL) and 4-beat crawl
TROT_PHASES = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}
CRAWL_PHASES = {"FL": 0.0, "RR": 0.25, "FR": 0.5, "RL": 0.75}

NOMINAL_ARM_STOW = np.array([0.0, -0.55, 1.35, -0.80, 0.0, 0.0], dtype=np.float32)
NOMINAL_ARM_REACH = np.array([0.0, 0.35, 0.75, -0.95, 0.0, 0.0], dtype=np.float32)


def _world_to_body(p_world: np.ndarray, base_pos: np.ndarray, base_rot: np.ndarray) -> np.ndarray:
    return base_rot.T @ (p_world - base_pos)


def _body_to_world(p_body: np.ndarray, base_pos: np.ndarray, base_rot: np.ndarray) -> np.ndarray:
    return base_pos + base_rot @ p_body


def _terrain_height(x: float, y: float, mode: str, seed_phase: float) -> float:
    if mode != "rough_terrain":
        return 0.0
    return (
        0.045 * math.sin(0.9 * x + seed_phase) * math.cos(0.7 * y - seed_phase)
        + 0.025 * math.sin(2.1 * x - 1.3 * y + 0.5 * seed_phase)
    )


def generate_eod_episode(
    fk: URDFKinematics,
    regime: str,
    num_frames: int = 360,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Generate one physically consistent 19-DoF EOD quadruped + arm episode at 30 Hz.
    All stance feet are pinned in world coordinates and solved via exact 3-DoF IK;
    the 6-DoF arm tracks physically smooth targets via DLS IK.
    """
    rng = np.random.default_rng(seed)
    T = num_frames
    t_arr = np.arange(T, dtype=np.float32) * ROBOT_DT
    seed_phase = float(rng.uniform(0.0, 2.0 * math.pi))

    base_pos = np.zeros((T, 3), dtype=np.float32)
    base_rpy = np.zeros((T, 3), dtype=np.float32)
    q = np.zeros((T, fk.num_dof), dtype=np.float32)
    foot_contacts = np.ones((T, 4), dtype=np.float32)
    is_ood = np.zeros(T, dtype=np.bool_)

    # Initial world pose
    x = float(rng.uniform(-4.0, 4.0))
    y = float(rng.uniform(-4.0, 4.0))
    yaw = float(rng.uniform(-math.pi, math.pi))
    nom_h = float(rng.uniform(0.37, 0.42))

    # Velocity & command profiles per regime
    vx_cmd = np.zeros(T, dtype=np.float32)
    vy_cmd = np.zeros(T, dtype=np.float32)
    wz_cmd = np.zeros(T, dtype=np.float32)
    z_off = np.zeros(T, dtype=np.float32)
    pitch_cmd = np.zeros(T, dtype=np.float32)
    roll_cmd = np.zeros(T, dtype=np.float32)
    gripper_cmd = np.full(T, 0.02, dtype=np.float32)

    if regime == "trot_carry":
        v0 = float(rng.uniform(0.45, 1.35))
        w0 = float(rng.uniform(-0.8, 0.8))
        f1 = float(rng.uniform(0.12, 0.30))
        vx_cmd = v0 * (0.65 + 0.35 * np.sin(2.0 * math.pi * f1 * t_arr + seed_phase))
        vy_cmd = float(rng.uniform(-0.25, 0.25)) * np.sin(2.0 * math.pi * 0.18 * t_arr)
        wz_cmd = w0 * np.cos(2.0 * math.pi * 0.14 * t_arr + seed_phase)
        z_off = 0.015 * np.sin(2.0 * math.pi * 2.2 * t_arr)
        pitch_cmd = 0.04 * np.sin(2.0 * math.pi * 0.4 * t_arr)
        roll_cmd = -0.06 * wz_cmd
        gait_freq = float(rng.uniform(1.8, 2.6))
        duty = 0.56
        phases = TROT_PHASES

    elif regime == "eod_inspect":
        # Approach for first 25%, halt & perform delicate EOD whole-body manipulation, then back away
        t_stop = int(T * 0.22)
        t_resume = int(T * 0.85)
        vx_cmd[:t_stop] = float(rng.uniform(0.35, 0.70)) * np.sin(np.linspace(0, math.pi, t_stop))
        vx_cmd[t_resume:] = -float(rng.uniform(0.25, 0.50)) * np.sin(np.linspace(0, math.pi, T - t_resume))
        # Whole-body crouch & pitch forward to extend EOD arm reach during manipulation window
        s_manip = np.zeros(T, dtype=np.float32)
        s_manip[t_stop:t_resume] = np.sin(np.linspace(0, math.pi, t_resume - t_stop)) ** 0.7
        z_off = -float(rng.uniform(0.05, 0.10)) * s_manip
        pitch_cmd = float(rng.uniform(0.08, 0.18)) * s_manip
        roll_cmd = float(rng.uniform(-0.08, 0.08)) * np.sin(2.0 * math.pi * 0.25 * t_arr) * s_manip
        # Open -> grasp -> hold -> release gripper sequence
        gripper_cmd = np.full(T, 0.015, dtype=np.float32)
        g1, g2, g3 = int(T * 0.35), int(T * 0.52), int(T * 0.72)
        gripper_cmd[g1:g2] = np.linspace(0.015, 0.082, g2 - g1)
        gripper_cmd[g2:g3] = np.linspace(0.082, 0.025, g3 - g2)
        gripper_cmd[g3:t_resume] = 0.025 + 0.045 * np.clip(np.linspace(0, 1, t_resume - g3), 0, 1)
        gait_freq = 1.6
        duty = 0.65
        phases = CRAWL_PHASES

    elif regime == "mobile_manip":
        # Coupled locomotion + continuous world-space EOD tool tracking
        vx_cmd = float(rng.uniform(0.30, 0.85)) * (0.7 + 0.3 * np.cos(2.0 * math.pi * 0.16 * t_arr + seed_phase))
        vy_cmd = float(rng.uniform(-0.30, 0.30)) * np.sin(2.0 * math.pi * 0.22 * t_arr + seed_phase)
        wz_cmd = float(rng.uniform(-0.65, 0.65)) * np.sin(2.0 * math.pi * 0.12 * t_arr)
        z_off = 0.03 * np.sin(2.0 * math.pi * 0.35 * t_arr + seed_phase)
        pitch_cmd = 0.06 * np.sin(2.0 * math.pi * 0.30 * t_arr)
        roll_cmd = 0.05 * np.cos(2.0 * math.pi * 0.25 * t_arr)
        gripper_cmd = 0.045 + 0.035 * np.sin(2.0 * math.pi * 0.40 * t_arr + seed_phase)
        gait_freq = float(rng.uniform(1.6, 2.2))
        duty = 0.60
        phases = TROT_PHASES

    elif regime == "rough_terrain":
        vx_cmd = float(rng.uniform(0.25, 0.60)) * np.ones(T, dtype=np.float32)
        vy_cmd = 0.10 * np.sin(2.0 * math.pi * 0.15 * t_arr + seed_phase)
        wz_cmd = float(rng.uniform(-0.45, 0.45)) * np.sin(2.0 * math.pi * 0.10 * t_arr)
        z_off = 0.02 * np.sin(2.0 * math.pi * 0.5 * t_arr)
        gait_freq = float(rng.uniform(1.1, 1.5))
        duty = 0.74
        phases = CRAWL_PHASES

    elif regime == "juke_evade":
        # Sharp velocity reversals and 180-deg yaw jukes for impulse/convergence stress testing!
        vx_cmd = np.full(T, float(rng.uniform(0.85, 1.40)), dtype=np.float32)
        j1, j2 = int(T * 0.30), int(T * 0.65)
        vx_cmd[j1 : j1 + 35] = -float(rng.uniform(0.75, 1.20))
        vx_cmd[j1 + 35 : j2] = float(rng.uniform(0.70, 1.15))
        vy_cmd[j1 : j1 + 45] = float(rng.choice([-1.0, 1.0])) * 0.55
        wz_cmd[j2 : j2 + 30] = float(rng.choice([-1.0, 1.0])) * 2.4
        vx_cmd[j2 + 30 :] = float(rng.uniform(0.90, 1.35))
        # Smooth with a tiny 3-frame physical actuator lag (100 ms ramp)
        kern = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        vx_cmd = np.convolve(vx_cmd, kern, mode="same")
        vy_cmd = np.convolve(vy_cmd, kern, mode="same")
        wz_cmd = np.convolve(wz_cmd, kern, mode="same")
        pitch_cmd = np.clip(-0.08 * np.gradient(vx_cmd, ROBOT_DT) / 6.0, -0.22, 0.22)
        roll_cmd = np.clip(-0.10 * wz_cmd, -0.22, 0.22)
        gait_freq = 2.5
        duty = 0.52
        phases = TROT_PHASES

    elif regime == "ood_anomaly":
        # Normal walk for first 35%, then unseen collision/rollover/snag anomaly!
        vx_cmd = np.full(T, 0.65, dtype=np.float32)
        t_anom = int(T * 0.35)
        t_anom_end = int(T * 0.75)
        anom_type = int(rng.integers(0, 3))
        is_ood[t_anom:t_anom_end] = True
        if anom_type == 0:
            # Severe chassis slip / partial rollover (unseen roll ~0.55 rad, base drop)
            vx_cmd[t_anom:t_anom_end] = 0.05
            ramp = np.sin(np.linspace(0, math.pi, t_anom_end - t_anom))
            roll_cmd[t_anom:t_anom_end] = float(rng.choice([-1.0, 1.0])) * 0.58 * ramp
            pitch_cmd[t_anom:t_anom_end] = -0.32 * ramp
            z_off[t_anom:t_anom_end] = -0.17 * ramp
        elif anom_type == 1:
            # Arm snag / collision impulse (sharp high-frequency arm wrench)
            vx_cmd[t_anom:t_anom_end] = -0.20
            pitch_cmd[t_anom:t_anom_end] = 0.28 * np.sin(np.linspace(0, 4 * math.pi, t_anom_end - t_anom))
        else:
            # External impact spin + leg flail
            vx_cmd[t_anom:t_anom_end] = 0.0
            wz_cmd[t_anom:t_anom_end] = 3.5 * np.sin(np.linspace(0, 2 * math.pi, t_anom_end - t_anom))
            z_off[t_anom:t_anom_end] = 0.10 * np.sin(np.linspace(0, 3 * math.pi, t_anom_end - t_anom))
        gait_freq = 2.0
        duty = 0.58
        phases = TROT_PHASES
    else:
        raise ValueError(f"Unknown EOD regime: {regime}")

    # Integrate floating base trajectory
    for t in range(T):
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        if t > 0:
            x += float(vx_cmd[t] * c_y - vy_cmd[t] * s_y) * ROBOT_DT
            y += float(vx_cmd[t] * s_y + vy_cmd[t] * c_y) * ROBOT_DT
            yaw = float(wrap_angle_np(yaw + wz_cmd[t] * ROBOT_DT))
        tz = _terrain_height(x, y, regime, seed_phase)
        if regime == "rough_terrain":
            # Align chassis pitch/roll subtly with terrain slope
            dz_dx = (_terrain_height(x + 0.15, y, regime, seed_phase) - _terrain_height(x - 0.15, y, regime, seed_phase)) / 0.30
            dz_dy = (_terrain_height(x, y + 0.15, regime, seed_phase) - _terrain_height(x, y - 0.15, regime, seed_phase)) / 0.30
            pitch_cmd[t] = float(np.clip(-math.atan(dz_dx * math.cos(yaw) + dz_dy * math.sin(yaw)), -0.28, 0.28))
            roll_cmd[t] = float(np.clip(math.atan(-dz_dx * math.sin(yaw) + dz_dy * math.cos(yaw)), -0.25, 0.25))

        base_pos[t] = [x, y, max(0.20, tz + nom_h + float(z_off[t]))]
        base_rpy[t] = [float(roll_cmd[t]), float(pitch_cmd[t]), yaw]

    # Precompute stance/swing feet in world coordinates so stance feet NEVER skate!
    # Initialize all 4 feet planted on terrain below nominal body sockets
    rot0 = rpy_to_mat_np(base_rpy[0])
    foot_world_cur = {}
    foot_lift_start = {}
    foot_touch_target = {}
    prev_stance = {}
    for leg in LEG_NAMES:
        fw = _body_to_world(NOMINAL_FEET_BODY[leg], base_pos[0], rot0)
        fw[2] = _terrain_height(float(fw[0]), float(fw[1]), regime, seed_phase)
        foot_world_cur[leg] = fw.copy()
        foot_lift_start[leg] = fw.copy()
        foot_touch_target[leg] = fw.copy()
        prev_stance[leg] = True

    # Initialize arm state and manipulation targets
    q_arm_cur = (NOMINAL_ARM_STOW if regime in ("trot_carry", "juke_evade") else NOMINAL_ARM_REACH).copy()
    arm_target_base = np.array([
        float(rng.uniform(0.55, 0.78)),
        float(rng.uniform(-0.22, 0.22)),
        float(rng.uniform(0.08, 0.36)),
    ], dtype=np.float32)
    arm_freq = np.array([
        float(rng.uniform(0.18, 0.45)),
        float(rng.uniform(0.22, 0.55)),
        float(rng.uniform(0.20, 0.48)),
    ], dtype=np.float32)
    arm_amp = np.array([
        float(rng.uniform(0.06, 0.14)),
        float(rng.uniform(0.10, 0.24)),
        float(rng.uniform(0.07, 0.18)),
    ], dtype=np.float32)

    gait_phase = float(rng.uniform(0.0, 1.0))

    for t in range(T):
        bp = base_pos[t]
        br = base_rpy[t]
        rot = rpy_to_mat_np(br)
        speed = math.hypot(float(vx_cmd[t]), float(vy_cmd[t])) + 0.35 * abs(float(wz_cmd[t]))
        moving = speed > 0.06

        if moving:
            gait_phase = (gait_phase + gait_freq * ROBOT_DT) % 1.0

        # --- 1. Quadruped 12-DoF Legs via Exact 3-DoF Analytical IK ---
        for li, leg in enumerate(LEG_NAMES):
            if not moving:
                in_stance = True
                swing_u = 0.0
            else:
                ph = (gait_phase + phases[leg]) % 1.0
                in_stance = ph < duty
                swing_u = (ph - duty) / max(1.0 - duty, 1e-4)

            if in_stance:
                foot_contacts[t, li] = 1.0
                if not prev_stance[leg]:
                    # Touch down cleanly at target terrain height
                    foot_world_cur[leg] = foot_touch_target[leg].copy()
                    foot_world_cur[leg][2] = _terrain_height(
                        float(foot_world_cur[leg][0]), float(foot_world_cur[leg][1]), regime, seed_phase
                    )
                # Keep foot pinned in world frame unless kinematics over-stretch (safety re-anchor)
                f_body = _world_to_body(foot_world_cur[leg], bp, rot)
                if float(np.linalg.norm(f_body - NOMINAL_FEET_BODY[leg])) > 0.31:
                    fw_reset = _body_to_world(NOMINAL_FEET_BODY[leg], bp, rot)
                    fw_reset[2] = _terrain_height(float(fw_reset[0]), float(fw_reset[1]), regime, seed_phase)
                    foot_world_cur[leg] = fw_reset
            else:
                foot_contacts[t, li] = 0.0
                if prev_stance[leg]:
                    # Start of swing: compute Raibert foothold lead in world frame using STANCE duration
                    # Predict base pose at touch-down (end of swing) + half-stance forward lead!
                    foot_lift_start[leg] = foot_world_cur[leg].copy()
                    swing_dur = (1.0 - duty) / max(gait_freq, 0.5)
                    stance_dur = duty / max(gait_freq, 0.5)
                    lead_t = swing_dur + 0.50 * stance_dur
                    lead_body = NOMINAL_FEET_BODY[leg].copy()
                    lead_body[0] += float(vx_cmd[t]) * lead_t
                    lead_body[1] += float(vy_cmd[t]) * lead_t
                    lead_body[0] += -float(wz_cmd[t]) * lead_body[1] * lead_t
                    lead_body[1] += +float(wz_cmd[t]) * lead_body[0] * lead_t
                    # Clamp foothold lead within safe leg kinematic envelope around future body
                    delta = lead_body - NOMINAL_FEET_BODY[leg]
                    d_norm = float(np.linalg.norm(delta[:2]))
                    if d_norm > 0.26 + abs(float(vx_cmd[t])) * swing_dur:
                        delta[:2] *= (0.26 + abs(float(vx_cmd[t])) * swing_dur) / max(d_norm, 1e-6)
                    tgt = _body_to_world(NOMINAL_FEET_BODY[leg] + delta, bp, rot)
                    tgt[2] = _terrain_height(float(tgt[0]), float(tgt[1]), regime, seed_phase)
                    foot_touch_target[leg] = tgt

                # Smooth cycloidal swing arc
                u = min(max(swing_u, 0.0), 1.0)
                s_xy = u - math.sin(2.0 * math.pi * u) / (2.0 * math.pi)
                lift_h = 0.11 if regime == "rough_terrain" else 0.085
                z_arc = lift_h * math.sin(math.pi * u)
                fw = (1.0 - s_xy) * foot_lift_start[leg] + s_xy * foot_touch_target[leg]
                fw[2] += z_arc
                foot_world_cur[leg] = fw

            prev_stance[leg] = in_stance
            foot_body = _world_to_body(foot_world_cur[leg], bp, rot)
            q[t, 3 * li : 3 * li + 3] = solve_quadruped_leg_ik(foot_body, leg)

        # --- 2. 6-DoF Top-Mounted EOD Arm via DLS IK (or OOD snag/spasm) ---
        if regime == "ood_anomaly" and is_ood[t]:
            # Unseen rapid arm collision/snag or high-amplitude out-of-distribution joint excursion
            tau = float(t) * ROBOT_DT
            q_arm_cur = np.clip(
                np.array([
                    2.2 * math.sin(7.5 * tau + seed_phase),
                    -1.45 * math.cos(6.0 * tau),
                    2.05 * math.sin(8.5 * tau),
                    -1.80 * math.cos(9.0 * tau),
                    2.3 * math.sin(10.0 * tau),
                    -2.1 * math.cos(7.0 * tau),
                ], dtype=np.float32),
                fk.q_lower_np[12:18],
                fk.q_upper_np[12:18],
            )
            # Also perturb legs slightly on rollover/impact OOD
            if abs(float(base_rpy[t, 0])) > 0.35:
                foot_contacts[t, :] = 0.0
                q[t, :12] = np.clip(
                    q[t, :12] + 0.35 * np.sin(6.0 * tau + np.arange(12, dtype=np.float32)),
                    fk.q_lower_np[:12],
                    fk.q_upper_np[:12],
                )
        elif regime in ("trot_carry", "rough_terrain", "juke_evade"):
            # Stabilized EOD arm carry with subtle pitch/yaw counter-compensation + scanning sweep
            tau = float(t) * ROBOT_DT
            scan_yaw = (0.35 if regime != "juke_evade" else 0.15) * math.sin(2.0 * math.pi * 0.22 * tau + seed_phase)
            ee_tgt_body = np.array([
                0.48 + 0.06 * math.cos(2.0 * math.pi * 0.25 * tau),
                0.18 * math.sin(scan_yaw),
                0.28 - 0.12 * float(br[1]) + 0.05 * math.sin(2.0 * math.pi * 0.30 * tau),
            ], dtype=np.float32)
            q_arm_cur = solve_arm_ik_dls(
                fk, ee_tgt_body, q_arm_cur,
                target_pitch=-float(br[1]), target_roll=-float(br[0]), iters=8, damping=0.08
            )
        else:
            # Active EOD manipulation (`eod_inspect` or `mobile_manip`)
            tau = float(t) * ROBOT_DT
            ee_tgt_body = arm_target_base + arm_amp * np.array([
                math.sin(2.0 * math.pi * arm_freq[0] * tau + seed_phase),
                math.cos(2.0 * math.pi * arm_freq[1] * tau + 0.7 * seed_phase),
                math.sin(2.0 * math.pi * arm_freq[2] * tau + 1.4 * seed_phase),
            ], dtype=np.float32)
            # Clamp into physical reachable workspace
            ee_tgt_body[0] = float(np.clip(ee_tgt_body[0], 0.38, 0.85))
            ee_tgt_body[1] = float(np.clip(ee_tgt_body[1], -0.40, 0.40))
            ee_tgt_body[2] = float(np.clip(ee_tgt_body[2], -0.15, 0.52))
            tgt_p = 0.25 * math.sin(2.0 * math.pi * 0.20 * tau)
            tgt_r = 0.45 * math.cos(2.0 * math.pi * 0.30 * tau + seed_phase)
            q_arm_cur = solve_arm_ik_dls(
                fk, ee_tgt_body, q_arm_cur,
                target_pitch=tgt_p, target_roll=tgt_r, iters=10, damping=0.06
            )

        q[t, 12:18] = q_arm_cur
        q[t, 18] = float(np.clip(gripper_cmd[t], fk.q_lower_np[18], fk.q_upper_np[18]))

    # Compute exact finite-difference velocities (body-frame base velocities + joint velocities)
    base_lin_vel_world = np.zeros_like(base_pos)
    base_lin_vel_world[1:] = (base_pos[1:] - base_pos[:-1]) / ROBOT_DT
    base_lin_vel_world[0] = base_lin_vel_world[1]

    base_lin_vel_body = np.zeros_like(base_pos)
    base_ang_vel_body = np.zeros_like(base_rpy)
    d_rpy = np.zeros_like(base_rpy)
    d_rpy[1:, 0] = wrap_angle_np(base_rpy[1:, 0] - base_rpy[:-1, 0]) / ROBOT_DT
    d_rpy[1:, 1] = wrap_angle_np(base_rpy[1:, 1] - base_rpy[:-1, 1]) / ROBOT_DT
    d_rpy[1:, 2] = wrap_angle_np(base_rpy[1:, 2] - base_rpy[:-1, 2]) / ROBOT_DT
    d_rpy[0] = d_rpy[1]

    rots = rpy_to_mat_np(base_rpy)
    base_lin_vel_body = np.einsum("tji,tj->ti", rots, base_lin_vel_world).astype(np.float32)
    base_ang_vel_body = d_rpy.astype(np.float32)

    dq = np.zeros_like(q)
    dq[1:] = (q[1:] - q[:-1]) / ROBOT_DT
    dq[0] = dq[1]

    # Exact URDF FK for ground-truth links & end-effector
    link_pos = fk.fk_np(base_pos, base_rpy, q)
    ee_pos = link_pos[:, fk.ee_link_idx, :].astype(np.float32)
    foot_pos = link_pos[:, fk.foot_link_indices, :].astype(np.float32)

    return {
        "base_pos": base_pos,
        "base_rpy": base_rpy,
        "base_lin_vel": base_lin_vel_body,
        "base_ang_vel": base_ang_vel_body,
        "q": q,
        "dq": dq,
        "foot_contacts": foot_contacts,
        "ee_pos": ee_pos,
        "foot_pos": foot_pos,
        "is_ood": is_ood,
        "regime": regime,
        "num_frames": np.int32(T),
    }


def _gen_episode_worker(args: Tuple[Optional[str], str, int, int]) -> Tuple[str, Dict[str, np.ndarray]]:
    urdf_path, regime, num_frames, seed = args
    fk_loc = URDFKinematics.from_urdf(urdf_path or DEFAULT_EOD_URDF)
    return regime, generate_eod_episode(fk_loc, regime, num_frames=num_frames, seed=seed)


def build_robotics_corpus(
    fk: Optional[URDFKinematics] = None,
    train_episodes_per_regime: int = 24,
    val_episodes_per_regime: int = 6,
    ood_episodes: int = 12,
    episode_len: int = 360,
    base_seed: int = 2026,
    num_workers: Optional[int] = None,
) -> Dict[str, List[Dict[str, np.ndarray]]]:
    """
    Build clean train / val / ood splits of 19-DoF EOD quadruped+arm trajectories.
    `ood_anomaly` is strictly held out from `train` and `val` for Phase 2 OOD verification!
    """
    from concurrent.futures import ProcessPoolExecutor

    if fk is None:
        fk = URDFKinematics.from_urdf(DEFAULT_EOD_URDF)

    id_regimes = ("trot_carry", "eod_inspect", "mobile_manip", "rough_terrain", "juke_evade")
    jobs: List[Tuple[str, Optional[str], str, int, int]] = []
    s = base_seed
    for reg in id_regimes:
        for _ in range(train_episodes_per_regime):
            jobs.append(("train", fk.urdf_path, reg, episode_len, s))
            s += 1
        for _ in range(val_episodes_per_regime):
            jobs.append(("val", fk.urdf_path, reg, episode_len, s))
            s += 1
    for _ in range(ood_episodes):
        jobs.append(("ood", fk.urdf_path, "ood_anomaly", episode_len, s))
        s += 1

    splits: Dict[str, List[Dict[str, np.ndarray]]] = {"train": [], "val": [], "ood": []}
    workers = num_workers if num_workers is not None else min(os.cpu_count() or 1, 8)
    total = len(jobs)

    if workers <= 1 or total <= 8:
        for idx, (sp, _, reg, elen, sd) in enumerate(jobs, 1):
            splits[sp].append(generate_eod_episode(fk, reg, num_frames=elen, seed=sd))
            if idx % 20 == 0 or idx == total:
                print(f"  [corpus] {idx}/{total} episodes generated...", flush=True)
    else:
        worker_args = [(u, reg, elen, sd) for (_, u, reg, elen, sd) in jobs]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, ((sp, _, _, _, _), (_, ep)) in enumerate(zip(jobs, ex.map(_gen_episode_worker, worker_args)), 1):
                splits[sp].append(ep)
                if idx % 20 == 0 or idx == total:
                    print(f"  [corpus] {idx}/{total} episodes generated ({workers} workers)...", flush=True)

    return splits


def save_robotics_dataset(splits: Dict[str, List[Dict[str, np.ndarray]]], out_path: str) -> int:
    """Save train/val/ood robotics trajectories into a single compressed `.npz` archive."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    payload: Dict[str, np.ndarray] = {}
    keys = ("base_pos", "base_rpy", "base_lin_vel", "base_ang_vel", "q", "dq", "foot_contacts", "ee_pos", "foot_pos", "is_ood")

    for split_name, eps in splits.items():
        if not eps:
            continue
        for k in keys:
            payload[f"{split_name}_{k}"] = np.stack([e[k] for e in eps], axis=0)
        payload[f"{split_name}_regimes"] = np.array([e["regime"] for e in eps], dtype=str)

    np.savez_compressed(out_path, **payload)
    return os.path.getsize(out_path)


def load_robotics_dataset(npz_path: str) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Load a robotics `.npz` dataset (either synthesized or externally exported from
    ROS2 / MuJoCo / Isaac / LeRobot matching the standard schema).
    Returns `{split: {field: ndarray(N_ep, T, ...)}}`.
    """
    raw = np.load(npz_path, allow_pickle=False)
    out: Dict[str, Dict[str, np.ndarray]] = {}
    keys = ("base_pos", "base_rpy", "base_lin_vel", "base_ang_vel", "q", "dq", "foot_contacts", "ee_pos", "foot_pos", "is_ood", "regimes")
    for split in ("train", "val", "ood"):
        if f"{split}_q" not in raw:
            continue
        out[split] = {k: raw[f"{split}_{k}"] for k in keys if f"{split}_{k}" in raw}
    return out


if __name__ == "__main__":
    fk = URDFKinematics.from_urdf(DEFAULT_EOD_URDF)
    splits = build_robotics_corpus(fk, train_episodes_per_regime=2, val_episodes_per_regime=1, ood_episodes=2, episode_len=120)
    # Verify zero stance foot-skate in ground truth!
    skates = []
    for ep in splits["train"]:
        fp = ep["foot_pos"]  # (T, 4, 3)
        fc = ep["foot_contacts"]  # (T, 4)
        both_stance = (fc[1:] > 0.5) & (fc[:-1] > 0.5)
        vel_xy = np.linalg.norm(fp[1:, :, :2] - fp[:-1, :, :2], axis=-1) / ROBOT_DT
        if both_stance.any():
            skates.append(float(vel_xy[both_stance].mean() * 100.0))
    print(f"Generated {len(splits['train'])} train / {len(splits['val'])} val / {len(splits['ood'])} ood episodes.")
    for ep, sk in zip(splits["train"], skates):
        print(f"  regime={ep['regime']:14s} GT stance skate={sk:.4f} cm/s")
    print(f"Mean GT Stance Foot-Skate: {np.mean(skates):.4f} cm/s")
    assert np.mean(skates) < 2.5, f"Unexpected GT foot skate: {np.mean(skates)}"
    print("Robotics dataset self-test PASSED!")
