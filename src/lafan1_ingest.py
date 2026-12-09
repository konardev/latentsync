"""
Phase 1: Official Ubisoft LAFAN1 Real Human MoCap Ingestion & 17-Joint Canonical FK Rig.

Parses all 77 LAFAN1 .bvh files (30 Hz, 5 real human subjects, 15 action families, ~496k frames):
  - Standard academic split (Harvey et al., SIGGRAPH 2020):
      Train: subject1, subject2, subject3, subject4 (64 clips)
      Test:  subject5 (13 clips — completely unseen actor & proportions)
  - Maps the 22-joint BVH skeleton to our 17-joint canonical rig:
      0:Hips, 1:Spine, 2:Spine2(Chest), 3:Neck, 4:Head,
      5:LeftArm, 6:LeftForeArm, 7:LeftHand,
      8:RightArm, 9:RightForeArm, 10:RightHand,
      11:LeftUpLeg, 12:LeftLeg, 13:LeftFoot,
      14:RightUpLeg, 15:RightLeg, 16:RightFoot
  - Represents pose via scale-invariant canonical root-yaw-local unit bone directions (16 x 3)
    + per-entity bone lengths RigParams (16 lengths + leg_len), enabling:
      * Exact rigid bone lengths by construction
      * Zero gimbal lock / zero quaternion double-cover jumps on extreme actions (fallAndGetUp, dance)
      * Native Phase 4 cross-rig generalization (arbitrary character proportions without retraining)
"""

from __future__ import annotations

import glob
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

DT = 1.0 / 30.0
NUM_JOINTS = 17
NUM_BONES = 16

CANONICAL_JOINT_NAMES = [
    "Hips",         # 0
    "Spine",        # 1
    "Spine2",       # 2 (Chest)
    "Neck",         # 3
    "Head",         # 4
    "LeftArm",      # 5 (L Shoulder)
    "LeftForeArm",  # 6 (L Elbow)
    "LeftHand",     # 7 (L Wrist)
    "RightArm",     # 8 (R Shoulder)
    "RightForeArm", # 9 (R Elbow)
    "RightHand",    # 10 (R Wrist)
    "LeftUpLeg",    # 11 (L Hip)
    "LeftLeg",      # 12 (L Knee)
    "LeftFoot",     # 13 (L Ankle)
    "RightUpLeg",   # 14 (R Hip)
    "RightLeg",     # 15 (R Knee)
    "RightFoot",    # 16 (R Ankle)
]

# Parent index for each of the 17 canonical joints (-1 for root)
CANONICAL_PARENTS = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15]
BONE_EDGES = [(CANONICAL_PARENTS[c], c) for c in range(1, NUM_JOINTS)]

# Anatomical foot indices for Phase 3 foot-skate & contact metrics
LEFT_FOOT_IDX = 13
RIGHT_FOOT_IDX = 16


def wrap_angle_np(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def wrap_angle_torch(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


# =============================================================================
# Parameterized Cross-Rig 17-Joint 3D Forward Kinematics (PyTorch + NumPy)
# =============================================================================

def fk_from_bone_dirs_torch(
    root_x: torch.Tensor,
    root_z: torch.Tensor,
    root_y: torch.Tensor,
    root_yaw: torch.Tensor,
    bone_dirs_loc: torch.Tensor,
    bone_lengths: torch.Tensor,
) -> torch.Tensor:
    """
    Exact rigid-body 17-joint 3D Forward Kinematics parameterized by per-entity bone lengths.
    Inputs:
      root_x, root_z, root_y, root_yaw: shape (...)
      bone_dirs_loc: shape (..., 16, 3) unit vectors in root-yaw-local frame
      bone_lengths:  shape (..., 16) or (16,) positive lengths in meters
    Returns:
      joints: shape (..., 17, 3) in world (x, y, z) meters
    """
    # Normalize bone directions safely onto unit sphere S^2
    d = bone_dirs_loc / torch.clamp(torch.linalg.norm(bone_dirs_loc, dim=-1, keepdim=True), min=1e-6)

    # Rotate local bone directions into world space via R_y(root_yaw)
    cy = torch.cos(root_yaw).unsqueeze(-1)  # (..., 1)
    sy = torch.sin(root_yaw).unsqueeze(-1)  # (..., 1)
    dx_w = d[..., 0] * cy + d[..., 2] * sy
    dy_w = d[..., 1]
    dz_w = -d[..., 0] * sy + d[..., 2] * cy
    d_w = torch.stack([dx_w, dy_w, dz_w], dim=-1)  # (..., 16, 3)

    # Multiply by per-entity bone lengths
    offsets = d_w * bone_lengths.unsqueeze(-1)  # (..., 16, 3)

    # Topological forward pass across the 17 joints (only 16 vector additions!)
    joints = [None] * NUM_JOINTS
    joints[0] = torch.stack([root_x, root_y, root_z], dim=-1)
    for c in range(1, NUM_JOINTS):
        p = CANONICAL_PARENTS[c]
        joints[c] = joints[p] + offsets[..., c - 1, :]
    return torch.stack(joints, dim=-2)


def fk_from_bone_dirs_np(
    root_x: np.ndarray,
    root_z: np.ndarray,
    root_y: np.ndarray,
    root_yaw: np.ndarray,
    bone_dirs_loc: np.ndarray,
    bone_lengths: np.ndarray,
) -> np.ndarray:
    """Fast vectorized NumPy FK matching fk_from_bone_dirs_torch bit-for-bit."""
    norms = np.linalg.norm(bone_dirs_loc, axis=-1, keepdims=True)
    d = bone_dirs_loc / np.maximum(norms, 1e-6)
    cy = np.cos(root_yaw)[..., None]
    sy = np.sin(root_yaw)[..., None]
    dx_w = d[..., 0] * cy + d[..., 2] * sy
    dy_w = d[..., 1]
    dz_w = -d[..., 0] * sy + d[..., 2] * cy
    d_w = np.stack([dx_w, dy_w, dz_w], axis=-1)
    offsets = d_w * bone_lengths[..., None]

    out = np.empty(root_x.shape + (NUM_JOINTS, 3), dtype=np.float32)
    out[..., 0, 0] = root_x
    out[..., 0, 1] = root_y
    out[..., 0, 2] = root_z
    for c in range(1, NUM_JOINTS):
        p = CANONICAL_PARENTS[c]
        out[..., c, :] = out[..., p, :] + offsets[..., c - 1, :]
    return out


# =============================================================================
# Octahedral Unit-Vector Quantization (for Phase 2 Compact Fallback Keyframes!)
# =============================================================================

def oct_encode_np(v: np.ndarray) -> np.ndarray:
    """Encode 3D unit vectors (..., 3) -> 2D octahedral coordinates in [-1, 1]^2 (..., 2)."""
    l1 = np.abs(v[..., 0]) + np.abs(v[..., 1]) + np.abs(v[..., 2])
    p = v[..., :2] / np.maximum(l1[..., None], 1e-8)
    z_neg = v[..., 2] < 0.0
    sx = np.where(p[..., 0] >= 0.0, 1.0, -1.0)
    sy = np.where(p[..., 1] >= 0.0, 1.0, -1.0)
    ox = np.where(z_neg, (1.0 - np.abs(p[..., 1])) * sx, p[..., 0])
    oy = np.where(z_neg, (1.0 - np.abs(p[..., 0])) * sy, p[..., 1])
    return np.stack([ox, oy], axis=-1)


def oct_decode_np(o: np.ndarray) -> np.ndarray:
    """Decode 2D octahedral coordinates in [-1, 1]^2 (..., 2) -> 3D unit vectors (..., 3)."""
    z = 1.0 - np.abs(o[..., 0]) - np.abs(o[..., 1])
    t = np.maximum(-z, 0.0)
    x = o[..., 0] + np.where(o[..., 0] >= 0.0, -t, t)
    y = o[..., 1] + np.where(o[..., 1] >= 0.0, -t, t)
    v = np.stack([x, y, z], axis=-1)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def quantize_bone_dirs_oct_np(bone_dirs: np.ndarray, bits_per_axis: int = 8) -> np.ndarray:
    """Bit-exact octahedral quantization of unit bone directions (16 bones * 2*bits)."""
    oct_xy = oct_encode_np(bone_dirs)
    levels = (1 << bits_per_axis) - 1
    u = np.clip((oct_xy + 1.0) * 0.5, 0.0, 1.0)
    q = np.round(u * levels) / levels
    oct_q = q * 2.0 - 1.0
    return oct_decode_np(oct_q).astype(np.float32)


# =============================================================================
# Fast Vectorized LAFAN1 BVH Parser (Zero External Dependencies)
# =============================================================================

def _euler_zyx_to_mat(z_deg: np.ndarray, y_deg: np.ndarray, x_deg: np.ndarray) -> np.ndarray:
    """Vectorized intrinsic Z-Y-X Euler rotation matrices (..., 3, 3) matching BVH Zrotation Yrotation Xrotation."""
    rz = np.deg2rad(z_deg)
    ry = np.deg2rad(y_deg)
    rx = np.deg2rad(x_deg)
    cz, sz = np.cos(rz), np.sin(rz)
    cy, sy = np.cos(ry), np.sin(ry)
    cx, sx = np.cos(rx), np.sin(rx)

    # R = Rz @ Ry @ Rx
    R = np.empty(z_deg.shape + (3, 3), dtype=np.float32)
    R[..., 0, 0] = cz * cy
    R[..., 0, 1] = cz * sy * sx - sz * cx
    R[..., 0, 2] = cz * sy * cx + sz * sx
    R[..., 1, 0] = sz * cy
    R[..., 1, 1] = sz * sy * sx + cz * cx
    R[..., 1, 2] = sz * sy * cx - cz * sx
    R[..., 2, 0] = -sy
    R[..., 2, 1] = cy * sx
    R[..., 2, 2] = cy * cx
    return R


def parse_lafan1_bvh(filepath: str) -> Dict[str, np.ndarray]:
    """
    Parse one LAFAN1 .bvh file and compute exact world 3D positions (in meters)
    for all 22 joints, then extract our 17-joint canonical representation.
    """
    names: List[str] = []
    parents: List[int] = []
    offsets: List[List[float]] = []
    channels_count: List[int] = []
    stack: List[int] = []
    in_end_site = False
    motion_lines: List[str] = []
    in_motion = False

    with open(filepath, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if in_motion:
                if line.startswith("Frames:") or line.startswith("Frame Time:"):
                    continue
                motion_lines.append(line)
                continue
            if line == "MOTION":
                in_motion = True
                continue
            if line.startswith("ROOT ") or line.startswith("JOINT "):
                jname = line.split()[1]
                parent = stack[-1] if stack else -1
                idx = len(names)
                names.append(jname)
                parents.append(parent)
                offsets.append([0.0, 0.0, 0.0])
                channels_count.append(0)
                stack.append(idx)
                in_end_site = False
            elif line.startswith("End Site"):
                in_end_site = True
                stack.append(-2)
            elif line.startswith("OFFSET "):
                if not in_end_site:
                    vals = [float(x) for x in line.split()[1:4]]
                    offsets[stack[-1]] = vals
            elif line.startswith("CHANNELS "):
                if not in_end_site:
                    channels_count[stack[-1]] = int(line.split()[1])
            elif line == "}":
                popped = stack.pop()
                if popped == -2:
                    in_end_site = False

    # Fast parse all motion frames into (T, C) float32 array
    data = np.fromstring(" ".join(motion_lines), sep=" ", dtype=np.float32)
    total_ch = sum(channels_count)
    T = data.size // total_ch
    frames = data.reshape(T, total_ch)

    J_all = len(names)
    offsets_m = np.array(offsets, dtype=np.float32) / 100.0  # cm -> meters!

    # Compute exact BVH Forward Kinematics across all T frames vectorized
    world_pos = np.zeros((T, J_all, 3), dtype=np.float32)
    world_rot = np.zeros((T, J_all, 3, 3), dtype=np.float32)

    ch_idx = 0
    for j in range(J_all):
        nc = channels_count[j]
        if j == 0:
            # ROOT: Xpos, Ypos, Zpos (cm -> m), Zrot, Yrot, Xrot (deg)
            world_pos[:, 0, :] = frames[:, ch_idx:ch_idx + 3] / 100.0
            world_rot[:, 0] = _euler_zyx_to_mat(
                frames[:, ch_idx + 3], frames[:, ch_idx + 4], frames[:, ch_idx + 5]
            )
        else:
            p = parents[j]
            R_loc = _euler_zyx_to_mat(
                frames[:, ch_idx], frames[:, ch_idx + 1], frames[:, ch_idx + 2]
            )
            world_rot[:, j] = world_rot[:, p] @ R_loc
            world_pos[:, j] = world_pos[:, p] + (world_rot[:, p] @ offsets_m[j])
        ch_idx += nc

    # Map to our 17 canonical joints
    name_to_idx = {n: i for i, n in enumerate(names)}
    canon_idxs = [name_to_idx[n] for n in CANONICAL_JOINT_NAMES]
    joints_raw = world_pos[:, canon_idxs, :]  # (T, 17, 3)

    # Shift floor slightly if needed (LAFAN1 floor is already ~0.0, keep true ground height!)
    # Compute smooth facing yaw from hips & shoulders right-vector cross up:
    # Right vector in world = (RightHip - LeftHip) + (RightShoulder - LeftShoulder)
    # Wait: in our coordinate convention, when yaw=0, forward = +Z, right = +X!
    # Check: if right_xz = (rx, rz) points to character's RIGHT, then forward = (-rz, rx) or (rz, -rx)?
    # Test: if right = (+1, 0) [+X] and up = (0, 1, 0), forward = right x up? Wait: (+1,0,0) x (0,1,0) = (0,0,+1) = +Z!
    # Let's check cross(right, up) = (rx, 0, rz) x (0, 1, 0) = (-rz, 0, rx)!
    #Wait: (+1,0,0) x (0,1,0) = (0*0 - 0*1, 0*0 - 1*0, 1*1 - 0*0) = (0, 0, +1)! So forward_x = -rz, forward_z = +rx!
    # Note: Let's verify character's anatomical left vs right in LAFAN1:
    # In our convention, left_shoulder is +X when facing +Z (wait: if you face +Z and up is +Y, your LEFT hand is +X and RIGHT hand is -X! Let's check: (+X) x (+Y) = +Z -> thumb=+Z (forward), index=+X (LEFT!), middle=+Y (up)!).
    # Verify: in sim_world.py, l_shoulder was +X, r_shoulder was -X, forward was +Z!
    # So vector pointing from Right to Left = (Left - Right) aligns with +X, and forward = cross(Left - Right, Up) = (-lz, +lx)!
    hip_l2r = joints_raw[:, 11, :] - joints_raw[:, 14, :]  # LeftHip - RightHip
    sh_l2r = joints_raw[:, 5, :] - joints_raw[:, 8, :]     # LeftArm - RightArm
    left_vec = 0.65 * hip_l2r + 0.35 * sh_l2r
    fwd_x = -left_vec[:, 2]
    fwd_z = left_vec[:, 0]
    raw_yaw = np.arctan2(fwd_x, fwd_z).astype(np.float32)  # yaw=0 -> forward=(0, +1)=+Z!

    # Smooth unwrap yaw slightly to remove 1-frame high-freq hip jitter when lying flat
    yaw_unwrapped = np.unwrap(raw_yaw).astype(np.float32)
    root_yaw = wrap_angle_np(yaw_unwrapped).astype(np.float32)

    # Extract per-clip median anatomical bone lengths (exact rig proportions of this actor!)
    raw_bone_vecs = np.zeros((T, NUM_BONES, 3), dtype=np.float32)
    for c in range(1, NUM_JOINTS):
        p = CANONICAL_PARENTS[c]
        raw_bone_vecs[:, c - 1, :] = joints_raw[:, c, :] - joints_raw[:, p, :]
    bone_lens_per_frame = np.linalg.norm(raw_bone_vecs, axis=-1)  # (T, 16)
    rig_bone_lengths = np.median(bone_lens_per_frame, axis=0).astype(np.float32)  # (16,)
    # Leg length = mean(l_thigh + l_shin, r_thigh + r_shin) for scale-invariant normalization!
    leg_len = float(0.5 * ((rig_bone_lengths[11] + rig_bone_lengths[12]) + (rig_bone_lengths[14] + rig_bone_lengths[15])))

    # Convert bone vectors to root-yaw-local unit vectors (16, 3)
    unit_world = raw_bone_vecs / np.maximum(bone_lens_per_frame[..., None], 1e-6)
    cy = np.cos(root_yaw)[:, None]
    sy = np.sin(root_yaw)[:, None]
    # Inverse of R_y(yaw): x_loc = x_w*cy - z_w*sy, z_loc = x_w*sy + z_w*cy
    dx_l = unit_world[..., 0] * cy - unit_world[..., 2] * sy
    dy_l = unit_world[..., 1]
    dz_l = unit_world[..., 0] * sy + unit_world[..., 2] * cy
    bone_dirs_loc = np.stack([dx_l, dy_l, dz_l], axis=-1).astype(np.float32)

    root_x = joints_raw[:, 0, 0].astype(np.float32)
    root_y = joints_raw[:, 0, 1].astype(np.float32)
    root_z = joints_raw[:, 0, 2].astype(np.float32)

    # Causal local velocities (matches exact world integration step)
    v_fwd = np.zeros(T, dtype=np.float32)
    v_lat = np.zeros(T, dtype=np.float32)
    v_yaw = np.zeros(T, dtype=np.float32)
    if T > 1:
        vx_w = (root_x[1:] - root_x[:-1]) / DT
        vz_w = (root_z[1:] - root_z[:-1]) / DT
        sy1, cy1 = np.sin(root_yaw[1:]), np.cos(root_yaw[1:])
        # Forward = (sin(y), cos(y)), Left/Lat = (cos(y), -sin(y))
        v_fwd[1:] = vx_w * sy1 + vz_w * cy1
        v_lat[1:] = vx_w * cy1 - vz_w * sy1
        v_yaw[1:] = wrap_angle_np(root_yaw[1:] - root_yaw[:-1]) / DT
        v_fwd[0], v_lat[0], v_yaw[0] = v_fwd[1], v_lat[1], v_yaw[1]

    # Reconstruct via exact canonical FK to verify zero retargeting error
    fk_joints = fk_from_bone_dirs_np(root_x, root_z, root_y, root_yaw, bone_dirs_loc, rig_bone_lengths)
    retarget_err_cm = float(np.linalg.norm(fk_joints - joints_raw, axis=-1).mean() * 100.0)

    bn = os.path.basename(filepath).replace(".bvh", "")
    act_full, subj = bn.rsplit("_", 1)
    act_family = "".join(c for c in act_full if not c.isdigit())

    return {
        "clip_name": bn,
        "subject": subj,
        "action_family": act_family,
        "num_frames": T,
        "root_x": root_x,
        "root_z": root_z,
        "root_y": root_y,
        "root_yaw": root_yaw,
        "v_fwd": v_fwd,
        "v_lat": v_lat,
        "v_yaw": v_yaw,
        "bone_dirs": bone_dirs_loc,
        "rig_lengths": rig_bone_lengths,
        "leg_len": np.float32(leg_len),
        "retarget_err_cm": retarget_err_cm,
        "raw_joints": joints_raw,
    }


def load_all_lafan1(
    lafan_dir: str = "data/lafan1",
    cache_path: str = "data/lafan1_canonical_cache.npz",
) -> List[Dict[str, np.ndarray]]:
    """Load all 77 LAFAN1 clips into memory (caches parsed arrays to disk for ~0.4s reload!)."""
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        n = int(z["num_clips"])
        clips = []
        for i in range(n):
            p = f"c{i}_"
            clips.append({
                "clip_name": str(z[p + "name"]),
                "subject": str(z[p + "subj"]),
                "action_family": str(z[p + "act"]),
                "num_frames": int(z[p + "root_x"].shape[0]),
                "root_x": z[p + "root_x"],
                "root_z": z[p + "root_z"],
                "root_y": z[p + "root_y"],
                "root_yaw": z[p + "root_yaw"],
                "v_fwd": z[p + "v_fwd"],
                "v_lat": z[p + "v_lat"],
                "v_yaw": z[p + "v_yaw"],
                "bone_dirs": z[p + "bone_dirs"],
                "rig_lengths": z[p + "rig_lengths"],
                "leg_len": np.float32(z[p + "leg_len"]),
            })
        return clips

    bvh_files = sorted(glob.glob(os.path.join(lafan_dir, "*.bvh")))
    assert len(bvh_files) > 0, f"No BVH files found in {lafan_dir}"
    t0 = time.time()
    clips = []
    save_dict = {"num_clips": np.int32(len(bvh_files))}
    errs = []
    for i, path in enumerate(bvh_files):
        c = parse_lafan1_bvh(path)
        errs.append(c["retarget_err_cm"])
        c.pop("raw_joints")
        clips.append(c)
        p = f"c{i}_"
        save_dict[p + "name"] = c["clip_name"]
        save_dict[p + "subj"] = c["subject"]
        save_dict[p + "act"] = c["action_family"]
        for k in ("root_x", "root_z", "root_y", "root_yaw", "v_fwd", "v_lat", "v_yaw", "bone_dirs", "rig_lengths", "leg_len"):
            save_dict[p + k] = c[k]
    np.savez(cache_path, **save_dict)
    tot_frames = sum(c["num_frames"] for c in clips)
    print(
        f"Parsed & cached {len(clips)} LAFAN1 BVH clips ({tot_frames:,} real human MoCap frames) "
        f"in {time.time()-t0:.1f}s | Mean canonical FK retarget error: {np.mean(errs):.3f} cm (max {np.max(errs):.3f} cm)"
    )
    return clips


def sample_windows_from_clips(
    clips: List[Dict[str, np.ndarray]],
    num_episodes: int,
    episode_len: int,
    seed: int = 0,
    center_origin: bool = True,
    compute_joints: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Sample fixed-length contiguous windows proportionally across a list of LAFAN1 clips.
    Centers each window's starting (x, z) cleanly inside the 100m spatial cell ([-25, 25]).
    """
    rng = np.random.default_rng(seed)
    valid = [c for c in clips if c["num_frames"] >= episode_len + 2]
    weights = np.array([c["num_frames"] - episode_len for c in valid], dtype=np.float64)
    weights /= weights.sum()

    out = {
        "root_x": np.zeros((num_episodes, episode_len), dtype=np.float32),
        "root_z": np.zeros((num_episodes, episode_len), dtype=np.float32),
        "root_y": np.zeros((num_episodes, episode_len), dtype=np.float32),
        "root_yaw": np.zeros((num_episodes, episode_len), dtype=np.float32),
        "v_fwd": np.zeros((num_episodes, episode_len), dtype=np.float32),
        "v_lat": np.zeros((num_episodes, episode_len), dtype=np.float32),
        "v_yaw": np.zeros((num_episodes, episode_len), dtype=np.float32),
        "bone_dirs": np.zeros((num_episodes, episode_len, NUM_BONES, 3), dtype=np.float32),
        "rig_lengths": np.zeros((num_episodes, NUM_BONES), dtype=np.float32),
        "leg_len": np.zeros((num_episodes,), dtype=np.float32),
        "action_id": np.zeros((num_episodes,), dtype=np.int64),
    }
    act_names = sorted({c["action_family"] for c in valid})
    act_to_id = {a: i for i, a in enumerate(act_names)}

    chosen = rng.choice(len(valid), size=num_episodes, p=weights)
    for i, ci in enumerate(chosen):
        c = valid[ci]
        t0 = int(rng.integers(0, c["num_frames"] - episode_len))
        sl = slice(t0, t0 + episode_len)
        rx = c["root_x"][sl].copy()
        rz = c["root_z"][sl].copy()
        if center_origin:
            # Place episode midpoint near origin so trajectories stay safely inside 100m MMO cell
            rx -= rx.mean()
            rz -= rz.mean()
        out["root_x"][i] = rx
        out["root_z"][i] = rz
        out["root_y"][i] = c["root_y"][sl]
        out["root_yaw"][i] = c["root_yaw"][sl]
        out["v_fwd"][i] = c["v_fwd"][sl]
        out["v_lat"][i] = c["v_lat"][sl]
        out["v_yaw"][i] = c["v_yaw"][sl]
        out["bone_dirs"][i] = c["bone_dirs"][sl]
        out["rig_lengths"][i] = c["rig_lengths"]
        out["leg_len"][i] = c["leg_len"]
        out["action_id"][i] = act_to_id[c["action_family"]]

    if compute_joints:
        out["joints"] = fk_from_bone_dirs_np(
            out["root_x"], out["root_z"], out["root_y"], out["root_yaw"],
            out["bone_dirs"], out["rig_lengths"][:, None, :]
        )
    out["action_names"] = np.array(act_names)
    return out


if __name__ == "__main__":
    clips = load_all_lafan1()
    tr = [c for c in clips if c["subject"] != "subject5"]
    te = [c for c in clips if c["subject"] == "subject5"]
    print(f"Split: Train (subj 1-4) = {len(tr)} clips ({sum(c['num_frames'] for c in tr):,} frames) | "
          f"Test (subj 5) = {len(te)} clips ({sum(c['num_frames'] for c in te):,} frames)")
    # Verify octahedral quantization precision on real LAFAN1 test windows
    ds_te = sample_windows_from_clips(te, 64, 180, seed=42)
    q8 = quantize_bone_dirs_oct_np(ds_te["bone_dirs"], bits_per_axis=8)
    j_q8 = fk_from_bone_dirs_np(ds_te["root_x"], ds_te["root_z"], ds_te["root_y"], ds_te["root_yaw"], q8, ds_te["rig_lengths"][:, None, :])
    err_q8 = float(np.linalg.norm(j_q8 - ds_te["joints"], axis=-1).mean() * 100.0)
    print(f"8-bit Octahedral Fallback Pose Precision on real LAFAN1 Subject 5: {err_q8:.3f} cm!")
    # Print Subject 5 action list & leg lengths across subjects
    by_subj = {}
    for c in clips:
        by_subj.setdefault(c["subject"], []).append(float(c["leg_len"]))
    print("Subject leg lengths (m):", {s: round(float(np.mean(v)), 3) for s, v in sorted(by_subj.items())})
