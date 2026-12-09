"""
Zero-Shot Cross-Dataset Generalization Benchmark: Official Carnegie Mellon (CMU) Motion Capture Database.

Downloads a diverse subset of official CMU MoCap 120 Hz .bvh clips (different capture studio,
different optical Vicon hardware, different 31-joint skeleton topology, different human actors &
multi-activity sequences including Subject 86 long mixed-action clips), downsamples cleanly to 30 Hz,
converts official CMU units (1 unit = 0.056444 m) to meters, aligns floor height, and retargets to
our exact 17-joint canonical representation (zero training/fine-tuning on CMU!).
"""

from __future__ import annotations

import os
import urllib.request
from typing import Dict, List

import numpy as np

from lafan1_ingest import (
    CANONICAL_PARENTS,
    DT,
    LEFT_FOOT_IDX,
    NUM_BONES,
    NUM_JOINTS,
    RIGHT_FOOT_IDX,
    _euler_zyx_to_mat,
    fk_from_bone_dirs_np,
    wrap_angle_np,
)

CMU_UNIT_TO_METERS = 0.056444  # Official CMU MoCap scale: (1 / 0.45) inches = 5.6444 cm

CMU_CANONICAL_MAP = [
    "Hips",         # 0 (re-centered to midpoint of LeftUpLeg & RightUpLeg for exact anatomical pelvis match!)
    "LowerBack",    # 1 (Lower Spine)
    "Spine",        # 2 (Mid-Chest, matching LAFAN1 Spine2 anatomical height!)
    "Neck1",        # 3 (True anatomical Neck; CMU 'Neck' is a zero-length dummy joint)
    "Head",         # 4
    "LeftArm",      # 5
    "LeftForeArm",  # 6
    "LeftHand",     # 7
    "RightArm",     # 8
    "RightForeArm", # 9
    "RightHand",    # 10
    "LeftUpLeg",    # 11
    "LeftLeg",      # 12
    "LeftFoot",     # 13
    "RightUpLeg",   # 14
    "RightLeg",     # 15
    "RightFoot",    # 16
]

# Diverse official CMU clips (walk, run, jump, boxing, basketball, dance, long Subject 86 multi-action!)
CMU_CLIPS_MANIFEST = [
    ("002", "02_03.bvh", "run_jog"),
    ("006", "06_01.bvh", "basketball"),
    ("009", "09_06.bvh", "run_turn"),
    ("013", "13_17.bvh", "boxing_punch"),
    ("013", "13_29.bvh", "jump_exercise"),
    ("016", "16_15.bvh", "walk_turn"),
    ("016", "16_35.bvh", "run_stop"),
    ("035", "35_01.bvh", "walk_stride"),
    ("035", "35_17.bvh", "run_sprint"),
    ("055", "55_01.bvh", "dance_acro"),
    ("086", "86_01.bvh", "multi_jump_walk"),
    ("086", "86_02.bvh", "multi_walk_run_punch"),
    ("086", "86_05.bvh", "multi_walk_turn_kick"),
    ("086", "86_06.bvh", "multi_walk_crouch_run"),
]


def download_cmu_subset(out_dir: str = "data/cmu_zeroshot") -> List[tuple]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for sub, fname, label in CMU_CLIPS_MANIFEST:
        dst = os.path.join(out_dir, fname)
        if not os.path.exists(dst) or os.path.getsize(dst) < 2000:
            url = f"https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/{sub}/{fname}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "LatentSync-Research"})
                with urllib.request.urlopen(req, timeout=20) as r:
                    raw = r.read()
                with open(dst, "wb") as f:
                    f.write(raw)
                print(f"  Downloaded CMU {fname} ({len(raw)/1024:.0f} KB) [{label}]", flush=True)
            except Exception as e:
                print(f"  Skipping CMU {fname}: {e}", flush=True)
                continue
        paths.append((dst, sub, label))
    return paths


def parse_cmu_bvh(filepath: str, subject: str, action_family: str) -> Dict[str, np.ndarray]:
    names: List[str] = []
    parents: List[int] = []
    offsets: List[List[float]] = []
    channels_count: List[int] = []
    stack: List[int] = []
    in_end_site = False
    motion_lines: List[str] = []
    in_motion = False
    frame_time = 1.0 / 120.0

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if in_motion:
                if line.startswith("Frames:"):
                    continue
                if line.startswith("Frame Time:"):
                    frame_time = float(line.split(":")[1].strip())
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
                    offsets[stack[-1]] = [float(x) for x in line.split()[1:4]]
            elif line.startswith("CHANNELS "):
                if not in_end_site:
                    channels_count[stack[-1]] = int(line.split()[1])
            elif line == "}":
                popped = stack.pop()
                if popped == -2:
                    in_end_site = False

    # Downsample cleanly from native FPS (120 Hz -> stride 4 -> 30 Hz)
    stride = max(1, int(round((1.0 / 30.0) / max(frame_time, 1e-4))))
    motion_sub = motion_lines[::stride]

    data = np.fromstring(" ".join(motion_sub), sep=" ", dtype=np.float32)
    total_ch = sum(channels_count)
    T = data.size // total_ch
    frames = data[:T * total_ch].reshape(T, total_ch)

    J_all = len(names)
    offsets_m = np.array(offsets, dtype=np.float32) * CMU_UNIT_TO_METERS

    world_pos = np.zeros((T, J_all, 3), dtype=np.float32)
    world_rot = np.zeros((T, J_all, 3, 3), dtype=np.float32)

    ch_idx = 0
    for j in range(J_all):
        nc = channels_count[j]
        if j == 0:
            world_pos[:, 0, :] = frames[:, ch_idx:ch_idx + 3] * CMU_UNIT_TO_METERS
            world_rot[:, 0] = _euler_zyx_to_mat(
                frames[:, ch_idx + 3], frames[:, ch_idx + 4], frames[:, ch_idx + 5]
            )
        else:
            p = parents[j]
            if nc >= 3:
                R_loc = _euler_zyx_to_mat(
                    frames[:, ch_idx], frames[:, ch_idx + 1], frames[:, ch_idx + 2]
                )
            else:
                R_loc = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 3, 3))
            world_rot[:, j] = world_rot[:, p] @ R_loc
            world_pos[:, j] = world_pos[:, p] + (world_rot[:, p] @ offsets_m[j])
        ch_idx += nc

    name_to_idx = {n: i for i, n in enumerate(names)}
    canon_idxs = [name_to_idx[n] for n in CMU_CANONICAL_MAP]
    joints_raw = world_pos[:, canon_idxs, :].copy()  # (T, 17, 3)

    # Anatomically align pelvis origin to midpoint of LeftUpLeg (11) & RightUpLeg (14)
    # (in CMU BVH, ROOT Hips sits ~12cm above femoral heads; in LAFAN1, Hips sits at femoral-head midpoint!)
    joints_raw[:, 0, :] = 0.5 * (joints_raw[:, 11, :] + joints_raw[:, 14, :])

    # Align floor height so lowest 2nd-percentile ankle height sits at ~0.075 m (matching LAFAN1 ankle height!)
    ankle_y = np.minimum(joints_raw[:, LEFT_FOOT_IDX, 1], joints_raw[:, RIGHT_FOOT_IDX, 1])
    floor_shift = float(np.percentile(ankle_y, 2)) - 0.075
    joints_raw[:, :, 1] -= floor_shift

    # Identical facing-yaw & canonical unit bone direction extraction as LAFAN1
    hip_l2r = joints_raw[:, 11, :] - joints_raw[:, 14, :]
    sh_l2r = joints_raw[:, 5, :] - joints_raw[:, 8, :]
    left_vec = 0.65 * hip_l2r + 0.35 * sh_l2r
    fwd_x = -left_vec[:, 2]
    fwd_z = left_vec[:, 0]
    root_yaw = wrap_angle_np(np.unwrap(np.arctan2(fwd_x, fwd_z))).astype(np.float32)

    raw_bone_vecs = np.zeros((T, NUM_BONES, 3), dtype=np.float32)
    for c in range(1, NUM_JOINTS):
        p = CANONICAL_PARENTS[c]
        raw_bone_vecs[:, c - 1, :] = joints_raw[:, c, :] - joints_raw[:, p, :]
    bone_lens_per_frame = np.linalg.norm(raw_bone_vecs, axis=-1)
    rig_bone_lengths = np.median(bone_lens_per_frame, axis=0).astype(np.float32)
    leg_len = float(0.5 * ((rig_bone_lengths[11] + rig_bone_lengths[12]) + (rig_bone_lengths[14] + rig_bone_lengths[15])))

    unit_world = raw_bone_vecs / np.maximum(bone_lens_per_frame[..., None], 1e-6)
    cy = np.cos(root_yaw)[:, None]
    sy = np.sin(root_yaw)[:, None]
    dx_l = unit_world[..., 0] * cy - unit_world[..., 2] * sy
    dy_l = unit_world[..., 1]
    dz_l = unit_world[..., 0] * sy + unit_world[..., 2] * cy
    bone_dirs_loc = np.stack([dx_l, dy_l, dz_l], axis=-1).astype(np.float32)

    root_x = joints_raw[:, 0, 0].astype(np.float32)
    root_y = joints_raw[:, 0, 1].astype(np.float32)
    root_z = joints_raw[:, 0, 2].astype(np.float32)

    v_fwd = np.zeros(T, dtype=np.float32)
    v_lat = np.zeros(T, dtype=np.float32)
    v_yaw = np.zeros(T, dtype=np.float32)
    if T > 1:
        vx_w = (root_x[1:] - root_x[:-1]) / DT
        vz_w = (root_z[1:] - root_z[:-1]) / DT
        sy1, cy1 = np.sin(root_yaw[1:]), np.cos(root_yaw[1:])
        v_fwd[1:] = vx_w * sy1 + vz_w * cy1
        v_lat[1:] = vx_w * cy1 - vz_w * sy1
        v_yaw[1:] = wrap_angle_np(root_yaw[1:] - root_yaw[:-1]) / DT
        v_fwd[0], v_lat[0], v_yaw[0] = v_fwd[1], v_lat[1], v_yaw[1]

    fk_joints = fk_from_bone_dirs_np(root_x, root_z, root_y, root_yaw, bone_dirs_loc, rig_bone_lengths)
    retarget_err_cm = float(np.linalg.norm(fk_joints - joints_raw, axis=-1).mean() * 100.0)

    return {
        "clip_name": os.path.basename(filepath).replace(".bvh", ""),
        "subject": f"cmu_{subject}",
        "action_family": action_family,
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
    }


def load_cmu_zeroshot(out_dir: str = "data/cmu_zeroshot", cache_path: str = "data/cmu_zeroshot_cache.npz") -> List[Dict[str, np.ndarray]]:
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        n = int(z["num_clips"])
        clips = []
        for i in range(n):
            p = f"c{i}_"
            clips.append({
                "clip_name": str(z[p + "clip_name"]),
                "subject": str(z[p + "subject"]),
                "action_family": str(z[p + "action_family"]),
                "num_frames": int(z[p + "num_frames"]),
                "root_x": z[p + "root_x"], "root_z": z[p + "root_z"],
                "root_y": z[p + "root_y"], "root_yaw": z[p + "root_yaw"],
                "v_fwd": z[p + "v_fwd"], "v_lat": z[p + "v_lat"], "v_yaw": z[p + "v_yaw"],
                "bone_dirs": z[p + "bone_dirs"], "rig_lengths": z[p + "rig_lengths"],
                "leg_len": np.float32(z[p + "leg_len"]),
                "retarget_err_cm": float(z[p + "retarget_err_cm"]),
            })
        return clips

    paths = download_cmu_subset(out_dir)
    clips = []
    for fpath, sub, label in paths:
        try:
            c = parse_cmu_bvh(fpath, sub, label)
            if c["num_frames"] >= 180:
                clips.append(c)
        except Exception as e:
            print(f"  Parse error on {fpath}: {e}")

    save_d = {"num_clips": np.array(len(clips))}
    for i, c in enumerate(clips):
        p = f"c{i}_"
        for k, v in c.items():
            save_d[p + k] = np.array(v) if not isinstance(v, np.ndarray) else v
    np.savez(cache_path, **save_d)
    return clips


if __name__ == "__main__":
    clips = load_cmu_zeroshot()
    tot_f = sum(c["num_frames"] for c in clips)
    print(f"\nLoaded {len(clips)} official CMU MoCap zero-shot clips ({tot_f:,} frames @ 30 Hz):")
    for c in clips:
        print(f"  {c['clip_name']:8s} [{c['action_family']:22s}] T={c['num_frames']:4d} | leg_len={float(c['leg_len']):.3f}m | retarget_err={c['retarget_err_cm']:.3f}cm")
