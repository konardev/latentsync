"""
Phase 0 & 1: Stage High-DoF Articulated Robotics Dataset into Google Drive (or local `data/`).

Usage:
  Local fast/full generation:
    .venv/Scripts/python.exe src/stage_dataset.py --preset standard
  Remote via colab-cli:
    colab exec -s latentsync -f src/stage_dataset.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from colab_utils import resolve_run_paths, stage_file_to_local_vm
from robotics_dataset import (
    ROBOT_DT,
    build_robotics_corpus,
    load_robotics_dataset,
    save_robotics_dataset,
)
from urdf_fk import DEFAULT_EOD_URDF, URDFKinematics

PRESETS = {
    "smoke":    dict(train_ep=4,  val_ep=2,  ood_ep=2,  ep_len=150),  # ~3,600 frames (~2s)
    "standard": dict(train_ep=24, val_ep=6,  ood_ep=12, ep_len=360),  # ~58,320 frames (~20s)
    "large":    dict(train_ep=60, val_ep=12, ood_ep=20, ep_len=450),  # ~171,000 frames (~55s)
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate & stage 19-DoF EOD robotics dataset to Drive/local.")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="standard")
    ap.add_argument("--urdf", default=DEFAULT_EOD_URDF)
    ap.add_argument("--drive-root", default=None)
    ap.add_argument("--filename", default="eod_quadruped_arm_19dof.npz")
    ap.add_argument("--force", action="store_true", help="Regenerate even if cached dataset already exists.")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    paths = resolve_run_paths(args.drive_root)
    dst_path = os.path.join(paths.datasets, args.filename)
    print(f"[stage_dataset] Store: {'Google Drive' if paths.using_drive else 'Local'} -> {dst_path}")

    if os.path.isfile(dst_path) and not args.force:
        mb = os.path.getsize(dst_path) / (1024.0 * 1024.0)
        print(f"[stage_dataset] Found existing dataset ({mb:.2f} MB). Use --force to regenerate.")
    else:
        cfg = PRESETS[args.preset]
        fk = URDFKinematics.from_urdf(args.urdf)
        print(f"[stage_dataset] Building `{args.preset}` corpus for {fk.summary()} ...")
        t0 = time.time()
        splits = build_robotics_corpus(
            fk=fk,
            train_episodes_per_regime=cfg["train_ep"],
            val_episodes_per_regime=cfg["val_ep"],
            ood_episodes=cfg["ood_ep"],
            episode_len=cfg["ep_len"],
            base_seed=args.seed,
        )
        nbytes = save_robotics_dataset(splits, dst_path)
        print(f"[stage_dataset] Saved {nbytes / (1024.0 * 1024.0):.2f} MB -> {dst_path} in {time.time() - t0:.1f}s")

    # Stage to fast local VM cache if running on Colab + Drive
    local_path = stage_file_to_local_vm(dst_path, paths.local_cache)
    ds = load_robotics_dataset(local_path)
    for split, d in ds.items():
        n_ep, T, D = d["q"].shape
        fp = d["foot_pos"]
        fc = d["foot_contacts"]
        both = (fc[:, 1:] > 0.5) & (fc[:, :-1] > 0.5)
        vel_xy = np.linalg.norm(fp[:, 1:, :, :2] - fp[:, :-1, :, :2], axis=-1) / ROBOT_DT
        skate_cms = float(vel_xy[both].mean() * 100.0) if both.any() else 0.0
        ood_pct = float(d["is_ood"].mean() * 100.0)
        print(
            f"  [{split:5s}] episodes={n_ep:3d} x T={T} ({n_ep*T:7,d} frames) | "
            f"DoF={D} | GT stance skate={skate_cms:.3f} cm/s | OOD={ood_pct:.1f}%"
        )


if __name__ == "__main__":
    main()
