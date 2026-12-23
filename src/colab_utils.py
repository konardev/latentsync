"""
Phase 0: Standardized Google Colab CLI + Google Drive Persistence Utilities.

Drive Directory Layout:
  /content/drive/MyDrive/latentsync/
    ├── datasets/      (preprocessed high-DoF robotics trajectories)
    ├── checkpoints/   (PyTorch checkpoints + resumable optimizer/scheduler state)
    ├── exports/       (packed ~220 KB .sldcw weights & ONNX/C++ artifacts)
    └── benchmarks/    (CSV/JSONL metrics, plots, and `colab log` outputs)

Features:
  - Seamless fallback to local workspace paths when running outside Colab
  - Fast local-VM dataset staging (`/content/datasets/`) from Drive at job start
  - Preemption-safe atomic checkpoint saving (write `.tmp` -> `os.replace`)
  - Auto-resume from latest Drive checkpoint
  - Structured JSONL run metric logging
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/latentsync"
LOCAL_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def is_colab_env() -> bool:
    return os.path.isdir("/content") and (
        "COLAB_RELEASE_TAG" in os.environ
        or "COLAB_GPU" in os.environ
        or os.path.isdir("/content/drive")
    )


def is_drive_mounted(drive_root: str = DEFAULT_DRIVE_ROOT) -> bool:
    drive_base = os.path.dirname(drive_root.rstrip("/"))
    return os.path.isdir("/content/drive/MyDrive") or os.path.isdir(drive_base)


@dataclass
class RunPaths:
    root: str
    datasets: str
    checkpoints: str
    exports: str
    benchmarks: str
    local_cache: str
    using_drive: bool


def resolve_run_paths(drive_root: Optional[str] = None) -> RunPaths:
    """
    Resolve standardized LatentSync persistence directories.
    Uses Google Drive if mounted (or explicitly specified and accessible),
    otherwise falls back cleanly to local repository folders.
    """
    if drive_root is None:
        drive_root = os.environ.get("LATENTSYNC_DRIVE_ROOT", DEFAULT_DRIVE_ROOT)

    if is_drive_mounted(drive_root):
        root = drive_root
        paths = RunPaths(
            root=root,
            datasets=os.path.join(root, "datasets"),
            checkpoints=os.path.join(root, "checkpoints"),
            exports=os.path.join(root, "exports"),
            benchmarks=os.path.join(root, "benchmarks"),
            local_cache="/content/latentsync_cache",
            using_drive=True,
        )
    else:
        root = LOCAL_REPO_ROOT
        paths = RunPaths(
            root=root,
            datasets=os.path.join(root, "data"),
            checkpoints=os.path.join(root, "artifacts", "checkpoints"),
            exports=os.path.join(root, "artifacts", "exports"),
            benchmarks=os.path.join(root, "artifacts", "benchmarks"),
            local_cache=os.path.join(root, "data"),
            using_drive=False,
        )

    for d in (paths.datasets, paths.checkpoints, paths.exports, paths.benchmarks, paths.local_cache):
        os.makedirs(d, exist_ok=True)
    return paths


def stage_file_to_local_vm(src_path: str, local_cache_dir: str) -> str:
    """
    Copy a dataset from Google Drive to fast local VM SSD (`/content/latentsync_cache/`)
    at job start so training I/O isn't throttled by Drive FUSE latency.
    No-op if already local or identical size.
    """
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Dataset not found: {src_path}")
    abs_src = os.path.abspath(src_path)
    abs_cache = os.path.abspath(local_cache_dir)
    if os.path.dirname(abs_src) == abs_cache:
        return abs_src

    os.makedirs(abs_cache, exist_ok=True)
    dst = os.path.join(abs_cache, os.path.basename(abs_src))
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(abs_src):
        return dst

    t0 = time.time()
    shutil.copy2(abs_src, dst)
    mb = os.path.getsize(dst) / (1024.0 * 1024.0)
    print(f"[stage] Copied {mb:.1f} MB -> {dst} in {time.time() - t0:.2f}s")
    return dst


def atomic_torch_save(payload: Dict[str, Any], path: str) -> None:
    """Preemption-safe atomic checkpoint write (prevents half-written files on Colab VM kill)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def find_latest_checkpoint(checkpoint_dir: str, run_name: str) -> Optional[str]:
    """Return latest resumable checkpoint for `run_name` (prefers `*_latest.pt`)."""
    latest = os.path.join(checkpoint_dir, f"{run_name}_latest.pt")
    if os.path.isfile(latest):
        return latest
    best = os.path.join(checkpoint_dir, f"{run_name}_best.pt")
    if os.path.isfile(best):
        return best
    return None


class JSONLRunLogger:
    """Append-only structured metric logger (preemption-safe flush on every epoch)."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    def log(self, record: Dict[str, Any]) -> None:
        entry = {"ts": time.time(), **record}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
            f.flush()
