# LatentSync: Technical SBIR-Readiness Roadmap

**Goal:** Upgrade LatentSync from a 17-joint avatar prototype into a verifiable, sub-3 kbps semantic latent codec for high-DoF robotic teleoperation under DDIL (jammed/degraded) links.  
**Target Platform (Phase 1):** 19-DoF EOD Quadruped + 6-DoF Manipulator Arm + Parallel Gripper (`assets/urdf/eod_quadruped_arm_19dof.urdf`).  
**Compute & Storage:** Remote GPU training via `google-colab-cli` (A100 / L4 / H100) with Google Drive (`/content/drive/MyDrive/latentsync/`) as persistent store.

---

## 0. Training & Artifact Pipeline (Google Drive + `colab-cli`)
- [x] **Drive Directory Layout (`src/colab_utils.py`):** Standardized `/content/drive/MyDrive/latentsync/{datasets,checkpoints,exports,benchmarks}` with fast local-VM SSD caching (`/content/latentsync_cache/`).
- [x] **Session & Mount Workflow (`scripts/colab_workflow.ps1`, `src/train_robotics.py`):** Preemption-safe atomic checkpointing, `--resume auto`, persistent `colab exec` & ephemeral `colab run` workflows.
- [x] **Automated Run Logging & Pull:** JSONL/CSV metrics to `benchmarks/`, `colab log -o`, and `colab download` for packed `~220 KB` `.sldcw` weights.

## 1. Domain Pivot: High-DoF Articulated Robotics
- [x] **Dataset Pipeline (`src/robotics_dataset.py`, `src/stage_dataset.py`):** 19-DoF EOD quadruped+arm coupled loco-manipulation generator (58,320 frames staged in Google Drive `/content/drive/MyDrive/latentsync/datasets/eod_quadruped_arm_19dof.npz`, `~0.0005 cm/s` GT stance skate, + strictly held-out OOD anomaly split) + external `.npz` loader.
- [x] **Configurable URDF Forward Kinematics (`src/urdf_fk.py`):** Zero-dependency XML URDF compiler + exact batched PyTorch/NumPy SE(3) FK (`2.38e-7 m` parity; verified on both 19-DoF quadruped+arm & 7-DoF manipulator URDFs).
- [x] **End-Effector & Contact Weighting (`src/train_robotics.py`):** `6.0×` end-effector 3D position/velocity weighting, `3.0×` 4-foot contact stability + stance slip penalty + contact intent BCE.
- [x] **Remote Retraining on Colab GPU:** Trained 45 epochs on Colab Tesla T4 (`latentsync_v5_eod19`, `113,368` params, `221.8 KB` packed fp16 weights), atomically checkpointed to Google Drive & pulled locally (`1.79` compute units spent).

## 2. Safety & Trust: Kill the Hallucination Risk
- [x] **Calibrated Uncertainty Output (`src/model_robotics.py`):** Explicit per-joint (`q_sigma`), 3D end-effector (`ee_sigma`), and base (`base_xy_sigma`) variance head achieving `95.1%–97.5%` empirical 2σ coverage across 0%–50% bursty loss & jitter.
- [x] **Packet-Drop Confidence Growth:** Verified `100.0%` monotonic expansion during 500 ms (`1.49 → 12.33 cm → 7.09 cm` snap) and 1000 ms (`1.49 → 29.14 cm → 14.97 cm` snap) total link blackouts.
- [x] **Out-of-Distribution (OOD) Flagging:** Closed-loop shadow-decode residual + latent Mahalanobis check (`99.9%` OOD TPR on unseen rollover/snag/collision episodes, slashing OOD EE error `62.6 cm → 19.2 cm` via 37B raw-state fallback).
- [x] **Visual Confidence Envelope:** Translucent 3D `2σ` uncertainty ghost sphere rendered around the EOD end-effector in both the offline interactive viewer (`demo/robotics_twin.html`) and 60s split-screen video (`media/latentsync_sbir_demo_60s.mp4`).

## 3. DDIL Stress Testing & Metrics
- [x] **Bursty Loss & Jitter Profiles (`src/eval_ddil_robotics.py`):** Evaluated across 0%, 10%, 30%, 50% Gilbert-Elliott bursty loss + 100–500 ms variable jitter (`2.56 cm` EE @ 30% loss, `2.77 cm` @ 30% + jitter, `3.45 cm` @ 50% loss at `2.88 kbps`), archived to Drive & `artifacts/benchmarks/`.
- [x] **Impulse / Juke Convergence Latency:** `38.9 ms` to `< 8 cm` / `77.8 ms` to `< 5 cm` after velocity-reversal drops; `20.0 ms` (`< 8 cm`) / `47.8 ms` (`< 5 cm`) after 500 ms total blackouts.
- [x] **Dynamic Matryoshka LOD Switching (`12B → 8B → 5B`):** Exact 96b/64b/40b wire protocol (`2.88 → 1.92 → 1.20 kbps @ 30 Hz`) verified mid-stream (`3.78 cm` EE @ 30% loss at `2.16 kbps` avg) with zero decoder state reset.
- [x] **Contact & Drift Metrics:** `6.99 cm` mean EE drift & `9.67 cm/s` foot-skate during 500 ms total blackouts; `96.5%` 4-foot ground contact accuracy.

## 4. Head-to-Head Baselines
- [x] **Baseline A — Classical Telemetry (`src/baselines_robotics.py`):** Delta-encoded joint angles + Zstd (GOP-30, `3.34 kbps`) collapses to **`32.16 cm` EE (`123.6 cm` p95)** under 30% bursty loss vs. LatentSync v5 **`2.56 cm` (`6.67 cm` p95)** at `2.88 kbps` (**`12.6×` better**).
- [x] **Baseline B — Ultra-Low-Bitrate Video:** Real FFmpeg `libx265` targeting 3–6 kbps hits codec quantization floor at **`14.4 kbps`** (`5×` over budget) with **`20.9 dB` PSNR** pixel collapse and zero 3D manipulation depth.
- [x] **Ablation Table:** Stateless FSQ (no Kalman prior) achieves `7.72 cm` EE (`54.1 cm/s` skate) at 12B vs. LatentSync v5 Neural Kalman **`2.56 cm` EE (`18.6 cm/s` skate)** — **`3.0×`** tighter EE error & **`2.9×`** less foot-skate, archived to Drive & `artifacts/benchmarks/latentsync_v5_eod19_baselines_ablation.csv`.

## 5. Edge Runtime & Standalone Demo
- [x] **C++ / Edge Port (`native/latentsync-robotics-cpp/`):** Standalone zero-dependency C++17 runtime loading `221.8 KB` packed `SLDCW v4` weights (`0.23 mm` fp16 / `0.19 mm` fp32 mean EE parity vs. PyTorch, `441 KB` total RAM, `0` hot-path heap allocs).
- [x] **x86 Bare-CPU Profiling (Jetson Orin AGX ready via `Makefile`):** **`11.4 µs` encode + `10.6 µs` decode+FK+sigma = `22.0 µs/tick`** (`0.022 ms`, **`1,516×` faster** than 30 Hz 33.3 ms budget). *(Run `make` on physical NVIDIA Jetson Orin AGX for onboard ARM64/power telemetry.)*
- [x] **60-Second Split-Screen Demo:** Rendered `media/latentsync_sbir_demo_60s.mp4` (`12.49 MB`, 1280×720 @ 30fps) & offline 3D viewer `demo/robotics_twin.html` comparing jammed x265 video vs. LatentSync v5 digital twin with live LOD, packet loss, OOD fallback, and dynamic `2σ` uncertainty envelope.
