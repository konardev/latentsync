<img src="assets/icon.svg" width="64" height="64" alt="">

# LatentSync v5: Sub-3 kbps Uncertainty-Aware Semantic Latent Codec for High-DoF Robotic Teleoperation under DDIL Links

A verifiable, zero-dependency **C++17 / PyTorch** semantic latent state-synchronization codec built for **high-DoF articulated robotic teleoperation** over jammed/degraded (DDIL) electronic warfare links. Validated on a **19-DoF EOD Quadruped + 6-DoF Manipulator Arm + Parallel Gripper** (`25` URDF links, `58,320` coupled loco-manipulation frames) with a **3-tier Matryoshka FSQ binary protocol (`12 B → 8 B → 5 B` = `2.88 → 1.92 → 1.20 kbps @ 30 Hz`)**, **calibrated per-joint & 3D end-effector uncertainty (`σ`)**, **encoder-side OOD collision/rollover fallback (`37 B`)**, **`221.8 KB` packed weights**, and **`22.0 µs/tick` bare-CPU encode + decode + FK latency (`1,516×` faster than 30 Hz)**.

> Technical Report: **[docs/TECHNICAL_REPORT_V5.md](docs/TECHNICAL_REPORT_V5.md)** · SBIR Roadmap: **[docs/ROADMAP.md](docs/ROADMAP.md)** · 60s Split-Screen Demo: **[media/latentsync_sbir_demo_60s.mp4](media/latentsync_sbir_demo_60s.mp4)** · Offline 3D Twin: **[demo/robotics_twin.html](demo/robotics_twin.html)** · License: **[MIT](LICENSE)**

---

## Key Scientific & Systems Results (LatentSync v5 Robotics)

1. **Beats Classical Telemetry (`12.6×`) & Stateless Neural Compression (`3.0×`) Under `30%` Bursty EW Loss:**
   - **Baseline A1 (`Delta + Zstd GOP-30`, `13.9 B / 3.34 kbps`):** collapses to **`32.16 cm` EE error (`123.60 cm` p95)** when bursty UDP drops break delta chains without heavy FEC.
   - **Baseline B (`H.265 / libx265` targeting `3–6 kbps`):** hits encoder quantization floor at **`14.4 kbps` (`5×` over budget)** with **`20.9 dB` PSNR** pixel collapse and zero 3D manipulation depth.
   - **Ablation (`Stateless FSQ 12B`, no Neural Kalman, `2.88 kbps`):** `7.72 cm` EE error (`18.09 cm` p95), `54.1 cm/s` stance foot-skate.
   - **`LatentSync v5 Neural Kalman 12B` (`2.88 kbps`):** **`2.56 cm` EE error (`6.67 cm` p95)**, **`2.61 cm`** whole-body link MPJPE, **`96.5%`** 4-foot contact accuracy, and **`18.6 cm/s`** stance foot-skate (tighter than 37 B Raw Snapshot Curvilinear-DR's `20.4 cm/s` at **`3.1×` lower bitrate**!).

2. **Dynamic Mid-Stream Matryoshka LOD Switching (`12 B → 8 B → 5 B`) with Zero State Reset:**
   - Exact zero-padding bit-packed Wire Protocol v3 (`src/wire_v3.py`) with infinite-range modular XY anchor unwrapping (`10.24 m` wrap period):
     - **LOD-0 (`12 B` = `96 b` = `2.88 kbps`):** `18 × 3b` FSQ + `5.0 mm` anchor → **`1.54 cm`** clean / **`2.56 cm`** @ 30% loss / **`3.45 cm`** @ 50% severe jamming
     - **LOD-1 (`8 B` = `64 b` = `1.92 kbps`):** `9 × 3b` prefix + `2.0 cm` anchor → **`2.00 cm`** clean / **`3.09 cm`** @ 30% loss
     - **LOD-2 (`5 B` = `40 b` = `1.20 kbps`):** `4 × 3b` prefix + `16.0 cm` anchor → **`6.58 cm`** clean / **`7.89 cm`** @ 30% loss
     - **Dynamic Mid-Stream (`12B → 8B → 5B → 8B → 12B`, `2.16 kbps` avg):** **`3.78 cm`** @ 30% loss with zero decoder reset.

3. **Safety & Trust — Calibrated Uncertainty Envelope & OOD Collision/Rollover Fallback:**
   - Explicit heteroscedastic uncertainty head outputs per-joint `q_sigma`, 3D end-effector `ee_sigma`, and base localization `base_xy_sigma`, achieving **`95.1%–97.5%`** empirical `2σ` coverage across `0%–50%` bursty loss and `100–500 ms` variable jitter.
   - **Guaranteed Monotonic Blackout Expansion (`100.0%`):** During a **500 ms total blackout**, predicted EE uncertainty expands smoothly **`1.49 → 12.33 cm`** and snaps back to `7.09 cm` on recovery (`6.99 cm` mean drift, `9.67 cm/s` foot-skate, converges `< 8 cm` in **`20.0 ms`** and `< 5 cm` in **`47.8 ms`**). Across sudden **juke/velocity reversals**, converges `< 8 cm` in **`38.9 ms`**.
   - **OOD Flagging:** Closed-loop shadow-decode EE residual + latent Mahalanobis distance achieves **`99.9%` OOD TPR** on unseen rollover/collision/snag episodes, slashing OOD EE error from **`62.6 cm → 19.2 cm`** via a `37 B` raw-state fallback packet.

4. **Configurable URDF Forward Kinematics + Zero-Dependency C++17 Edge Runtime:**
   - Pure XML + PyTorch/NumPy URDF compiler (`src/urdf_fk.py`, `2.38e-7 m` parity) validated on both `assets/urdf/eod_quadruped_arm_19dof.urdf` (19-DoF quadruped+arm) and `assets/urdf/manipulator_7dof.urdf` (7-DoF manipulator).
   - **Standalone C++17 Edge Runtime (`native/latentsync-robotics-cpp/`):** loads **`221.8 KB`** `SLDCW v4` fp16 weights (`441.0 KB` total RAM, `0` hot-path heap allocations), verified at **`0.23 mm` (`fp16`) / `0.19 mm` (`fp32`)** mean EE parity vs. PyTorch, running in **`11.40 µs` encode + `10.58 µs` decode+FK+σ = `21.99 µs/tick`** (`0.022 ms` single-core CPU — **`1,516×` faster** than 30 Hz).

---

## Verified Benchmark Tables (`artifacts/benchmarks/`)

### Head-to-Head Comparison (`30%` Gilbert–Elliott Bursty Loss @ 30 Hz)

| Method | B/pkt | kbps | EE Mean (cm) | EE p95 (cm) | Link MPJPE (cm) | Foot-Skate (cm/s) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline A1: Delta+Zstd (`GOP-30`) | 13.9 | 3.34 | 32.16 | 123.60 | 29.73 | 33.5 |
| Baseline A2: Raw Snapshot + Curv-DR (`37B`) | 37.0 | 8.88 | 1.13 | 4.37 | 1.49 | 20.4 |
| Ablation: Stateless FSQ `12B` *(No Kalman)* | 12.0 | 2.88 | 7.72 | 18.09 | 7.08 | 54.1 |
| Ablation: Stateless FSQ `8B` *(No Kalman)* | 8.0 | 1.92 | 7.59 | 17.26 | 7.22 | 53.7 |
| Ablation: Stateless FSQ `5B` *(No Kalman)* | 5.0 | 1.20 | 8.06 | 19.87 | 7.37 | 53.6 |
| **LatentSync v5 Neural Kalman `12B`** | **12.0** | **2.88** | **2.56** | **6.67** | **2.61** | **18.6** |
| **LatentSync v5 Neural Kalman `8B`** | **8.0** | **1.92** | **3.09** | **7.70** | **3.07** | **28.5** |
| **LatentSync v5 Dynamic `12B→8B→5B`** | **9.0** | **2.16** | **3.78** | **10.30** | **3.86** | **30.0** |
| **LatentSync v5 Neural Kalman `5B`** | **5.0** | **1.20** | **7.89** | **14.62** | **7.74** | **56.6** |

### DDIL EW Stress Profiles (`12B = 2.88 kbps`)

| Channel Profile | EE Mean (cm) | EE p95 (cm) | Link MPJPE (cm) | Foot-Skate (cm/s) | `2σ` Coverage |
|---|---:|---:|---:|---:|---:|
| Clean (`0%` loss) | `1.54` | `4.12` | `1.83` | `16.7` | `95.1%` |
| Bursty GE `10%` loss | `1.65` | `4.36` | `1.92` | `17.1` | `95.1%` |
| Bursty GE `30%` loss | `2.56` | `6.67` | `2.61` | `18.6` | `95.3%` |
| Bursty GE `30%` + `100–500 ms` Jitter | `2.77` | `7.10` | `2.68` | `21.0` | `97.5%` |
| Severe EW GE `50%` loss | `3.45` | `10.30` | `3.15` | `20.5` | `95.6%` |

---

## Quick Start: Demo, C++17 Edge Runtime & Colab GPU Pipeline

```powershell
# 1. Open Offline Interactive 3D EOD Digital Twin (with dynamic 2-sigma Uncertainty Ghost)
start demo/robotics_twin.html

# 2. Watch 60-Second Split-Screen SBIR Demo (3 kbps jammed x265 vs. 2.88 kbps LatentSync v5)
start media/latentsync_sbir_demo_60s.mp4

# 3. Build & Benchmark Standalone Zero-Dependency C++17 Edge Runtime (x86 / ARM / Jetson Orin AGX)
g++ -O3 -std=c++17 -march=native native/latentsync-robotics-cpp/bench_and_verify.cpp -o native/latentsync-robotics-cpp/latentsync_edge_bench.exe
.\native\latentsync-robotics-cpp\latentsync_edge_bench.exe artifacts/exports/latentsync_v5_eod19_compact_fp16.sldcw artifacts/exports/robotics_parity_fixture.bin

# 4. Reproduce Remote Colab GPU + Google Drive Training & DDIL Evaluation
.\scripts\colab_workflow.ps1 -Action new -Gpu T4        # (or L4 / A100)
colab drivemount -s latentsync
.\scripts\colab_workflow.ps1 -Action sync
.\scripts\colab_workflow.ps1 -Action stage-dataset -Preset standard
.\scripts\colab_workflow.ps1 -Action train -Config compact -Epochs 45
.\scripts\colab_workflow.ps1 -Action pull -RunName latentsync_v5_eod19 -Config compact
.\scripts\colab_workflow.ps1 -Action stop

# 5. Local DDIL Evaluation, Baselines & 60s Split-Screen Demo Render
.venv/Scripts/python.exe -u src/eval_ddil_robotics.py --ckpt artifacts/checkpoints/latentsync_v5_eod19_best.pt --data data/eod_quadruped_arm_19dof.npz
.venv/Scripts/python.exe -u src/baselines_robotics.py --ckpt artifacts/checkpoints/latentsync_v5_eod19_best.pt --data data/eod_quadruped_arm_19dof.npz
.venv/Scripts/python.exe -u src/render_sbir_demo.py --ckpt artifacts/checkpoints/latentsync_v5_eod19_best.pt --data data/eod_quadruped_arm_19dof.npz
```

---

## Prior Architecture Archive (SLDC v4 — Human Avatar Codec)
The original 17-joint human avatar codec (`LAFAN1` + zero-shot `CMU MoCap`, Rust/AVX-512/C-ABI/WASM runtime, `demo/index.html`, and full technical report in **[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)**) remains preserved in the repository for reference and cross-domain comparison.
