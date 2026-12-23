# Colab Session: latentsync

## Session Created: 2026-12-23 02:23:12
- Endpoint: `gpu-t4-s-usc1f2-3q972pz9ybvqi`

### Execution (2026-12-23 02:23:20)
```python
import os, subprocess; print("GPU:", subprocess.getoutput("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")); print("Drive mounted:", os.path.isdir("/content/drive/MyDrive"))

```

**Output**:
```
GPU: Tesla T4, 15360 MiB
Drive mounted: False
```

### Execution (2026-12-23 02:23:32)
```python
import os
for d in ['/content/latentsync/src', '/content/latentsync/assets/urdf']:
    os.makedirs(d, exist_ok=True)
print('Remote workspace ready.')

```

**Output**:
```
Remote workspace ready.
```

*File Operation*: `upload` on `/content/latentsync/assets/urdf/eod_quadruped_arm_19dof.urdf`

*File Operation*: `upload` on `/content/latentsync/assets/urdf/manipulator_7dof.urdf`

*File Operation*: `upload` on `/content/latentsync/src/colab_utils.py`

*File Operation*: `upload` on `/content/latentsync/src/urdf_fk.py`

*File Operation*: `upload` on `/content/latentsync/src/wire_v3.py`

*File Operation*: `upload` on `/content/latentsync/src/robotics_dataset.py`

*File Operation*: `upload` on `/content/latentsync/src/model_robotics.py`

*File Operation*: `upload` on `/content/latentsync/src/export_robotics.py`

*File Operation*: `upload` on `/content/latentsync/src/stage_dataset.py`

*File Operation*: `upload` on `/content/latentsync/src/train_robotics.py`

*File Operation*: `upload` on `/content/latentsync/src/eval_ddil_robotics.py`

*File Operation*: `upload` on `/content/latentsync/src/baselines_robotics.py`

*File Operation*: `upload` on `/content/latentsync/requirements.txt`

### Execution (2026-12-23 02:23:50)
```python
import os
root = '/content/drive/MyDrive/latentsync'
if os.path.isdir('/content/drive/MyDrive'):
    for sub in ('datasets', 'checkpoints', 'exports', 'benchmarks'):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    print('Google Drive layout verified:', root)
else:
    print('WARNING: /content/drive/MyDrive is not mounted yet! Run: colab drivemount -s latentsync')

```

**Output**:
```
WARNING: /content/drive/MyDrive is not mounted yet! Run: colab drivemount -s latentsync
```

### Execution (2026-12-23 02:49:07)
```python
import os; print("Mounted:", os.path.isdir("/content/drive/MyDrive"))

```

**Output**:
```
Mounted: False
```

### Execution (2026-12-23 02:59:07)
```python
import os; p="/content/drive/MyDrive/latentsync/datasets/eod_quadruped_arm_19dof.npz"; print("Exists:", os.path.isfile(p), os.path.getsize(p) if os.path.isfile(p) else 0)

```

**Output**:
```
Exists: True 11178549
```

*File Operation*: `upload` on `/content/latentsync/src/robotics_dataset.py`

### Execution (2026-12-23 03:47:09)
```python
import os
root = '/content/drive/MyDrive/latentsync'
for sub in ('datasets', 'checkpoints', 'exports', 'benchmarks'):
    p = os.path.join(root, sub)
    if os.path.isdir(p):
        print(f'=== {sub} ===')
        for fn in sorted(os.listdir(p)):
            fp = os.path.join(p, fn)
            print(f'  {fn:48s} {os.path.getsize(fp)/1024.0:8.1f} KB')

```

**Output**:
```
=== datasets ===
  eod_quadruped_arm_19dof.npz                       10916.6 KB
=== checkpoints ===
  latentsync_v5_eod19_best.pt                        1384.5 KB
  latentsync_v5_eod19_latest.pt                      1384.9 KB
=== exports ===
  latentsync_v5_eod19_compact_fp16.sldcw              221.8 KB
=== benchmarks ===
  latentsync_v5_eod19_summary.csv                       0.3 KB
  latentsync_v5_eod19_train.jsonl                      38.8 KB
```

*File Operation*: `upload` on `/content/latentsync/src/export_robotics.py`

### Execution (2026-12-23 03:48:20)
```python
import subprocess, sys
root = '/content/drive/MyDrive/latentsync'
ckpt = f'{root}/checkpoints/latentsync_v5_eod19_best.pt'
for script, extra in [
    ('/content/latentsync/src/eval_ddil_robotics.py', ['--ckpt', ckpt, '--drive-root', root, '--tag', 'latentsync_v5_eod19']),
    ('/content/latentsync/src/baselines_robotics.py', ['--ckpt', ckpt, '--drive-root', root, '--tag', 'latentsync_v5_eod19', '--stateless-epochs', '30']),
]:
    print(f'\n>>> RUNNING {script} <<<', flush=True)
    p = subprocess.Popen([sys.executable, '-u', script, *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='', flush=True)
    rc = p.wait()
    assert rc == 0, f'{script} failed with {rc}'

```

**Output**:
```

>>> RUNNING /content/latentsync/src/eval_ddil_robotics.py <<<
```

**Output**:
```

```

**Output**:
```
=== PHASE 3: DDIL BURSTY LOSS, JITTER & MATRYOSHKA LOD SWEEP ===
```

**Output**:
```
  clean_0pct                 | 12B         (2.88k) | EE= 1.54cm (p95= 4.12) | Link=1.83cm | Skate= 16.7cm/s | Unc2s=95.1%
```

**Output**:
```
  clean_0pct                 | 8B          (1.92k) | EE= 2.00cm (p95= 4.86) | Link=2.28cm | Skate= 31.4cm/s | Unc2s=96.3%
```

**Output**:
```
  clean_0pct                 | 5B          (1.20k) | EE= 6.58cm (p95=11.76) | Link=6.74cm | Skate= 64.9cm/s | Unc2s=99.2%
```

**Output**:
```
  clean_0pct                 | Dyn-12/8/5B (2.16k) | EE= 2.68cm (p95= 7.88) | Link=3.01cm | Skate= 31.8cm/s | Unc2s=96.6%
```

**Output**:
```
  ge_10pct_burst             | 12B         (2.88k) | EE= 1.65cm (p95= 4.36) | Link=1.92cm | Skate= 17.1cm/s | Unc2s=95.1%
```

**Output**:
```
  ge_10pct_burst             | 8B          (1.92k) | EE= 2.12cm (p95= 5.10) | Link=2.36cm | Skate= 30.4cm/s | Unc2s=96.5%
```

**Output**:
```
  ge_10pct_burst             | 5B          (1.20k) | EE= 6.68cm (p95=12.01) | Link=6.84cm | Skate= 62.3cm/s | Unc2s=99.1%
```

**Output**:
```
  ge_10pct_burst             | Dyn-12/8/5B (2.16k) | EE= 2.81cm (p95= 8.11) | Link=3.11cm | Skate= 31.2cm/s | Unc2s=96.6%
```

**Output**:
```
  ge_30pct_burst             | 12B         (2.88k) | EE= 2.56cm (p95= 6.67) | Link=2.61cm | Skate= 18.6cm/s | Unc2s=95.3%
```

**Output**:
```
  ge_30pct_burst             | 8B          (1.92k) | EE= 3.09cm (p95= 7.70) | Link=3.07cm | Skate= 28.5cm/s | Unc2s=96.0%
```

**Output**:
```
  ge_30pct_burst             | 5B          (1.20k) | EE= 7.89cm (p95=14.62) | Link=7.74cm | Skate= 56.6cm/s | Unc2s=98.2%
```

**Output**:
```
  ge_30pct_burst             | Dyn-12/8/5B (2.16k) | EE= 3.78cm (p95=10.30) | Link=3.86cm | Skate= 30.0cm/s | Unc2s=96.4%
```

**Output**:
```
  ge_50pct_burst             | 12B         (2.88k) | EE= 3.45cm (p95=10.30) | Link=3.15cm | Skate= 20.5cm/s | Unc2s=95.6%
```

**Output**:
```
  ge_50pct_burst             | 8B          (1.92k) | EE= 4.09cm (p95=11.66) | Link=3.66cm | Skate= 26.8cm/s | Unc2s=95.8%
```

**Output**:
```
  ge_50pct_burst             | 5B          (1.20k) | EE= 8.82cm (p95=18.24) | Link=8.44cm | Skate= 50.0cm/s | Unc2s=98.4%
```

**Output**:
```
  ge_50pct_burst             | Dyn-12/8/5B (2.16k) | EE= 4.73cm (p95=13.28) | Link=4.45cm | Skate= 29.0cm/s | Unc2s=96.4%
```

**Output**:
```
  ge_30pct_jitter_100_500ms  | 12B         (2.88k) | EE= 2.77cm (p95= 7.10) | Link=2.68cm | Skate= 21.0cm/s | Unc2s=97.5%
```

**Output**:
```
  ge_30pct_jitter_100_500ms  | 8B          (1.92k) | EE= 3.24cm (p95= 8.28) | Link=3.10cm | Skate= 23.5cm/s | Unc2s=97.9%
```

**Output**:
```
  ge_30pct_jitter_100_500ms  | 5B          (1.20k) | EE= 7.66cm (p95=14.78) | Link=7.53cm | Skate= 47.9cm/s | Unc2s=99.5%
```

**Output**:
```
  ge_30pct_jitter_100_500ms  | Dyn-12/8/5B (2.16k) | EE= 3.91cm (p95=10.21) | Link=3.82cm | Skate= 27.4cm/s | Unc2s=98.5%
```

**Output**:
```

```

**Output**:
```
=== PHASE 3: BLACKOUT DRIFT & IMPULSE/JUKE CONVERGENCE ===
```

**Output**:
```
  blackout_500ms: {'blackout_ms': 500.0, 'ee_drift_mean_cm': 6.99, 'ee_drift_peak_cm': 17.14, 'blackout_foot_skate_cms': 9.67, 'unc_pre_cm': 1.49, 'unc_peak_cm': 12.33, 'unc_snap_cm': 7.09, 'unc_monotonic_pct': 100.0, 'ttc_under_5cm_ms': 47.8, 'ttc_under_8cm_ms': 20.0}
```

**Output**:
```
  blackout_1000ms: {'blackout_ms': 1000.0, 'ee_drift_mean_cm': 19.77, 'ee_drift_peak_cm': 45.81, 'blackout_foot_skate_cms': 14.56, 'unc_pre_cm': 1.49, 'unc_peak_cm': 29.14, 'unc_snap_cm': 14.97, 'unc_monotonic_pct': 100.0, 'ttc_under_5cm_ms': 72.2, 'ttc_under_8cm_ms': 42.2}
```

**Output**:
```
  juke_impulse_recovery: {'num_juke_episodes': 6, 'peak_err_during_juke_drop_cm': 30.57, 'post_recovery_mean_cm': 3.41, 'ttc_under_5cm_ms': 77.8, 'ttc_under_8cm_ms': 38.9}
```

**Output**:
```

```

**Output**:
```
=== PHASE 2: OOD COLLISION/ROLLOVER FALLBACK SAFETY ===
```

**Output**:
```
  {'ood_tpr_pct': 100.0, 'id_fpr_pct': 61.4, 'ood_ee_p95_no_fallback_cm': 109.02, 'ood_ee_p95_with_fallback_cm': 96.24, 'ood_ee_mean_no_fallback_cm': 62.6, 'ood_ee_mean_with_fallback_cm': 19.08, 'avg_wire_bytes_with_ood_fb': 31.23, 'ood_latent_dist_mean': 1.38, 'id_latent_dist_mean': 1.28}
```

**Output**:
```

```

**Output**:
```
[eval_ddil] Archived reports -> /content/drive/MyDrive/latentsync/benchmarks/latentsync_v5_eod19_ddil_report.json & /content/drive/MyDrive/latentsync/benchmarks/latentsync_v5_eod19_ddil_sweep.csv
```

**Output**:
```

>>> RUNNING /content/latentsync/src/baselines_robotics.py <<<
```

**Output**:
```
[baselines] Training matched-bitrate Stateless FSQ ablation (30 epochs)...
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```
set_mempolicy: Operation not permitted
```

**Output**:
```

```

**Output**:
```
=== PHASE 4: HEAD-TO-HEAD BASELINES & ABLATION (30% BURSTY LOSS) ===
```

**Output**:
```
Method                                         | B/pkt |  kbps |  EE(cm) |    p95 |   Link |   Skate
```

**Output**:
```
----------------------------------------------------------------------------------------------------
```

**Output**:
```
Baseline A1: Delta+Zstd (GOP-30)               |  13.9 |  3.34 |   32.16 | 123.60 |  29.73 |    33.5
```

**Output**:
```
Baseline A2: Raw Snapshot + Curv-DR (37B)      |  37.0 |  8.88 |    1.13 |   4.37 |   1.49 |    20.4
```

**Output**:
```
Ablation: Stateless FSQ 12B (No Kalman)        |  12.0 |  2.88 |    7.72 |  18.09 |   7.08 |    54.1
```

**Output**:
```
Ablation: Stateless FSQ 8B (No Kalman)         |   8.0 |  1.92 |    7.59 |  17.26 |   7.22 |    53.7
```

**Output**:
```
Ablation: Stateless FSQ 5B (No Kalman)         |   5.0 |  1.20 |    8.06 |  19.87 |   7.37 |    53.6
```

**Output**:
```
LatentSync v5 Neural Kalman 12B                |  12.0 |  2.88 |    2.56 |   6.67 |   2.61 |    18.6
```

**Output**:
```
LatentSync v5 Neural Kalman 8B                 |   8.0 |  1.92 |    3.09 |   7.70 |   3.07 |    28.5
```

**Output**:
```
LatentSync v5 Neural Kalman 5B                 |   5.0 |  1.20 |    7.89 |  14.62 |   7.74 |    56.6
```

**Output**:
```

```

**Output**:
```
=== BASELINE B: H.265 / x265 ULTRA-LOW-BITRATE VIDEO ===
```

**Output**:
```
{
```

**Output**:
```
  "h265_3kbps": {
```

**Output**:
```
    "target_kbps": 3.0,
```

**Output**:
```
    "realized_kbps": 14.4,
```

**Output**:
```
    "file_bytes": 10803,
```

**Output**:
```
    "psnr_db": 20.95,
```

**Output**:
```
    "depth_3d_available": false,
```

**Output**:
```
    "artifact_mp4": "/content/drive/MyDrive/latentsync/benchmarks/baseline_h265_3kbps.mp4"
```

**Output**:
```
  },
```

**Output**:
```
  "h265_6kbps": {
```

**Output**:
```
    "target_kbps": 6.0,
```

**Output**:
```
    "realized_kbps": 14.37,
```

**Output**:
```
    "file_bytes": 10781,
```

**Output**:
```
    "psnr_db": 20.9,
```

**Output**:
```
    "depth_3d_available": false,
```

**Output**:
```
    "artifact_mp4": "/content/drive/MyDrive/latentsync/benchmarks/baseline_h265_6kbps.mp4"
```

**Output**:
```
  }
```

**Output**:
```
}
```

**Output**:
```

```

**Output**:
```
[baselines] Archived results -> /content/drive/MyDrive/latentsync/benchmarks/latentsync_v5_eod19_baselines_ablation.csv & /content/drive/MyDrive/latentsync/benchmarks/latentsync_v5_eod19_baselines_ablation.json
```

