<img src="assets/icon.svg" width="64" height="64" alt="">

# LatentSync (SLDC v4): Contact-Aware Joint Source-Dynamics Codec for Live 3D Articulated Motion

*"Opus/EnCodec for live 3D articulated motion"* — a drop-in, zero-dependency **Rust / C-ABI / WebAssembly** neural state-synchronization codec validated on **496,672 frames of official Ubisoft LAFAN1** and **zero-shot on 11,183 frames of official CMU MoCap**. Features a **4-tier broadcast-stateless ResFSQ binary protocol (`23 B → 7 B`)**, **learned neural foot-contact intent + closed-form analytical 2-bone leg IK** (`4×–6×` less foot-skate than classical dead-reckoning), encoder-side 1-bit OOD hybrid fallback, single-weights cross-rig generalization, **`1.62 ms` single-core AVX-512 decode for 2,048 humans**, and **`3.42 ms` 8-core decode for 10,240 simultaneous humans (`50.9M` joints/sec)**.

> Full paper-style technical write-up, mathematical derivations, ablations, and honest domain boundaries: **[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)** · Launch Motion Graphic: **[media/latentsync_promo.mp4](media/latentsync_promo.mp4)** · License: **[MIT](LICENSE)**

![LatentSync SLDC v4 6-Panel Summary](artifacts/hardening_summary.png)

## Key Scientific & Systems Contributions (SLDC v4)

1. **Resolves the Broadcast Scalability Trilemma (Fair SOTA `Delta-Entropy` Crossover):**
   - Classical `Broadcast GOP-15 Delta + Exp-Golomb` (`23.8 B`, same wire size as SLDC!) achieves `1.08 cm` at `0%` loss, then **collapses under bursty UDP loss**: `5.32 cm` (`10%`) → `19.09 cm` (`30%`, p95 `69.8 cm`) → `42.70 cm` (`50%`).
   - `Unicast 66ms-ACK Delta` loses 1-to-N broadcast scalability, inflates to `32.4–34 B` (`7.79 kbps`), and still suffers `56.1 cm/s` foot-skate.
   - **`SLDC v4` (`23 B` wire, 100% broadcast-stateless)** beats `Curvilinear-DR` (`38 B`) on MPJPE (`3.85` vs `3.95 cm`), p95 (`10.8` vs `17.4 cm`), p99 (`23.1` vs `38.1 cm`), and foot-skate (`13.9` vs `56.1 cm/s`) at **`42%` lower bitrate** — and at `50%` loss, even **`SLDC v4 @ 10 Hz` (`1.84 kbps` wire)** beats `Curv-DR @ 30 Hz` (`9.12 kbps`) (`6.22` vs `6.34 cm`) at **`5.0×` lower bitrate**.
2. **Learned Neural Foot-Contact Intent + Closed-Form 2-Bone Leg IK (Proved via Formal `A0→A4` Ablation):**
   - Predicting continuous `[c_L, c_R]` contact intent directly from the client GRU state (`pose_out = 51`, **zero extra AVX-512 GEMM tile cost!**) achieves **`91.7%` (@30 Hz) / `91.1%` (@10 Hz)** accuracy across `30%` bursty loss and drives an exact Law-of-Cosines 2-bone leg solver (`0` iterations, `0` allocs, `0.0000 mm` algebraic bone error).
   - **Ablation proof:** Post-hoc kinematic velocity heuristics (`A3`) barely reduce foot-skate under packet loss (`29.0 → 25.3 cm/s` @30 Hz; `32.9 → 31.0 cm/s` @10 Hz), whereas learned neural contact intent (`A4`) slashes foot-skate to **`13.9 cm/s` (`@30 Hz`, `4.0×` less than Curv-DR)** and **`18.3 cm/s` (`@10 Hz`, `5.3×` less than Curv-DR)** — and **`4.4×–6.1×` less** on high-dynamic sprint/combat clips!
3. **True Zero-Shot Cross-Dataset Generalization on Official CMU MoCap (`0%` Fine-Tuning):**
   - Evaluated zero-shot on **`11,183` unseen CMU Vicon frames** (boxing, jumping, dance, Subject 86 multi-action) using LAFAN1-only weights: **`3.00 cm` clean** (`4.8 cm/s` skate vs `4.2 cm/s` human GT), **`91.3%` zero-shot contact accuracy** under `30%` loss, beating `Curv-DR` on tail error (`p95 = 9.7` vs `11.1 cm`, `p99 = 20.0` vs `22.2 cm`) and cutting foot-skate **`3.8×–4.8×`** (`6.7 / 7.4` vs `25.2 / 35.3 cm/s`).
4. **End-Effector Weighted Supervision + Asymmetric Server Encoder (`0` Client Decode Overhead):**
   - `2.2×` kinematic weighting on hands/feet + expanded server encoder (`247.6K` params, `12.61 µs` encode+gating) cuts end-effector error by **`-13.8%`** (`6.30 → 5.43 cm`) while keeping the client decoder compact (`98.1K` params).
5. **Production-Verified Zero-Dependency Rust / AVX-512 / C-ABI / WebAssembly Runtime:**
   - **Single-Core `2,048` humans + Contact-IK + FK:** `1.620 ms/tick` (`10 Hz+30%`), `1.909 ms/tick` (`30 Hz+30%`), **`0` hot-path heap allocations**.
   - **Multi-Core `10,240` humans (`174,080` joints/tick) on 8 Cores:** **`3.421 ms/tick` (`0.334 µs/entity`, `50.9M` joints/sec)**.
   - **3-Way Bit-Exact Parity (with Active Contact-IK):** PyTorch ↔ Native AVX-512 **`0.000011 cm`** ↔ Standalone WASM (`114.2 KB`) **`0.000011 cm`** (`0.128 ms/tick`).
   - **1.0-Hour Live Localhost OS UDP Soak:** `108,000` ticks @ 30 Hz (`862,565` datagrams, `1.47 kbps/entity`, `0.0332 ms/tick`, `97,225` OOO/dupe/malformed rejected, **`0` NaNs**) + GCC C-ABI PASS.

## Real-WASM Interactive 3D Demo (`demo/index.html`)

Double-click **[demo/index.html](demo/index.html)** (works 100% offline via `file://` — zero server needed!):
- Runs the **actual Rust-compiled `latentsync_core.wasm` (`114.2 KB`)** + trained **`sldc_v4_prod.sldcw`** directly in your browser on **7 real MoCap streams** (5 LAFAN1 Subject 5 + 2 Official CMU Zero-Shot clips).
- Side-by-side 3D comparison (**Ground Truth Human** vs **SLDC v4 + Contact-IK** vs **36 B Curvilinear-DR**) with glowing floor foot-skid trails, live **Contact-IK ON/OFF** toggle, **Cross-Rig Morphing (`0.70×–1.40×` + Asymmetric Mech)**, **500 ms Blackout**, **OOD Ragdoll 45 B Fallback trigger**, and a **128-Avatar Live WASM MMO Crowd** mode.

## Verified Results Summary (`30%` Gilbert–Elliott Bursty Loss)

| Benchmark / Gate | Verified SLDC v4 Result |
|---|---|
| **LAFAN1 Subject 5 (`@30 Hz`, `23 B` wire / `5.52k`)** | **`3.85 cm`** MPJPE, **`10.8 cm`** p95, **`23.1 cm`** p99, **`13.9 cm/s`** skate (vs `Curv-DR` `38 B`: `3.95 cm`, p95 `17.4 cm`, p99 `38.1 cm`, skate `56.1 cm/s`; vs `GOP-15 Delta` `23.8 B`: `17.44 cm`, p95 `69.8 cm`, skate `99.7 cm/s`) |
| **LAFAN1 Subject 5 (`@10 Hz`, `23 B` wire / `1.84k`)** | **`4.96 cm`** MPJPE, **`12.7 cm`** p95, **`18.3 cm/s`** skate (beats `Curv-DR @10 Hz` `6.12 cm`, `97.5 cm/s` — **`5.3×` less skate**) |
| **Formal Ablation (`A0 → A4`)** | `A0` Stateless (`7.05 cm`, `96.2 cm/s`) → `A1` v3 (`3.89 cm`, `31.9 cm/s`) → `A2` v4 Raw (`3.74 cm`, EE `5.43 cm`, `29.0 cm/s`) → `A3` +Heuristic IK (`25.3 cm/s`) → **`A4` +Neural Contact-IK (`3.85 cm`, `13.9 cm/s`, `91.7%` Contact Acc)** |
| **Zero-Shot Official CMU (`11,183` frames, `0%` FT)** | Clean **`3.00 cm`** (`4.8 cm/s`); `30%` loss `@30 Hz`: p95 **`9.7 cm`**, skate **`6.7 cm/s`** (`3.8×` less than Curv-DR); `@10 Hz`: p95 **`11.8 cm`**, skate **`7.4 cm/s`** (`4.8×` less); Zero-Shot Contact Acc **`91.3%`** |
| **Phase 2 OOD Safety (`fallAndGetUp, dance, jumps`)** | $\tau = 5.39\text{ cm}$ → **`3.6%` ID fallback** (`23.8 B` avg), unseen OOD **p99 = `34.3 cm`** (tighter than Classical DR `36.7 cm`) |
| **Phase 4 Cross-Rig (`0.70×`–`1.45×`) & Adversarial UDP** | Single weights + Contact-IK: `0.70×` Child `2.73 cm` (`12.4 cm/s`), `1.35×` Giant `5.22 cm` (`15.8 vs 77.8 cm/s`), Mech `4.10 cm` (`12.8 vs 48.3 cm/s`), `0.0002–0.0005 mm` bone error; `650` OOO + `273` dupes rejected, `0` NaNs |
| **Phase 5 Native AVX-512 / 10K Multi-Core / WASM / UDP** | `2,048` humans in **`1.620 ms`** (1 core), **`10,240` humans in `3.421 ms` (8 cores)**, **`0` allocs**, **`0.000011 cm`** Native & WASM parity, GCC C-ABI PASS, **108,000-tick `127.0.0.1` UDP soak (`0` NaNs)** |

## Drop-In C-ABI Usage (`native/latentsync-core/include/latentsync.h`)

```c
SldcContext* ctx = sldc_context_create(weights_blob, weights_len, 2048);
sldc_set_contact_ik(ctx, 1);                // Closed-form Contact-Locked 2-Bone Leg IK (default ON)
sldc_set_rig(ctx, entity_id, &rig_params);  // Once on entity spawn (arbitrary proportions)
sldc_encode(ctx, entity_id, &frame_state, /*lod=*/0, /*fallback_thresh_m=*/0.054f, tick_seq, pkt, &pkt_len);
sldc_decode_batch(ctx, decode_inputs, entity_count, pose_outputs); // AVX-512 batched, 0 heap allocs
```

## Build, Reproduce & Export

```powershell
# 1. Open Offline Real-WASM 3D Interactive Demo (LAFAN1 + CMU Zero-Shot)
start demo/index.html

# 2. Build Native AVX-512/AVX2 DLL + Binaries + Standalone WASM + C-ABI Consumer
Push-Location native/latentsync-core
$env:RUSTFLAGS="-C target-cpu=native"; cargo build --release
Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
cargo build --release --target wasm32-unknown-unknown --lib
Pop-Location
gcc -O3 native/c_example/test_c_abi.c native/latentsync-core/target/release/latentsync_core.dll -lm -o native/c_example/test_c_abi.exe

# 3. Train SLDC v4, Evaluate (LAFAN1 + Delta-Entropy + Ablations + Zero-Shot CMU), Verify Phase 5 & Export Demo
.venv/Scripts/python.exe -u src/train_v2.py medium ood
.venv/Scripts/python.exe -u src/eval_hardening.py
.venv/Scripts/python.exe -u src/run_phase5_verify.py medium
.venv/Scripts/python.exe -u src/export_wasm_demo.py
.venv/Scripts/python.exe -u src/build_hardening_visual.py
```
