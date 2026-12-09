//! Single-Core Native SIMD Benchmark & Zero-Heap-Allocation Proof for LatentSync SLDC v2.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use latentsync_core::codec::{
    SldcDecodeInput, SldcEngine, SldcFrameState, SldcPoseOutput, SldcRigParams,
};
use latentsync_core::wire::NUM_BONES;

struct CountingAlloc;
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let weights_path = args.get(1).map(|s| s.as_str()).unwrap_or("../../artifacts/sldc_v2_prod.sldcw");
    let blob = std::fs::read(weights_path).expect("Failed to read .sldcw weights blob");

    let max_n = 2048usize;
    let mut engine = SldcEngine::from_weights_bytes(&blob, max_n).expect("Invalid SLDCW weights");
    let d = engine.weights.dims;
    println!(
        "Loaded SLDCW v2 ({:.1} KB): H={}, Z_base={}, Z_res={}, enc=({},{}), res=({},{}), pose_mid={}x2, assim_mid={}",
        blob.len() as f64 / 1024.0,
        d.hidden_dim, d.z_base, d.z_res, d.enc_h1, d.enc_h2, d.res_h1, d.res_h2, d.pose_mid, d.assim_mid
    );
    #[cfg(target_arch = "x86_64")]
    println!(
        "CPU SIMD: avx512f={}, avx2={}, fma={}",
        std::arch::is_x86_feature_detected!("avx512f"),
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("fma")
    );

    // Prepare realistic frame state & pre-encoded packets for 2,048 entities
    let mut dirs = [0.0f32; NUM_BONES * 3];
    for b in 0..NUM_BONES {
        dirs[b * 3 + 1] = if b < 4 { 1.0 } else { -1.0 };
    }
    let state = SldcFrameState {
        root_x: 1.5, root_z: -2.0, root_y: 0.90, root_yaw: 0.4,
        v_fwd: 3.2, v_lat: 0.1, v_yaw: 0.5,
        bone_dirs: dirs,
    };

    let mut pkt_pool = vec![[0u8; 64]; max_n];
    let mut pkt_lens = vec![0usize; max_n];
    for i in 0..max_n {
        engine.set_rig(i, SldcRigParams::default());
        pkt_lens[i] = engine.encode(i, &state, (i % 4) as u8, 0.0, 1, &mut pkt_pool[i]).unwrap();
    }

    // Spawn tick (tick 1) so all 2,048 entities are initialized
    let mut inputs: Vec<SldcDecodeInput> = (0..max_n)
        .map(|i| SldcDecodeInput {
            entity_id: i as u32,
            pkt_data: pkt_pool[i].as_ptr(),
            pkt_len: pkt_lens[i],
        })
        .collect();
    let mut outputs = vec![SldcPoseOutput::default(); max_n];
    assert!(engine.decode_batch(&inputs, &mut outputs));

    // ---- ZERO-HEAP-ALLOCATION VERIFICATION IN HOT PATH ----
    let allocs_before = ALLOC_COUNT.load(Ordering::SeqCst);
    let mut tmp_pkt = [0u8; 64];
    for seq in 2u16..12u16 {
        let len = engine.encode(0, &state, 0, 0.12, seq, &mut tmp_pkt).unwrap();
        inputs[0].pkt_data = tmp_pkt.as_ptr();
        inputs[0].pkt_len = len;
        assert!(engine.decode_batch(&inputs[..256], &mut outputs[..256]));
    }
    let allocs_after = ALLOC_COUNT.load(Ordering::SeqCst);
    let hot_allocs = allocs_after - allocs_before;
    println!("Hot-path heap allocations (10 encode + 256-entity decode ticks): {} (MUST BE 0!)", hot_allocs);
    assert_eq!(hot_allocs, 0, "Heap allocation detected in hot path!");

    // ---- SINGLE-CORE BENCHMARK SWEEP (N = 1 .. 2048) ----
    // Note: Test realistic 30% packet loss @ 10Hz-30Hz (50% entities receiving pkt/tick) AND worst-case 100% arrival!
    println!("\nSingle-Core Native Rust AVX2 Benchmark (decode + 17-joint Cross-Rig FK):");
    println!("  {:>6} | {:>14} | {:>14} | {:>14}", "N", "30% Loss @10Hz", "30% Loss @30Hz", "100% Arrival");
    let mut json_rows = Vec::new();

    for &n in &[1usize, 16, 64, 256, 512, 1024, 2048] {
        let iters = if n <= 64 { 2000 } else if n <= 512 { 500 } else { 200 };

        let mut measure = |arrival_pct: usize| -> f64 {
            // Prepare alternating sequence packets so monotonic check accepts every arriving packet!
            let mut seq_a = vec![[0u8; 64]; n];
            let mut seq_b = vec![[0u8; 64]; n];
            let mut lens = vec![0usize; n];
            for i in 0..n {
                engine.reset_entity(i);
                lens[i] = engine.encode(i, &state, (i % 4) as u8, 0.0, 1, &mut seq_a[i]).unwrap();
                let inp0 = SldcDecodeInput { entity_id: i as u32, pkt_data: seq_a[i].as_ptr(), pkt_len: lens[i] };
                engine.decode_batch(&[inp0], &mut outputs[..1]);
            }
            // Build fresh sequence packets for each iteration cleanly
            for i in 0..n {
                engine.encode(i, &state, (i % 4) as u8, 0.0, 2, &mut seq_a[i]).unwrap();
                engine.encode(i, &state, (i % 4) as u8, 0.0, 3, &mut seq_b[i]).unwrap();
            }

            // Warmup
            let mut batch_in = vec![SldcDecodeInput { entity_id: 0, pkt_data: core::ptr::null(), pkt_len: 0 }; n];
            for it in 0..10 {
                let tick_seq = (4 + it) as u16;
                for i in 0..n {
                    let arrives = ((i * 37 + it * 13) % 100) < arrival_pct;
                    if arrives {
                        // Patch 11-bit tick_seq in LE header so packet is strictly monotonic
                        let hdr = u16::from_le_bytes([seq_a[i][0], seq_a[i][1]]);
                        let nhdr = (hdr & 0x1F) | ((tick_seq & 0x7FF) << 5);
                        seq_a[i][0] = (nhdr & 0xFF) as u8;
                        seq_a[i][1] = (nhdr >> 8) as u8;
                        batch_in[i] = SldcDecodeInput { entity_id: i as u32, pkt_data: seq_a[i].as_ptr(), pkt_len: lens[i] };
                    } else {
                        batch_in[i] = SldcDecodeInput { entity_id: i as u32, pkt_data: core::ptr::null(), pkt_len: 0 };
                    }
                }
                engine.decode_batch(&batch_in, &mut outputs[..n]);
            }

            let t0 = Instant::now();
            for it in 0..iters {
                let tick_seq = (20 + it) as u16;
                for i in 0..n {
                    let arrives = ((i * 37 + it * 13) % 100) < arrival_pct;
                    if arrives {
                        let hdr = u16::from_le_bytes([seq_a[i][0], seq_a[i][1]]);
                        let nhdr = (hdr & 0x1F) | ((tick_seq & 0x7FF) << 5);
                        seq_a[i][0] = (nhdr & 0xFF) as u8;
                        seq_a[i][1] = (nhdr >> 8) as u8;
                        batch_in[i] = SldcDecodeInput { entity_id: i as u32, pkt_data: seq_a[i].as_ptr(), pkt_len: lens[i] };
                    } else {
                        batch_in[i] = SldcDecodeInput { entity_id: i as u32, pkt_data: core::ptr::null(), pkt_len: 0 };
                    }
                }
                engine.decode_batch(&batch_in, &mut outputs[..n]);
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            elapsed_ms / iters as f64
        };

        let ms_10hz_30l = measure(23);  // 10Hz (33%) * 70% delivery = ~23% arriving/tick
        let ms_30hz_30l = measure(70);  // 30Hz * 70% delivery = 70% arriving/tick
        let ms_100 = measure(100);      // Worst-case 100% arriving/tick
        println!("  {:6} | {:10.3} ms | {:10.3} ms | {:10.3} ms", n, ms_10hz_30l, ms_30hz_30l, ms_100);
        json_rows.push(format!(
            "    {{\"entities\": {}, \"ms_10hz_30loss\": {:.4}, \"ms_30hz_30loss\": {:.4}, \"ms_100pct_arrival\": {:.4}}}",
            n, ms_10hz_30l, ms_30hz_30l, ms_100
        ));
    }

    // Measure single-entity encode latency (with residual gating ON)
    let mut enc_pkt = [0u8; 64];
    let t_enc = Instant::now();
    for s in 0..5000u16 {
        engine.encode(0, &state, 0, 0.12, s, &mut enc_pkt);
    }
    let enc_us = t_enc.elapsed().as_secs_f64() * 1e6 / 5000.0;
    println!("\nSingle-entity encode + Phase 2 residual gating: {:.2} us ({:.4} ms)", enc_us, enc_us / 1000.0);

    // ---- MULTI-CORE SCALING PROOF (Zero-Dep std::thread::scope + Barrier, 10,240 Live 3D Humans!) ----
    let avail_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let mt_total = 10_240usize;
    let mut mt_rows = Vec::new();
    println!("\nMulti-Core SIMD Scaling Proof (N = {} live 17-joint humans + Contact-Locked 2-Bone IK, 30% Loss @10Hz):", mt_total);
    for &n_threads in &[1usize, 2, 4, 8] {
        if n_threads > avail_threads {
            continue;
        }
        let per_t = mt_total / n_threads;
        let warmup_iters = 10usize;
        let timed_iters = 80usize;
        let bar = std::sync::Barrier::new(n_threads);
        let blob_ref = &blob;
        let state_ref = &state;
        let mut elapsed_ms = 0.0f64;

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for tid in 0..n_threads {
                let b_ref = &bar;
                handles.push(s.spawn(move || -> f64 {
                    let mut eng = SldcEngine::from_weights_bytes(blob_ref, per_t).unwrap();
                    let mut pkts = vec![[0u8; 64]; per_t];
                    let mut lens = vec![0usize; per_t];
                    let mut inps = vec![SldcDecodeInput { entity_id: 0, pkt_data: core::ptr::null(), pkt_len: 0 }; per_t];
                    let mut outs = vec![SldcPoseOutput::default(); per_t];
                    for i in 0..per_t {
                        lens[i] = eng.encode(i, state_ref, (i % 4) as u8, 0.0, 1, &mut pkts[i]).unwrap();
                        inps[i] = SldcDecodeInput { entity_id: i as u32, pkt_data: pkts[i].as_ptr(), pkt_len: lens[i] };
                    }
                    eng.decode_batch(&inps, &mut outs);
                    for i in 0..per_t {
                        eng.encode(i, state_ref, (i % 4) as u8, 0.0, 2, &mut pkts[i]).unwrap();
                    }

                    // Warmup synchronized across all workers
                    for it in 0..warmup_iters {
                        let tick_seq = (5 + it) as u16;
                        for i in 0..per_t {
                            if ((i * 37 + it * 13) % 100) < 23 {
                                let hdr = u16::from_le_bytes([pkts[i][0], pkts[i][1]]);
                                let nhdr = (hdr & 0x1F) | ((tick_seq & 0x7FF) << 5);
                                pkts[i][0] = (nhdr & 0xFF) as u8;
                                pkts[i][1] = (nhdr >> 8) as u8;
                                inps[i] = SldcDecodeInput { entity_id: i as u32, pkt_data: pkts[i].as_ptr(), pkt_len: lens[i] };
                            } else {
                                inps[i] = SldcDecodeInput { entity_id: i as u32, pkt_data: core::ptr::null(), pkt_len: 0 };
                            }
                        }
                        eng.decode_batch(&inps, &mut outs);
                    }

                    b_ref.wait();
                    let t0 = Instant::now();
                    for it in 0..timed_iters {
                        let tick_seq = (30 + it) as u16;
                        for i in 0..per_t {
                            if ((i * 37 + it * 13) % 100) < 23 {
                                let hdr = u16::from_le_bytes([pkts[i][0], pkts[i][1]]);
                                let nhdr = (hdr & 0x1F) | ((tick_seq & 0x7FF) << 5);
                                pkts[i][0] = (nhdr & 0xFF) as u8;
                                pkts[i][1] = (nhdr >> 8) as u8;
                                inps[i] = SldcDecodeInput { entity_id: i as u32, pkt_data: pkts[i].as_ptr(), pkt_len: lens[i] };
                            } else {
                                inps[i] = SldcDecodeInput { entity_id: i as u32, pkt_data: core::ptr::null(), pkt_len: 0 };
                            }
                        }
                        eng.decode_batch(&inps, &mut outs);
                        b_ref.wait();
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / timed_iters as f64;
                    if tid == 0 { ms } else { 0.0 }
                }));
            }
            for h in handles {
                let v = h.join().unwrap();
                if v > 0.0 { elapsed_ms = v; }
            }
        });

        let us_per_ent = (elapsed_ms * 1000.0) / mt_total as f64;
        println!("  {} threads | {:6} entities -> {:6.3} ms/tick ({:.3} us/entity)", n_threads, mt_total, elapsed_ms, us_per_ent);
        mt_rows.push(format!(
            "    {{\"threads\": {}, \"entities\": {}, \"ms_per_tick\": {:.4}, \"us_per_entity\": {:.4}}}",
            n_threads, mt_total, elapsed_ms, us_per_ent
        ));
    }

    // Save JSON benchmark report if requested
    if let Some(out_json) = args.get(2) {
        let json_str = format!(
            "{{\n  \"weights_kb\": {:.1},\n  \"hidden_dim\": {},\n  \"latent_dim\": {},\n  \"hot_path_heap_allocs\": {},\n  \"encode_with_gating_us\": {:.3},\n  \"latency_rows\": [\n{}\n  ],\n  \"multicore_10k_rows\": [\n{}\n  ]\n}}\n",
            blob.len() as f64 / 1024.0, d.hidden_dim, d.latent_dim, hot_allocs, enc_us, json_rows.join(",\n"), mt_rows.join(",\n")
        );
        std::fs::write(out_json, json_str).expect("Failed to write JSON");
        println!("Wrote native benchmark report to {}", out_json);
    }
}
