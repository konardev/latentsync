//! Phase 5 End-to-End Live Localhost UDP Stress & Soak Integration Test.
//!
//! Spawns a real OS UDP server socket and UDP client socket on 127.0.0.1,
//! streaming multi-entity binary SLDC v2 packets through a realistic adversarial
//! network impairment proxy:
//!   - 30% Gilbert-Elliott bursty packet loss
//!   - 20..150 ms variable jitter (causing genuine out-of-order UDP delivery)
//!   - 8% duplicate packets & periodic malformed UDP fuzz datagrams
//!   - Periodic 1.2s total signal blackouts
//!   - Mix of normal semantic latent packets (14B/10B/7B) + OOD fallback keyframes (45B)
//!
//! Default mode runs 108,000 ticks (exact 1.0 hour of 30 Hz gameplay) over real OS UDP
//! sockets as fast as the loopback stack runs, plus optional `--realtime-secs <N>` for
//! wall-clock 30 Hz soak runs (e.g., `--realtime-secs 3600`).

use std::collections::VecDeque;
use std::net::UdpSocket;
use std::time::{Duration, Instant};

use latentsync_core::codec::{
    SldcDecodeInput, SldcEngine, SldcFrameState, SldcPoseOutput, SldcRigParams,
};
use latentsync_core::wire::{NUM_BONES, NUM_JOINTS};

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn load_real_lafan_frames(fixture_path: &str) -> Vec<SldcFrameState> {
    if let Ok(data) = std::fs::read(fixture_path) {
        if data.len() > 80 {
            let t_len = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
            let mut pos = 8 + (NUM_BONES + 1) * 4;
            let mut read_f32s = |n: usize| -> Vec<f32> {
                let v: Vec<f32> = (0..n).map(|i| {
                    let o = pos + i * 4;
                    f32::from_le_bytes(data[o..o + 4].try_into().unwrap())
                }).collect();
                pos += n * 4;
                v
            };
            let rx = read_f32s(t_len);
            let rz = read_f32s(t_len);
            let ry = read_f32s(t_len);
            let ryaw = read_f32s(t_len);
            let vf = read_f32s(t_len);
            let vl = read_f32s(t_len);
            let vyaw = read_f32s(t_len);
            let bdirs = read_f32s(t_len * NUM_BONES * 3);
            let mut frames = Vec::with_capacity(t_len);
            for t in 0..t_len {
                let mut bd = [0.0f32; NUM_BONES * 3];
                bd.copy_from_slice(&bdirs[t * NUM_BONES * 3..(t + 1) * NUM_BONES * 3]);
                // Normalize back from 1.25x fixture scale to 1.0x adult LAFAN1 scale
                frames.push(SldcFrameState {
                    root_x: rx[t] / 1.25, root_z: rz[t] / 1.25, root_y: ry[t] / 1.25, root_yaw: ryaw[t],
                    v_fwd: vf[t] / 1.25, v_lat: vl[t] / 1.25, v_yaw: vyaw[t],
                    bone_dirs: bd,
                });
            }
            return frames;
        }
    }
    Vec::new()
}

fn frame_for_entity(real_frames: &[SldcFrameState], entity_id: usize, tick: u64, scale: f32) -> SldcFrameState {
    if !real_frames.is_empty() {
        // Ping-pong real LAFAN1 Subject 5 frames smoothly across entities + inject periodic OOD ragdoll spikes!
        let n = real_frames.len() as u64;
        let phase = (tick + entity_id as u64 * 11) % (2 * n - 2);
        let idx = if phase < n { phase as usize } else { (2 * n - 2 - phase) as usize };
        let mut st = real_frames[idx];
        st.root_x *= scale; st.root_z *= scale; st.root_y *= scale;
        st.v_fwd *= scale; st.v_lat *= scale;
        // Inject brief OOD ragdoll/handstand anomaly (2% of ticks) to exercise hybrid fallback path live!
        if (tick + entity_id as u64 * 37) % 250 < 5 {
            for b in 0..NUM_BONES {
                st.bone_dirs[b * 3 + 1] = -st.bone_dirs[b * 3 + 1]; // inverted upside-down ragdoll!
            }
        }
        return st;
    }
    SldcFrameState {
        root_x: 0.0, root_z: 0.0, root_y: 0.88 * scale, root_yaw: 0.0,
        v_fwd: 0.0, v_lat: 0.0, v_yaw: 0.0, bone_dirs: [0.0; NUM_BONES * 3],
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let weights_path = args.get(1).map(|s| s.as_str()).unwrap_or("../../artifacts/sldc_v2_prod.sldcw");
    let mut total_ticks: u64 = 108_000; // 1.0 full hour of 30 Hz gameplay!
    let mut num_entities: usize = 32;
    let mut realtime_secs: u64 = 0;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--ticks" if i + 1 < args.len() => { total_ticks = args[i + 1].parse().unwrap(); i += 2; }
            "--entities" if i + 1 < args.len() => { num_entities = args[i + 1].parse().unwrap(); i += 2; }
            "--realtime-secs" if i + 1 < args.len() => { realtime_secs = args[i + 1].parse().unwrap(); i += 2; }
            _ => { i += 1; }
        }
    }

    let blob = std::fs::read(weights_path).expect("Failed to read .sldcw weights blob");
    let mut server = SldcEngine::from_weights_bytes(&blob, num_entities).expect("Server init failed");
    let mut client = SldcEngine::from_weights_bytes(&blob, num_entities).expect("Client init failed");

    let real_frames = load_real_lafan_frames("artifacts/v2_parity_fixture.bin");
    let mut scales = Vec::with_capacity(num_entities);
    // Assign varied cross-rig proportions across entities (0.75x .. 1.35x)
    for e in 0..num_entities {
        let scale = 0.75 + 0.60 * (e as f32 / num_entities.max(1) as f32);
        scales.push(scale);
        let mut rig = SldcRigParams::default();
        for l in rig.bone_lengths.iter_mut() { *l *= scale; }
        rig.leg_len *= scale;
        server.set_rig(e, rig);
        client.set_rig(e, rig);
    }

    // Bind REAL OS loopback UDP sockets
    let sock_srv = UdpSocket::bind("127.0.0.1:0").expect("Bind server UDP");
    let sock_cli = UdpSocket::bind("127.0.0.1:0").expect("Bind client UDP");
    let cli_addr = sock_cli.local_addr().unwrap();
    sock_cli.set_nonblocking(true).expect("set_nonblocking");

    println!(
        "Live Localhost UDP Stress Test: {} -> {} | entities={} | target_ticks={} (={:.2}h @30Hz){}",
        sock_srv.local_addr().unwrap(),
        cli_addr,
        num_entities,
        total_ticks,
        total_ticks as f64 / (30.0 * 3600.0),
        if realtime_secs > 0 { format!(" | realtime_soak={}s", realtime_secs) } else { String::new() }
    );

    let mut rng = XorShift64(0xDEAD_BEEF_CAFE_1234);
    let mut in_bad = vec![false; num_entities];
    // Simulated jitter delay ring (up to 6 ticks = 200ms jitter -> genuine out-of-order UDP!)
    let mut jitter_q: Vec<VecDeque<(u32, Vec<u8>)>> = (0..8).map(|_| VecDeque::new()).collect();

    let mut pkt_buf = [0u8; 64];
    let mut udp_rx_buf = [0u8; 128];
    let mut latest_pkt: Vec<([u8; 64], usize)> = vec![([0u8; 64], 0); num_entities];
    let mut inputs = vec![SldcDecodeInput { entity_id: 0, pkt_data: core::ptr::null(), pkt_len: 0 }; num_entities];
    let mut outputs = vec![SldcPoseOutput::default(); num_entities];

    let mut total_udp_sent: u64 = 0;
    let mut total_udp_bytes: u64 = 0;
    let mut total_udp_recvd: u64 = 0;
    let mut nan_count: u64 = 0;
    let mut decode_ms_accum: f64 = 0.0;
    let mut ticks_run: u64 = 0;

    let wall_start = Instant::now();
    let max_ticks = if realtime_secs > 0 { realtime_secs * 30 } else { total_ticks };

    for tick in 0..max_ticks {
        let tick_start = Instant::now();
        let blackout = tick > 60 && (tick % 3600) >= 1800 && (tick % 3600) < 1836; // 1.2s blackout every 2 min!

        // 1. SERVER: Encode entities & push through Gilbert-Elliott 30% bursty loss + jitter + dupes -> OS UDP socket!
        for e in 0..num_entities {
            let st = frame_for_entity(&real_frames, e, tick, scales[e]);
            let lod = (e % 4) as u8;
            let stride = match lod { 0 => 3u64, 1 => 3u64, 2 => 3u64, _ => 3u64 }; // 10 Hz realistic MMO rate across all 4 LOD tiers!
            if tick != 0 && (tick + e as u64) % stride != 0 {
                continue;
            }
            let len = server.encode(e, &st, lod, 0.14, (tick & 0x7FF) as u16, &mut pkt_buf).unwrap();

            // Always deliver tick 0 handshake; apply 30% GE bursty loss + blackout afterwards
            let mut drop_pkt = false;
            if tick > 0 {
                if blackout {
                    drop_pkt = true;
                } else {
                    let p_b2g = 0.20f32;
                    let p_g2b = p_b2g * 0.30 / 0.70;
                    if in_bad[e] {
                        if rng.next_f32() < p_b2g { in_bad[e] = false; }
                    } else if rng.next_f32() < p_g2b {
                        in_bad[e] = true;
                    }
                    drop_pkt = in_bad[e];
                }
            }

            if !drop_pkt {
                // Wire datagram: [entity_id: u32 LE] + [SLDC binary packet]
                let mut dgram = Vec::with_capacity(4 + len);
                dgram.extend_from_slice(&(e as u32).to_le_bytes());
                dgram.extend_from_slice(&pkt_buf[..len]);

                let delay = if tick == 0 {
                    0
                } else if rng.next_f32() < 0.18 {
                    1 + (rng.next_u64() % 5) as usize // 33..165ms jitter spike -> out-of-order!
                } else {
                    (rng.next_u64() % 2) as usize
                };
                let slot = ((tick as usize) + delay) % jitter_q.len();
                jitter_q[slot].push_back((e as u32, dgram.clone()));

                // 8% duplicate packet injection
                if tick > 0 && rng.next_f32() < 0.08 {
                    let dslot = ((tick as usize) + delay + 1 + (rng.next_u64() % 2) as usize) % jitter_q.len();
                    jitter_q[dslot].push_back((e as u32, dgram));
                }
            }
        }

        // Transmit all datagrams scheduled for this tick over REAL 127.0.0.1 UDP socket!
        let cur_slot = (tick as usize) % jitter_q.len();
        while let Some((_eid, dgram)) = jitter_q[cur_slot].pop_front() {
            if let Ok(n) = sock_srv.send_to(&dgram, cli_addr) {
                total_udp_sent += 1;
                total_udp_bytes += n as u64;
            }
        }
        // Inject occasional malformed fuzz datagram (every 500 ticks) to prove crash immunity
        if tick > 0 && tick % 500 == 0 {
            let fuzz = [0u8, 0, 0, 0, 0xFF, 0x00, 0xAB]; // wrong version / truncated
            let _ = sock_srv.send_to(&fuzz, cli_addr);
        }

        // 2. CLIENT: Drain REAL OS UDP socket & feed each packet into sldc_decode_batch!
        for slot in latest_pkt.iter_mut() {
            slot.1 = 0;
        }
        let mut extra_packets_applied = 0usize;
        while let Ok((n, _src)) = sock_cli.recv_from(&mut udp_rx_buf) {
            total_udp_recvd += 1;
            if n >= 5 {
                let eid = u32::from_le_bytes([udp_rx_buf[0], udp_rx_buf[1], udp_rx_buf[2], udp_rx_buf[3]]) as usize;
                let plen = n - 4;
                if eid < num_entities && plen <= 64 {
                    // If two packets for the same entity arrive on the same tick (jitter burst/dupe),
                    // decode immediately or keep highest-seq; feeding all through monotonic gate tests reorder/dupe!
                    if latest_pkt[eid].1 > 0 {
                        // Feed previous buffered packet through single-entity decode to exercise dupe/reorder gate
                        let inp_ex = SldcDecodeInput {
                            entity_id: eid as u32,
                            pkt_data: latest_pkt[eid].0.as_ptr(),
                            pkt_len: latest_pkt[eid].1,
                        };
                        let mut tmp_out = [SldcPoseOutput::default(); 1];
                        let _ = client.decode_batch(&[inp_ex], &mut tmp_out);
                        extra_packets_applied += 1;
                    }
                    latest_pkt[eid].0[..plen].copy_from_slice(&udp_rx_buf[4..n]);
                    latest_pkt[eid].1 = plen;
                }
            }
        }
        let _ = extra_packets_applied;

        for e in 0..num_entities {
            inputs[e] = if latest_pkt[e].1 > 0 {
                SldcDecodeInput {
                    entity_id: e as u32,
                    pkt_data: latest_pkt[e].0.as_ptr(),
                    pkt_len: latest_pkt[e].1,
                }
            } else {
                SldcDecodeInput { entity_id: e as u32, pkt_data: core::ptr::null(), pkt_len: 0 }
            };
        }

        let td0 = Instant::now();
        assert!(client.decode_batch(&inputs, &mut outputs));
        decode_ms_accum += td0.elapsed().as_secs_f64() * 1000.0;

        // Verify ZERO NaN / Inf across all 17*3 world joints on every tick!
        for out in &outputs {
            for &v in &out.joints[..NUM_JOINTS * 3] {
                if !v.is_finite() {
                    nan_count += 1;
                }
            }
        }

        ticks_run += 1;
        if realtime_secs > 0 {
            let target = Duration::from_micros(33_333);
            let spent = tick_start.elapsed();
            if spent < target {
                std::thread::sleep(target - spent);
            }
        }
    }

    let wall_s = wall_start.elapsed().as_secs_f64();
    let sim_hours = ticks_run as f64 / (30.0 * 3600.0);
    let avg_kbps_per_entity = (total_udp_bytes as f64 * 8.0 / (ticks_run as f64 / 30.0)) / 1000.0 / num_entities as f64;
    let avg_decode_ms = decode_ms_accum / ticks_run as f64;

    println!("\n=== Live Localhost UDP Stress Test COMPLETE ===");
    println!("  Simulated gameplay:  {} ticks ({:.2} hours @ 30 Hz) across {} entities in {:.2}s wall time",
             ticks_run, sim_hours, num_entities, wall_s);
    println!("  OS UDP datagrams:    sent={}, recvd={}, total_wire={:.2} MB ({:.2} kbps/entity incl. 4B eid + 2B hdr)",
             total_udp_sent, total_udp_recvd, total_udp_bytes as f64 / 1e6, avg_kbps_per_entity);
    println!("  Client decode avg:   {:.4} ms/tick ({} entities)", avg_decode_ms, num_entities);
    println!("  Client stats:        {:?}", client.stats);
    println!("  Server stats:        {:?}", server.stats);
    println!("  NaN/Inf joint count: {} (MUST BE 0!)", nan_count);

    assert_eq!(nan_count, 0, "NaN detected during UDP soak!");
    assert!(client.stats.pkts_reordered_rejected > 0, "Expected out-of-order rejections!");
    assert!(client.stats.pkts_duplicate_rejected > 0, "Expected duplicate rejections!");
    assert!(client.stats.pkts_malformed_rejected > 0, "Expected malformed fuzz rejections!");
    println!("LIVE UDP INTEGRATION STRESS TEST PASSED!");
}
