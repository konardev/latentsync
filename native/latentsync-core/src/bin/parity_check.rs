//! Cross-Language Parity Test: Native Rust/C-ABI vs PyTorch Reference (< 0.001 cm exit criterion).

use latentsync_core::codec::{
    SldcDecodeInput, SldcEngine, SldcFrameState, SldcPoseOutput, SldcRigParams,
};
use latentsync_core::wire::{NUM_BONES, NUM_JOINTS};

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn f32(&mut self) -> f32 {
        let v = f32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn f32_slice(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f32()).collect()
    }
    fn u8_slice(&mut self, n: usize) -> Vec<u8> {
        let s = self.data[self.pos..self.pos + n].to_vec();
        self.pos += n;
        s
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let weights_path = args.get(1).map(|s| s.as_str()).unwrap_or("../../artifacts/sldc_v2_prod.sldcw");
    let fixture_path = args.get(2).map(|s| s.as_str()).unwrap_or("../../artifacts/v2_parity_fixture.bin");

    let blob = std::fs::read(weights_path).expect("Failed to read weights blob");
    let fix_bytes = std::fs::read(fixture_path).expect("Failed to read binary parity fixture");
    let mut r = BinReader { data: &fix_bytes, pos: 0 };

    let t_len = r.u32() as usize;
    let lod = r.u32() as u8;
    let mut rig = SldcRigParams::default();
    for b in 0..NUM_BONES {
        rig.bone_lengths[b] = r.f32();
    }
    rig.leg_len = r.f32();

    let rx = r.f32_slice(t_len);
    let rz = r.f32_slice(t_len);
    let ry = r.f32_slice(t_len);
    let ryaw = r.f32_slice(t_len);
    let vf = r.f32_slice(t_len);
    let vl = r.f32_slice(t_len);
    let vyaw = r.f32_slice(t_len);
    let bdirs = r.f32_slice(t_len * NUM_BONES * 3);
    let pkt_mask = r.u8_slice(t_len);
    let fb_mask = r.u8_slice(t_len);
    let exp_joints = r.f32_slice(t_len * NUM_JOINTS * 3);

    let mut engine = SldcEngine::from_weights_bytes(&blob, 4).expect("Failed to create engine");
    assert!(engine.set_rig(0, rig));

    let mut pkt_buf = [0u8; 64];
    let mut out = [SldcPoseOutput::default(); 1];
    let mut sum_err_cm = 0.0f64;
    let mut max_err_cm = 0.0f64;

    for t in 0..t_len {
        let mut bd = [0.0f32; NUM_BONES * 3];
        bd.copy_from_slice(&bdirs[t * NUM_BONES * 3..(t + 1) * NUM_BONES * 3]);
        let st = SldcFrameState {
            root_x: rx[t], root_z: rz[t], root_y: ry[t], root_yaw: ryaw[t],
            v_fwd: vf[t], v_lat: vl[t], v_yaw: vyaw[t],
            bone_dirs: bd,
        };
        // Force fallback when fb_mask[t] == 1 (by passing tiny thresh 1e-6), else disable gating (0.0)
        let fb_thresh = if fb_mask[t] != 0 { 1e-6 } else { 0.0 };
        let pkt_len = engine.encode(0, &st, lod, fb_thresh, t as u16, &mut pkt_buf).unwrap();

        let inp = if pkt_mask[t] != 0 {
            SldcDecodeInput { entity_id: 0, pkt_data: pkt_buf.as_ptr(), pkt_len }
        } else {
            SldcDecodeInput { entity_id: 0, pkt_data: core::ptr::null(), pkt_len: 0 }
        };
        assert!(engine.decode_batch(&[inp], &mut out));

        let mut frame_err = 0.0f64;
        for j in 0..NUM_JOINTS {
            let e_off = (t * NUM_JOINTS + j) * 3;
            let d0 = (out[0].joints[j * 3] - exp_joints[e_off]) as f64;
            let d1 = (out[0].joints[j * 3 + 1] - exp_joints[e_off + 1]) as f64;
            let d2 = (out[0].joints[j * 3 + 2] - exp_joints[e_off + 2]) as f64;
            frame_err += (d0 * d0 + d1 * d1 + d2 * d2).sqrt() * 100.0;
        }
        frame_err /= NUM_JOINTS as f64;
        sum_err_cm += frame_err;
        if frame_err > max_err_cm {
            max_err_cm = frame_err;
        }
    }

    let mean_cm = sum_err_cm / t_len as f64;
    println!(
        "Native Rust vs PyTorch Parity ({} ticks, 30% bursty loss + OOD fallback + custom rig):",
        t_len
    );
    println!("  Mean 3D joint diff: {:.6} cm (Exit criterion: < 0.001 cm)", mean_cm);
    println!("  Max  3D joint diff: {:.6} cm", max_err_cm);
    println!("  Stats: {:?}", engine.stats);
    assert!(mean_cm < 0.001, "PARITY CHECK FAILED: mean_cm = {}", mean_cm);
    println!("NATIVE RUST PARITY CHECK PASSED!");
}
