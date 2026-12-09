//! Binary SLDCW v2 Weight Loader (Little-Endian, self-describing, 2-Stage ResFSQ + 2-Layer Pose Head).

use crate::simd_gemm::PackedLinear;
use crate::wire::{MAX_LATENT_TOT, NUM_BONES, NUM_LODS};

pub const SLDCW_MAGIC: &[u8; 8] = b"SLDCW\0\x03\0";
pub const POSE_OUT_DIM: usize = 3 + NUM_BONES * 3; // y_norm(1) + bone_dirs(48) + foot_contact_logits(2) = 51
pub const FRAME_FEAT_DIM: usize = 8 + NUM_BONES * 3; // 56
pub const WINDOW_TAPS_COUNT: usize = 6;
pub const ENC_IN_DIM: usize = WINDOW_TAPS_COUNT * FRAME_FEAT_DIM; // 336

#[derive(Clone, Copy, Debug)]
pub struct ModelDims {
    pub z_base: usize,
    pub z_res: usize,
    pub latent_dim: usize,
    pub hidden_dim: usize,
    pub enc_h1: usize,
    pub enc_h2: usize,
    pub res_h1: usize,
    pub res_h2: usize,
    pub pose_mid: usize,
    pub assim_mid: usize,
    pub vel_mid: usize,
}

#[derive(Clone)]
pub struct SldcWeights {
    pub dims: ModelDims,
    // Stage-1 Causal Semantic Encoder
    pub enc_fc1: PackedLinear,
    pub enc_ln1_w: Vec<f32>,
    pub enc_ln1_b: Vec<f32>,
    pub enc_fc2: PackedLinear,
    pub enc_ln2_w: Vec<f32>,
    pub enc_ln2_b: Vec<f32>,
    pub enc_out: PackedLinear,
    // Stage-2 Unblurred Current-Frame Residual Encoder
    pub res_fc1: PackedLinear,
    pub res_ln1_w: Vec<f32>,
    pub res_ln1_b: Vec<f32>,
    pub res_fc2: PackedLinear,
    pub res_ln2_w: Vec<f32>,
    pub res_ln2_b: Vec<f32>,
    pub res_out: PackedLinear,
    // Init H
    pub init_h_fc1: PackedLinear,
    pub init_h_fc2: PackedLinear,
    // Prior Dynamics GRUCell
    pub gru_ih: PackedLinear,
    pub gru_hh: PackedLinear,
    // Prior Velocity Head
    pub vel_fc1: PackedLinear,
    pub vel_out: PackedLinear,
    // Latent Assimilator
    pub assim_fc1: PackedLinear,
    pub assim_delta: PackedLinear,
    pub assim_gate: PackedLinear,
    // Phase 2 OOD Fallback Assimilator
    pub fb_fc1: PackedLinear,
    pub fb_delta: PackedLinear,
    pub fb_gate: PackedLinear,
    // Age-Aware 2-Layer Residual-Skip Pose Synthesizer
    pub pose_fc1: PackedLinear,
    pub pose_fc2: PackedLinear,
    pub pose_out: PackedLinear,
}

struct BlobCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BlobCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u32(&mut self) -> Option<u32> {
        if self.pos + 4 > self.data.len() {
            return None;
        }
        let v = u32::from_le_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        Some(v)
    }

    fn read_f32_vec(&mut self, count: usize) -> Option<Vec<f32>> {
        let bytes = count.checked_mul(4)?;
        if self.pos + bytes > self.data.len() {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = self.pos + i * 4;
            out.push(f32::from_le_bytes([
                self.data[off],
                self.data[off + 1],
                self.data[off + 2],
                self.data[off + 3],
            ]));
        }
        self.pos += bytes;
        Some(out)
    }

    fn read_linear(&mut self, out_dim: usize, in_dim: usize) -> Option<PackedLinear> {
        let w = self.read_f32_vec(out_dim * in_dim)?;
        let b = self.read_f32_vec(out_dim)?;
        Some(PackedLinear::from_row_major(&w, &b, out_dim, in_dim))
    }
}

impl SldcWeights {
    pub fn from_bytes(blob: &[u8]) -> Option<Self> {
        if blob.len() < 48 || &blob[0..8] != SLDCW_MAGIC {
            return None;
        }
        let mut cur = BlobCursor::new(&blob[8..]);
        let z_base = cur.read_u32()? as usize;
        let z_res = cur.read_u32()? as usize;
        let latent_dim = z_base + z_res;
        let dims = ModelDims {
            z_base,
            z_res,
            latent_dim,
            hidden_dim: cur.read_u32()? as usize,
            enc_h1: cur.read_u32()? as usize,
            enc_h2: cur.read_u32()? as usize,
            res_h1: cur.read_u32()? as usize,
            res_h2: cur.read_u32()? as usize,
            pose_mid: cur.read_u32()? as usize,
            assim_mid: cur.read_u32()? as usize,
            vel_mid: cur.read_u32()? as usize,
        };
        if z_base == 0 || latent_dim > MAX_LATENT_TOT || dims.hidden_dim == 0 || dims.hidden_dim > 256 {
            return None;
        }

        let z_tot = dims.latent_dim;
        let h = dims.hidden_dim;

        // Stage-1 Encoder
        let enc_fc1 = cur.read_linear(dims.enc_h1, ENC_IN_DIM)?;
        let enc_ln1_w = cur.read_f32_vec(dims.enc_h1)?;
        let enc_ln1_b = cur.read_f32_vec(dims.enc_h1)?;
        let enc_fc2 = cur.read_linear(dims.enc_h2, dims.enc_h1)?;
        let enc_ln2_w = cur.read_f32_vec(dims.enc_h2)?;
        let enc_ln2_b = cur.read_f32_vec(dims.enc_h2)?;
        let enc_out = cur.read_linear(z_base, dims.enc_h2)?;

        // Stage-2 Residual Encoder
        let res_fc1 = cur.read_linear(dims.res_h1, FRAME_FEAT_DIM + z_base)?;
        let res_ln1_w = cur.read_f32_vec(dims.res_h1)?;
        let res_ln1_b = cur.read_f32_vec(dims.res_h1)?;
        let res_fc2 = cur.read_linear(dims.res_h2, dims.res_h1)?;
        let res_ln2_w = cur.read_f32_vec(dims.res_h2)?;
        let res_ln2_b = cur.read_f32_vec(dims.res_h2)?;
        let res_out = cur.read_linear(z_res, dims.res_h2)?;

        // Init H
        let init_h_fc1 = cur.read_linear(h, z_tot + NUM_LODS)?;
        let init_h_fc2 = cur.read_linear(h, h)?;

        // GRUCell (input = [z_base, lod_oh(4), age(1)])
        let gru_ih = cur.read_linear(3 * h, z_base + NUM_LODS + 1)?;
        let gru_hh = cur.read_linear(3 * h, h)?;

        // Velocity Head
        let vel_fc1 = cur.read_linear(dims.vel_mid, h)?;
        let vel_out = cur.read_linear(3, dims.vel_mid)?;

        // Latent Assimilator (input = [h, z_tot, lod_oh(4), age(1)])
        let assim_fc1 = cur.read_linear(dims.assim_mid, h + z_tot + NUM_LODS + 1)?;
        let assim_delta = cur.read_linear(h, dims.assim_mid)?;
        let assim_gate = cur.read_linear(h, dims.assim_mid)?;

        // Fallback Assimilator
        let fb_fc1 = cur.read_linear(dims.assim_mid, h + 4 + NUM_BONES * 3)?;
        let fb_delta = cur.read_linear(h, dims.assim_mid)?;
        let fb_gate = cur.read_linear(h, dims.assim_mid)?;

        // Age-Aware 2-Layer Residual-Skip Pose + Foot-Contact Intent Synthesizer
        let pose_fc1 = cur.read_linear(dims.pose_mid, h + z_tot + 1)?;
        let pose_fc2 = cur.read_linear(dims.pose_mid, dims.pose_mid)?;
        let pose_out = cur.read_linear(POSE_OUT_DIM, dims.pose_mid)?;

        Some(Self {
            dims,
            enc_fc1, enc_ln1_w, enc_ln1_b, enc_fc2, enc_ln2_w, enc_ln2_b, enc_out,
            res_fc1, res_ln1_w, res_ln1_b, res_fc2, res_ln2_w, res_ln2_b, res_out,
            init_h_fc1, init_h_fc2,
            gru_ih, gru_hh,
            vel_fc1, vel_out,
            assim_fc1, assim_delta, assim_gate,
            fb_fc1, fb_delta, fb_gate,
            pose_fc1, pose_fc2, pose_out,
        })
    }
}
