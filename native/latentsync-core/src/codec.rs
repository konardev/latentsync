//! Zero-allocation Production SLDC v3 Engine (2-Stage ResFSQ Encode + Residual Gating +
//! SIMD-Batched Age-Aware 2-Layer Pose Decode + Cross-Rig 17-Joint 3D FK).

use crate::simd_gemm::{
    gated_assim_batch, gru_fuse_batch, layer_norm_single, linear_batch, linear_single,
    silu_add_inplace, silu_inplace, tanh_inplace,
};
use crate::weights::{SldcWeights, ENC_IN_DIM, FRAME_FEAT_DIM};
use crate::wire::{
    pack_fallback_packet, pack_latent_packet, seq_delta_11b, unpack_packet, DecodedPacket,
    LodWireSpec, MAX_LATENT_TOT, NUM_BONES, NUM_JOINTS, NUM_LODS,
};

pub const DT: f32 = 1.0 / 30.0;
pub const WINDOW_LEN: usize = 8;
pub const WINDOW_TAPS: [usize; 6] = [0, 2, 4, 5, 6, 7];
pub const CANONICAL_PARENTS: [usize; NUM_JOINTS] = [
    0, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15,
];

const ERR_DECAY: f32 = 0.45;
const SNAP_THRESH: f32 = 0.035;

/// Default adult human LAFAN1 rig bone lengths (meters).
pub const DEFAULT_BONE_LENGTHS: [f32; NUM_BONES] = [
    0.074, 0.249, 0.258, 0.118, // Spine, Spine2, Neck, Head
    0.296, 0.330, 0.252,        // LArm, LForeArm, LHand
    0.296, 0.330, 0.252,        // RArm, RForeArm, RHand
    0.107, 0.435, 0.424,        // LUpLeg, LLeg, LFoot
    0.107, 0.435, 0.424,        // RUpLeg, RLeg, RFoot
];
pub const DEFAULT_LEG_LEN: f32 = 0.859;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SldcRigParams {
    pub bone_lengths: [f32; NUM_BONES],
    pub leg_len: f32,
}

impl Default for SldcRigParams {
    fn default() -> Self {
        Self {
            bone_lengths: DEFAULT_BONE_LENGTHS,
            leg_len: DEFAULT_LEG_LEN,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SldcFrameState {
    pub root_x: f32,
    pub root_z: f32,
    pub root_y: f32,
    pub root_yaw: f32,
    pub v_fwd: f32,
    pub v_lat: f32,
    pub v_yaw: f32,
    pub bone_dirs: [f32; NUM_BONES * 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SldcDecodeInput {
    pub entity_id: u32,
    pub pkt_data: *const u8,
    pub pkt_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SldcPoseOutput {
    pub root_x: f32,
    pub root_z: f32,
    pub root_y: f32,
    pub root_yaw: f32,
    pub bone_dirs: [f32; NUM_BONES * 3],
    pub joints: [f32; NUM_JOINTS * 3],
    pub used_fallback: u8,
    pub pkt_accepted: u8,
}

impl Default for SldcPoseOutput {
    fn default() -> Self {
        Self {
            root_x: 0.0,
            root_z: 0.0,
            root_y: 0.9,
            root_yaw: 0.0,
            bone_dirs: [0.0; NUM_BONES * 3],
            joints: [0.0; NUM_JOINTS * 3],
            used_fallback: 0,
            pkt_accepted: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SldcStats {
    pub pkts_accepted: u64,
    pub pkts_reordered_rejected: u64,
    pub pkts_duplicate_rejected: u64,
    pub pkts_malformed_rejected: u64,
    pub pkts_fallback_emitted: u64,
    pub pkts_fallback_received: u64,
}

#[inline(always)]
fn wrap_angle(a: f32) -> f32 {
    a.sin().atan2(a.cos())
}

#[inline(always)]
fn sanitize(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Exact parameterized 17-joint 3D Forward Kinematics (matches PyTorch fk_from_bone_dirs_torch bit-for-bit).
#[inline]
pub fn forward_kinematics_17(
    root_x: f32,
    root_z: f32,
    root_y: f32,
    root_yaw: f32,
    bone_dirs_loc: &[f32; NUM_BONES * 3],
    bone_lengths: &[f32; NUM_BONES],
    out_joints: &mut [f32; NUM_JOINTS * 3],
) {
    let cy = root_yaw.cos();
    let sy = root_yaw.sin();
    out_joints[0] = root_x;
    out_joints[1] = root_y;
    out_joints[2] = root_z;

    for c in 1..NUM_JOINTS {
        let b = c - 1;
        let dx = bone_dirs_loc[b * 3];
        let dy = bone_dirs_loc[b * 3 + 1];
        let dz = bone_dirs_loc[b * 3 + 2];
        let inv_n = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
        let nx = dx * inv_n;
        let ny = dy * inv_n;
        let nz = dz * inv_n;

        let len = bone_lengths[b];
        let wx = (nx * cy + nz * sy) * len;
        let wy = ny * len;
        let wz = (-nx * sy + nz * cy) * len;

        let p = CANONICAL_PARENTS[c];
        out_joints[c * 3] = out_joints[p * 3] + wx;
        out_joints[c * 3 + 1] = out_joints[p * 3 + 1] + wy;
        out_joints[c * 3 + 2] = out_joints[p * 3 + 2] + wz;
    }
}

#[derive(Clone)]
struct EntityState {
    rig: SldcRigParams,
    // Encoder causal ring buffer (8 frames x 56 features)
    enc_initialized: bool,
    feat_ring: [[f32; FRAME_FEAT_DIM]; WINDOW_LEN],
    prev_vf_n: f32,
    prev_vyaw: f32,
    prev_y_n: f32,
    prev_dirs: [f32; NUM_BONES * 3],
    // Client decoder state
    dec_initialized: bool,
    last_seq: u16,
    last_lod: u8,
    z_cached: [f32; MAX_LATENT_TOT],
    x_sim: f32,
    z_sim: f32,
    yaw_sim: f32,
    vis_ex: f32,
    vis_ez: f32,
    vis_eyaw: f32,
    ticks_since: f32,
    // Fallback handover state
    fb_w: f32,
    fb_y_hold: f32,
    fb_vf_hold: f32,
    fb_vl_hold: f32,
    fb_vyaw_hold: f32,
    fb_dirs_hold: [f32; NUM_BONES * 3],
    // Closed-form Contact-Locked 2-Bone Leg IK state (left=0, right=1)
    ik_initialized: bool,
    leg_pin: [[f32; 3]; 2],
    leg_lock: [f32; 2],
}

impl EntityState {
    fn new() -> Self {
        Self {
            rig: SldcRigParams::default(),
            enc_initialized: false,
            feat_ring: [[0.0; FRAME_FEAT_DIM]; WINDOW_LEN],
            prev_vf_n: 0.0,
            prev_vyaw: 0.0,
            prev_y_n: 1.05,
            prev_dirs: [0.0; NUM_BONES * 3],
            dec_initialized: false,
            last_seq: 0,
            last_lod: 0,
            z_cached: [0.0; MAX_LATENT_TOT],
            x_sim: 0.0,
            z_sim: 0.0,
            yaw_sim: 0.0,
            vis_ex: 0.0,
            vis_ez: 0.0,
            vis_eyaw: 0.0,
            ticks_since: 0.0,
            fb_w: 0.0,
            fb_y_hold: 1.05,
            fb_vf_hold: 0.0,
            fb_vl_hold: 0.0,
            fb_vyaw_hold: 0.0,
            fb_dirs_hold: [0.0; NUM_BONES * 3],
            ik_initialized: false,
            leg_pin: [[0.0; 3]; 2],
            leg_lock: [0.0; 2],
        }
    }

    fn reset(&mut self) {
        let rig = self.rig;
        *self = Self::new();
        self.rig = rig;
    }
}

/// Pre-allocated contiguous scratch buffers for zero-heap-allocation batched decode!
struct ScratchBufs {
    max_n: usize,
    h_stride: usize,
    s3h: usize,
    dyn_in_stride: usize,
    vel_mid_stride: usize,
    vel_out_stride: usize,
    assim_in_stride: usize,
    assim_mid_stride: usize,
    fb_in_stride: usize,
    pose_in_stride: usize,
    pose_mid_stride: usize,
    pose_out_stride: usize,

    entity_h: Vec<f32>,

    dyn_in: Vec<f32>,
    h_batch_in: Vec<f32>,
    h_batch_pred: Vec<f32>,
    h_batch_post: Vec<f32>,
    pose_in_buf: Vec<f32>,
    gi_buf: Vec<f32>,
    gh_buf: Vec<f32>,
    vel_mid_buf: Vec<f32>,
    vel_out_buf: Vec<f32>,

    lat_batch_pos: Vec<usize>,
    fb_batch_pos: Vec<usize>,
    init_batch_pos: Vec<usize>,
    assim_in: Vec<f32>,
    assim_mid: Vec<f32>,
    assim_dh: Vec<f32>,
    assim_g: Vec<f32>,
    assim_h_pred: Vec<f32>,
    assim_h_out: Vec<f32>,

    fb_in: Vec<f32>,
    fb_mid: Vec<f32>,
    fb_dh: Vec<f32>,
    fb_g: Vec<f32>,
    fb_h_pred: Vec<f32>,
    fb_h_out: Vec<f32>,

    pose_mid1_buf: Vec<f32>,
    pose_mid2_buf: Vec<f32>,
    pose_out_buf: Vec<f32>,

    // Single-entity 2-stage encoder + residual gating scratch buffers
    enc_win: [f32; ENC_IN_DIM],
    enc_h1: Vec<f32>,
    enc_h2: Vec<f32>,
    enc_z1: Vec<f32>,
    res_in: Vec<f32>,
    res_h1: Vec<f32>,
    res_h2: Vec<f32>,
    res_z2: Vec<f32>,
    enc_sd_in: Vec<f32>,
    enc_sd_h1: Vec<f32>,
    enc_sd_h2: Vec<f32>,
    enc_sd_pin: Vec<f32>,
    enc_sd_pm1: Vec<f32>,
    enc_sd_pm2: Vec<f32>,
    enc_sd_po: Vec<f32>,

    parsed: Vec<Option<DecodedPacket>>,
    accepted_flag: Vec<u8>,
    is_spawn_flag: Vec<u8>,
    age_norm_buf: Vec<f32>,
}

impl ScratchBufs {
    fn new(w: &SldcWeights, max_n: usize) -> Self {
        let h_stride = (w.dims.hidden_dim + 31) & !31;
        let s3h = w.gru_ih.out_pad;
        let dyn_in_stride = w.gru_ih.in_dim;
        let vel_mid_stride = w.vel_fc1.out_pad;
        let vel_out_stride = w.vel_out.out_pad;
        let assim_in_stride = w.assim_fc1.in_dim;
        let assim_mid_stride = w.assim_fc1.out_pad;
        let fb_in_stride = w.fb_fc1.in_dim;
        let pose_in_stride = w.pose_fc1.in_dim;
        let pose_mid_stride = w.pose_fc1.out_pad;
        let pose_out_stride = w.pose_out.out_pad;

        Self {
            max_n,
            h_stride,
            s3h,
            dyn_in_stride,
            vel_mid_stride,
            vel_out_stride,
            assim_in_stride,
            assim_mid_stride,
            fb_in_stride,
            pose_in_stride,
            pose_mid_stride,
            pose_out_stride,

            entity_h: vec![0.0; max_n * h_stride],
            dyn_in: vec![0.0; max_n * dyn_in_stride],
            h_batch_in: vec![0.0; max_n * h_stride],
            h_batch_pred: vec![0.0; max_n * h_stride],
            h_batch_post: vec![0.0; max_n * h_stride],
            pose_in_buf: vec![0.0; max_n * pose_in_stride],
            gi_buf: vec![0.0; max_n * s3h],
            gh_buf: vec![0.0; max_n * s3h],
            vel_mid_buf: vec![0.0; max_n * vel_mid_stride],
            vel_out_buf: vec![0.0; max_n * vel_out_stride],

            lat_batch_pos: Vec::with_capacity(max_n),
            fb_batch_pos: Vec::with_capacity(max_n),
            init_batch_pos: Vec::with_capacity(max_n),
            assim_in: vec![0.0; max_n * assim_in_stride],
            assim_mid: vec![0.0; max_n * assim_mid_stride],
            assim_dh: vec![0.0; max_n * h_stride],
            assim_g: vec![0.0; max_n * h_stride],
            assim_h_pred: vec![0.0; max_n * h_stride],
            assim_h_out: vec![0.0; max_n * h_stride],

            fb_in: vec![0.0; max_n * fb_in_stride],
            fb_mid: vec![0.0; max_n * assim_mid_stride],
            fb_dh: vec![0.0; max_n * h_stride],
            fb_g: vec![0.0; max_n * h_stride],
            fb_h_pred: vec![0.0; max_n * h_stride],
            fb_h_out: vec![0.0; max_n * h_stride],

            pose_mid1_buf: vec![0.0; max_n * pose_mid_stride],
            pose_mid2_buf: vec![0.0; max_n * pose_mid_stride],
            pose_out_buf: vec![0.0; max_n * pose_out_stride],

            enc_win: [0.0; ENC_IN_DIM],
            enc_h1: vec![0.0; w.enc_fc1.out_pad],
            enc_h2: vec![0.0; w.enc_fc2.out_pad],
            enc_z1: vec![0.0; w.enc_out.out_pad],
            res_in: vec![0.0; w.res_fc1.in_dim],
            res_h1: vec![0.0; w.res_fc1.out_pad],
            res_h2: vec![0.0; w.res_fc2.out_pad],
            res_z2: vec![0.0; w.res_out.out_pad],
            enc_sd_in: vec![0.0; w.init_h_fc1.in_dim],
            enc_sd_h1: vec![0.0; w.init_h_fc1.out_pad],
            enc_sd_h2: vec![0.0; w.init_h_fc2.out_pad],
            enc_sd_pin: vec![0.0; w.pose_fc1.in_dim],
            enc_sd_pm1: vec![0.0; w.pose_fc1.out_pad],
            enc_sd_pm2: vec![0.0; w.pose_fc2.out_pad],
            enc_sd_po: vec![0.0; w.pose_out.out_pad],

            parsed: vec![None; max_n],
            accepted_flag: vec![0; max_n],
            is_spawn_flag: vec![0; max_n],
            age_norm_buf: vec![0.0; max_n],
        }
    }
}

pub struct SldcEngine {
    pub weights: SldcWeights,
    entities: Vec<EntityState>,
    scratch: ScratchBufs,
    pub stats: SldcStats,
    pub enable_contact_ik: bool,
}

impl SldcEngine {
    pub fn from_weights_bytes(blob: &[u8], max_entities: usize) -> Option<Self> {
        let weights = SldcWeights::from_bytes(blob)?;
        let max_n = max_entities.max(1);
        let entities = vec![EntityState::new(); max_n];
        let scratch = ScratchBufs::new(&weights, max_n);
        Some(Self {
            weights,
            entities,
            scratch,
            stats: SldcStats::default(),
            enable_contact_ik: true,
        })
    }

    pub fn set_rig(&mut self, entity_id: usize, rig: SldcRigParams) -> bool {
        if entity_id >= self.entities.len() {
            return false;
        }
        let mut r = rig;
        r.leg_len = sanitize(r.leg_len).max(0.3);
        for l in r.bone_lengths.iter_mut() {
            *l = sanitize(*l).max(0.01);
        }
        self.entities[entity_id].rig = r;
        true
    }

    pub fn reset_entity(&mut self, entity_id: usize) -> bool {
        if entity_id >= self.entities.len() {
            return false;
        }
        self.entities[entity_id].reset();
        let hs = self.scratch.h_stride;
        for v in &mut self.scratch.entity_h[entity_id * hs..(entity_id + 1) * hs] {
            *v = 0.0;
        }
        true
    }

    /// Encode one server frame into a binary wire packet (zero heap allocations!).
    /// Supports 4-tier LOD (0=Hero-HQ 23B, 1=Hero-Base 15B, 2=Mid 10B, 3=Far 7B)
    /// and Phase 2 Encoder-Side Residual Gating when `fallback_thresh_m > 0.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        entity_id: usize,
        state: &SldcFrameState,
        lod: u8,
        fallback_thresh_m: f32,
        tick_seq: u16,
        out_pkt: &mut [u8],
    ) -> Option<usize> {
        if entity_id >= self.entities.len() || (lod as usize) >= NUM_LODS {
            return None;
        }
        let z_base = self.weights.dims.z_base;
        let z_res = self.weights.dims.z_res;
        let z_tot = self.weights.dims.latent_dim;
        let spec = LodWireSpec::for_lod(lod, z_base, z_res)?;

        let ent = &mut self.entities[entity_id];
        let ll = ent.rig.leg_len.max(0.3);

        let rx = sanitize(state.root_x);
        let rz = sanitize(state.root_z);
        let ry = sanitize(state.root_y);
        let ryaw = sanitize(state.root_yaw);
        let vf_n = sanitize(state.v_fwd) / ll;
        let vl_n = sanitize(state.v_lat) / ll;
        let vyaw = sanitize(state.v_yaw);
        let y_n = ry / ll;

        let mut dirs = [0.0f32; NUM_BONES * 3];
        for b in 0..NUM_BONES {
            let dx = sanitize(state.bone_dirs[b * 3]);
            let dy = sanitize(state.bone_dirs[b * 3 + 1]);
            let dz = sanitize(state.bone_dirs[b * 3 + 2]);
            let inv = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            dirs[b * 3] = dx * inv;
            dirs[b * 3 + 1] = dy * inv;
            dirs[b * 3 + 2] = dz * inv;
        }

        let (dvf_n, dvyaw, dy_n, b_energy) = if ent.enc_initialized {
            let mut sum_d = 0.0f32;
            for b in 0..NUM_BONES {
                let d0 = dirs[b * 3] - ent.prev_dirs[b * 3];
                let d1 = dirs[b * 3 + 1] - ent.prev_dirs[b * 3 + 1];
                let d2 = dirs[b * 3 + 2] - ent.prev_dirs[b * 3 + 2];
                sum_d += (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
            }
            (
                (vf_n - ent.prev_vf_n) / DT,
                (vyaw - ent.prev_vyaw) / DT,
                (y_n - ent.prev_y_n) / DT,
                (sum_d / NUM_BONES as f32) / DT,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        let mut feat = [0.0f32; FRAME_FEAT_DIM];
        feat[0] = (vf_n / 6.5).clamp(-2.5, 2.5);
        feat[1] = (vl_n / 6.5).clamp(-2.5, 2.5);
        feat[2] = (vyaw / 3.0).clamp(-2.5, 2.5);
        feat[3] = (dvf_n / 15.0).clamp(-2.5, 2.5);
        feat[4] = (dvyaw / 8.0).clamp(-2.5, 2.5);
        feat[5] = (y_n - 1.05).clamp(-1.5, 2.5);
        feat[6] = (dy_n / 5.0).clamp(-2.5, 2.5);
        feat[7] = (b_energy / 6.0).clamp(0.0, 3.0);
        feat[8..FRAME_FEAT_DIM].copy_from_slice(&dirs);

        if !ent.enc_initialized {
            for slot in 0..WINDOW_LEN {
                ent.feat_ring[slot] = feat;
            }
            ent.enc_initialized = true;
        } else {
            for slot in 0..(WINDOW_LEN - 1) {
                ent.feat_ring[slot] = ent.feat_ring[slot + 1];
            }
            ent.feat_ring[WINDOW_LEN - 1] = feat;
        }
        ent.prev_vf_n = vf_n;
        ent.prev_vyaw = vyaw;
        ent.prev_y_n = y_n;
        ent.prev_dirs = dirs;
        let rig = ent.rig;

        // Gather 6 causal taps into scratch.enc_win
        for (ti, &tap) in WINDOW_TAPS.iter().enumerate() {
            let dst = ti * FRAME_FEAT_DIM;
            self.scratch.enc_win[dst..dst + FRAME_FEAT_DIM].copy_from_slice(&self.entities[entity_id].feat_ring[tap]);
        }

        // Stage-1 Base Semantic Encoder
        linear_single(&self.scratch.enc_win, &self.weights.enc_fc1, &mut self.scratch.enc_h1);
        layer_norm_single(&mut self.scratch.enc_h1, &self.weights.enc_ln1_w, &self.weights.enc_ln1_b, self.weights.dims.enc_h1);
        silu_inplace(&mut self.scratch.enc_h1, self.weights.dims.enc_h1);

        linear_single(&self.scratch.enc_h1, &self.weights.enc_fc2, &mut self.scratch.enc_h2);
        layer_norm_single(&mut self.scratch.enc_h2, &self.weights.enc_ln2_w, &self.weights.enc_ln2_b, self.weights.dims.enc_h2);
        silu_inplace(&mut self.scratch.enc_h2, self.weights.dims.enc_h2);

        linear_single(&self.scratch.enc_h2, &self.weights.enc_out, &mut self.scratch.enc_z1);

        let mut z_q = [0.0f32; MAX_LATENT_TOT];
        let levels_b = ((1u32 << spec.base_bits) - 1) as f32;
        for d in 0..spec.base_dims {
            let zc = self.scratch.enc_z1[d].tanh();
            let q = (((zc + 1.0) * 0.5) * levels_b).round_ties_even() / levels_b;
            z_q[d] = q * 2.0 - 1.0;
        }

        // Stage-2 Unblurred Current-Frame Residual Encoder (LOD-0 only!)
        if spec.res_dims > 0 && spec.res_bits > 0 {
            self.scratch.res_in[..FRAME_FEAT_DIM].copy_from_slice(&feat);
            self.scratch.res_in[FRAME_FEAT_DIM..FRAME_FEAT_DIM + z_base].copy_from_slice(&z_q[..z_base]);

            linear_single(&self.scratch.res_in, &self.weights.res_fc1, &mut self.scratch.res_h1);
            layer_norm_single(&mut self.scratch.res_h1, &self.weights.res_ln1_w, &self.weights.res_ln1_b, self.weights.dims.res_h1);
            silu_inplace(&mut self.scratch.res_h1, self.weights.dims.res_h1);

            linear_single(&self.scratch.res_h1, &self.weights.res_fc2, &mut self.scratch.res_h2);
            layer_norm_single(&mut self.scratch.res_h2, &self.weights.res_ln2_w, &self.weights.res_ln2_b, self.weights.dims.res_h2);
            silu_inplace(&mut self.scratch.res_h2, self.weights.dims.res_h2);

            linear_single(&self.scratch.res_h2, &self.weights.res_out, &mut self.scratch.res_z2);

            let levels_r = ((1u32 << spec.res_bits) - 1) as f32;
            for d in 0..spec.res_dims {
                let zc = self.scratch.res_z2[d].tanh();
                let q = (((zc + 1.0) * 0.5) * levels_r).round_ties_even() / levels_r;
                z_q[z_base + d] = q * 2.0 - 1.0;
            }
        }

        // Phase 2 Encoder-Side Residual Gating: fast 1-shot self-decode check (at age_norm = 0.0)
        if fallback_thresh_m > 0.0 {
            let h_dim = self.weights.dims.hidden_dim;
            let pm = self.weights.dims.pose_mid;
            for v in &mut self.scratch.enc_sd_in {
                *v = 0.0;
            }
            self.scratch.enc_sd_in[..z_tot].copy_from_slice(&z_q[..z_tot]);
            self.scratch.enc_sd_in[z_tot + lod as usize] = 1.0;

            linear_single(&self.scratch.enc_sd_in, &self.weights.init_h_fc1, &mut self.scratch.enc_sd_h1);
            silu_inplace(&mut self.scratch.enc_sd_h1, h_dim);
            linear_single(&self.scratch.enc_sd_h1, &self.weights.init_h_fc2, &mut self.scratch.enc_sd_h2);
            tanh_inplace(&mut self.scratch.enc_sd_h2, h_dim);

            self.scratch.enc_sd_pin[..h_dim].copy_from_slice(&self.scratch.enc_sd_h2[..h_dim]);
            self.scratch.enc_sd_pin[h_dim..h_dim + z_tot].copy_from_slice(&z_q[..z_tot]);
            self.scratch.enc_sd_pin[h_dim + z_tot] = 0.0; // age_norm = 0.0

            linear_single(&self.scratch.enc_sd_pin, &self.weights.pose_fc1, &mut self.scratch.enc_sd_pm1);
            silu_inplace(&mut self.scratch.enc_sd_pm1, pm);
            linear_single(&self.scratch.enc_sd_pm1, &self.weights.pose_fc2, &mut self.scratch.enc_sd_pm2);
            silu_add_inplace(&mut self.scratch.enc_sd_pm2, &self.scratch.enc_sd_pm1, pm);
            linear_single(&self.scratch.enc_sd_pm2, &self.weights.pose_out, &mut self.scratch.enc_sd_po);

            let y_pred = (1.05 + 1.85 * self.scratch.enc_sd_po[0].tanh()) * ll;
            let mut pred_dirs = [0.0f32; NUM_BONES * 3];
            pred_dirs.copy_from_slice(&self.scratch.enc_sd_po[1..1 + NUM_BONES * 3]);

            let mut j_pred = [0.0f32; NUM_JOINTS * 3];
            let mut j_gt = [0.0f32; NUM_JOINTS * 3];
            forward_kinematics_17(0.0, 0.0, y_pred, 0.0, &pred_dirs, &rig.bone_lengths, &mut j_pred);
            forward_kinematics_17(0.0, 0.0, ry, 0.0, &dirs, &rig.bone_lengths, &mut j_gt);

            let mut err_sum = 0.0f32;
            for j in 0..NUM_JOINTS {
                let d0 = j_pred[j * 3] - j_gt[j * 3];
                let d1 = j_pred[j * 3 + 1] - j_gt[j * 3 + 1];
                let d2 = j_pred[j * 3 + 2] - j_gt[j * 3 + 2];
                err_sum += (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
            }
            let local_mpjpe_m = err_sum / NUM_JOINTS as f32;
            if local_mpjpe_m > fallback_thresh_m {
                self.stats.pkts_fallback_emitted += 1;
                return pack_fallback_packet(
                    tick_seq, rx, rz, ryaw, y_n, vf_n, vl_n, dy_n, vyaw, &dirs, out_pkt,
                );
            }
        }

        pack_latent_packet(tick_seq, lod, rx, rz, ryaw, &z_q[..z_tot], z_base, z_res, out_pkt)
    }

    /// SIMD-Batched, Zero-Heap-Allocation Client Decode + Cross-Rig 17-Joint FK for `count` entities.
    pub fn decode_batch(
        &mut self,
        inputs: &[SldcDecodeInput],
        outputs: &mut [SldcPoseOutput],
    ) -> bool {
        let count = inputs.len();
        if count == 0 {
            return true;
        }
        if count > self.scratch.max_n || outputs.len() < count {
            return false;
        }

        let z_base = self.weights.dims.z_base;
        let z_res = self.weights.dims.z_res;
        let z_tot = self.weights.dims.latent_dim;
        let h_dim = self.weights.dims.hidden_dim;
        let hs = self.scratch.h_stride;
        let dyn_s = self.scratch.dyn_in_stride;

        self.scratch.lat_batch_pos.clear();
        self.scratch.fb_batch_pos.clear();
        self.scratch.init_batch_pos.clear();

        // STEP 0: Parse binary packets, RFC 1982 sequence gating, pack contiguous prior inputs
        for i in 0..count {
            let inp = &inputs[i];
            let eid = inp.entity_id as usize;
            if eid >= self.entities.len() {
                return false;
            }
            self.scratch.parsed[i] = None;
            self.scratch.accepted_flag[i] = 0;
            self.scratch.is_spawn_flag[i] = 0;

            let ent = &mut self.entities[eid];

            if !inp.pkt_data.is_null() && inp.pkt_len > 0 {
                let slice = unsafe { core::slice::from_raw_parts(inp.pkt_data, inp.pkt_len) };
                match unpack_packet(slice, z_base, z_res) {
                    Some(pkt) => {
                        let pkt_seq = match &pkt {
                            DecodedPacket::Latent { tick_seq, .. } => *tick_seq,
                            DecodedPacket::Fallback { tick_seq, .. } => *tick_seq,
                        };
                        if !ent.dec_initialized {
                            ent.last_seq = pkt_seq;
                            self.scratch.accepted_flag[i] = 1;
                            self.scratch.is_spawn_flag[i] = 1;
                            self.scratch.parsed[i] = Some(pkt);
                            self.stats.pkts_accepted += 1;
                            self.scratch.init_batch_pos.push(i);
                        } else {
                            let delta = seq_delta_11b(pkt_seq, ent.last_seq);
                            if delta > 0 {
                                ent.last_seq = pkt_seq;
                                self.scratch.accepted_flag[i] = 1;
                                self.scratch.parsed[i] = Some(pkt);
                                self.stats.pkts_accepted += 1;
                            } else if delta == 0 {
                                self.stats.pkts_duplicate_rejected += 1;
                            } else {
                                self.stats.pkts_reordered_rejected += 1;
                            }
                        }
                    }
                    None => {
                        self.stats.pkts_malformed_rejected += 1;
                    }
                }
            }

            let age_norm = if ent.dec_initialized {
                ent.ticks_since += 1.0;
                (ent.ticks_since / 30.0).clamp(0.0, 2.0)
            } else {
                0.0
            };
            self.scratch.age_norm_buf[i] = age_norm;

            // dyn_in row: [z_base, lod_oh(4), age_norm(1)]
            let din_off = i * dyn_s;
            self.scratch.dyn_in[din_off..din_off + z_base].copy_from_slice(&ent.z_cached[..z_base]);
            for k in 0..NUM_LODS {
                self.scratch.dyn_in[din_off + z_base + k] = 0.0;
            }
            self.scratch.dyn_in[din_off + z_base + (ent.last_lod as usize).min(NUM_LODS - 1)] = 1.0;
            self.scratch.dyn_in[din_off + z_base + NUM_LODS] = age_norm;

            let eh_off = eid * hs;
            let bh_off = i * hs;
            self.scratch.h_batch_in[bh_off..bh_off + h_dim]
                .copy_from_slice(&self.scratch.entity_h[eh_off..eh_off + h_dim]);
        }

        // STEP 1: SIMD-Batched PREDICT (Prior GRU + Velocity Head across all N)
        linear_batch(&self.scratch.dyn_in, dyn_s, &self.weights.gru_ih, &mut self.scratch.gi_buf, self.scratch.s3h, count);
        linear_batch(&self.scratch.h_batch_in, hs, &self.weights.gru_hh, &mut self.scratch.gh_buf, self.scratch.s3h, count);
        gru_fuse_batch(
            &self.scratch.gi_buf, &self.scratch.gh_buf, self.scratch.s3h,
            &self.scratch.h_batch_in, &mut self.scratch.h_batch_pred, h_dim, hs, count,
        );

        linear_batch(&self.scratch.h_batch_pred, hs, &self.weights.vel_fc1, &mut self.scratch.vel_mid_buf, self.scratch.vel_mid_stride, count);
        silu_inplace(&mut self.scratch.vel_mid_buf, count * self.scratch.vel_mid_stride);
        linear_batch(&self.scratch.vel_mid_buf, self.scratch.vel_mid_stride, &self.weights.vel_out, &mut self.scratch.vel_out_buf, self.scratch.vel_out_stride, count);

        self.scratch.h_batch_post[..count * hs].copy_from_slice(&self.scratch.h_batch_pred[..count * hs]);

        // Handle spawn handshakes (tick 0 init_h_fc1/fc2)
        for &bi in &self.scratch.init_batch_pos {
            let eid = inputs[bi].entity_id as usize;
            let ent = &mut self.entities[eid];
            ent.dec_initialized = true;
            ent.ticks_since = 0.0;
            ent.vis_ex = 0.0;
            ent.vis_ez = 0.0;
            ent.vis_eyaw = 0.0;

            if let Some(pkt) = &self.scratch.parsed[bi] {
                match pkt {
                    DecodedPacket::Latent { lod, x, z, yaw, z_q, .. } => {
                        ent.last_lod = *lod;
                        ent.z_cached = *z_q;
                        ent.x_sim = *x;
                        ent.z_sim = *z;
                        ent.yaw_sim = *yaw;
                        ent.fb_w = 0.0;

                        for v in &mut self.scratch.enc_sd_in { *v = 0.0; }
                        self.scratch.enc_sd_in[..z_tot].copy_from_slice(&z_q[..z_tot]);
                        self.scratch.enc_sd_in[z_tot + (*lod as usize).min(NUM_LODS - 1)] = 1.0;
                        linear_single(&self.scratch.enc_sd_in, &self.weights.init_h_fc1, &mut self.scratch.enc_sd_h1);
                        silu_inplace(&mut self.scratch.enc_sd_h1, h_dim);
                        linear_single(&self.scratch.enc_sd_h1, &self.weights.init_h_fc2, &mut self.scratch.enc_sd_h2);
                        tanh_inplace(&mut self.scratch.enc_sd_h2, h_dim);
                        self.scratch.h_batch_post[bi * hs..bi * hs + h_dim]
                            .copy_from_slice(&self.scratch.enc_sd_h2[..h_dim]);
                    }
                    DecodedPacket::Fallback { x, z, yaw, y_norm, vf_norm, vl_norm, vyaw, bone_dirs, .. } => {
                        self.stats.pkts_fallback_received += 1;
                        ent.last_lod = 0;
                        ent.x_sim = *x;
                        ent.z_sim = *z;
                        ent.yaw_sim = *yaw;
                        ent.fb_w = 1.0;
                        ent.fb_y_hold = *y_norm;
                        ent.fb_vf_hold = *vf_norm;
                        ent.fb_vl_hold = *vl_norm;
                        ent.fb_vyaw_hold = *vyaw;
                        ent.fb_dirs_hold = *bone_dirs;
                        self.scratch.h_batch_pred[bi * hs..bi * hs + h_dim].fill(0.0);
                        self.scratch.fb_batch_pos.push(bi);
                    }
                }
            }
        }

        // STEP 2: Integrate root prior kinematics & gather arriving packets
        for i in 0..count {
            if self.scratch.is_spawn_flag[i] != 0 {
                continue;
            }
            let eid = inputs[i].entity_id as usize;
            let ent = &mut self.entities[eid];
            if !ent.dec_initialized {
                continue;
            }
            let ll = ent.rig.leg_len;

            let vo = i * self.scratch.vel_out_stride;
            let vf_n = 8.5 * (self.scratch.vel_out_buf[vo] / 4.0).tanh();
            let vl_n = 7.5 * (self.scratch.vel_out_buf[vo + 1] / 4.0).tanh();
            let vyaw_p = 6.5 * (self.scratch.vel_out_buf[vo + 2] / 3.0).tanh();

            let fw = ent.fb_w;
            let vf_eff = (vf_n * (1.0 - fw) + ent.fb_vf_hold * fw) * ll;
            let vl_eff = (vl_n * (1.0 - fw) + ent.fb_vl_hold * fw) * ll;
            let vyaw_eff = vyaw_p * (1.0 - fw) + ent.fb_vyaw_hold * fw;

            let yaw_pred = wrap_angle(ent.yaw_sim + vyaw_eff * DT);
            let sy = yaw_pred.sin();
            let cy = yaw_pred.cos();
            let x_pred = ent.x_sim + (vf_eff * sy + vl_eff * cy) * DT;
            let z_pred = ent.z_sim + (vf_eff * cy - vl_eff * sy) * DT;

            let x_vis_pre = x_pred + ent.vis_ex * ERR_DECAY;
            let z_vis_pre = z_pred + ent.vis_ez * ERR_DECAY;
            let yaw_vis_pre = wrap_angle(yaw_pred + ent.vis_eyaw * ERR_DECAY);

            if let Some(pkt) = &self.scratch.parsed[i] {
                ent.ticks_since = 0.0;
                let (ax, az, ayaw) = match pkt {
                    DecodedPacket::Latent { lod, x, z, yaw, z_q, .. } => {
                        ent.last_lod = *lod;
                        ent.z_cached = *z_q;
                        ent.fb_w *= 0.35;
                        self.scratch.lat_batch_pos.push(i);
                        (*x, *z, *yaw)
                    }
                    DecodedPacket::Fallback { x, z, yaw, y_norm, vf_norm, vl_norm, vyaw, bone_dirs, .. } => {
                        self.stats.pkts_fallback_received += 1;
                        ent.fb_w = 1.0;
                        ent.fb_y_hold = *y_norm;
                        ent.fb_vf_hold = *vf_norm;
                        ent.fb_vl_hold = *vl_norm;
                        ent.fb_vyaw_hold = *vyaw;
                        ent.fb_dirs_hold = *bone_dirs;
                        self.scratch.fb_batch_pos.push(i);
                        (*x, *z, *yaw)
                    }
                };
                ent.x_sim = ax;
                ent.z_sim = az;
                ent.yaw_sim = ayaw;

                let nex = x_vis_pre - ax;
                let nez = z_vis_pre - az;
                let ney = wrap_angle(yaw_vis_pre - ayaw);
                let emag = (nex * nex + nez * nez + 1e-8).sqrt();
                let bk = 0.55 * ((emag - SNAP_THRESH) / 0.25).clamp(0.0, 1.0);
                let yk = 0.55 * ((ney.abs() - 0.08) / 0.35).clamp(0.0, 1.0);
                ent.vis_ex = nex * bk;
                ent.vis_ez = nez * bk;
                ent.vis_eyaw = ney * yk;
            } else {
                ent.x_sim = x_pred;
                ent.z_sim = z_pred;
                ent.yaw_sim = yaw_pred;
                ent.vis_ex *= ERR_DECAY;
                ent.vis_ez *= ERR_DECAY;
                ent.vis_eyaw *= ERR_DECAY;
                ent.fb_w *= 0.75;
            }
        }

        // STEP 3A: SIMD-Batched Latent Assimilation
        let n_lat = self.scratch.lat_batch_pos.len();
        if n_lat > 0 {
            let ain_s = self.scratch.assim_in_stride;
            for (k, &bi) in self.scratch.lat_batch_pos.iter().enumerate() {
                let dst = k * ain_s;
                let hsrc = bi * hs;
                self.scratch.assim_in[dst..dst + h_dim]
                    .copy_from_slice(&self.scratch.h_batch_pred[hsrc..hsrc + h_dim]);
                self.scratch.assim_h_pred[k * hs..k * hs + h_dim]
                    .copy_from_slice(&self.scratch.h_batch_pred[hsrc..hsrc + h_dim]);
                if let Some(DecodedPacket::Latent { lod, z_q, .. }) = &self.scratch.parsed[bi] {
                    self.scratch.assim_in[dst + h_dim..dst + h_dim + z_tot].copy_from_slice(&z_q[..z_tot]);
                    for m in 0..NUM_LODS {
                        self.scratch.assim_in[dst + h_dim + z_tot + m] = 0.0;
                    }
                    self.scratch.assim_in[dst + h_dim + z_tot + (*lod as usize).min(NUM_LODS - 1)] = 1.0;
                    self.scratch.assim_in[dst + h_dim + z_tot + NUM_LODS] = self.scratch.age_norm_buf[bi];
                }
            }
            linear_batch(&self.scratch.assim_in, ain_s, &self.weights.assim_fc1, &mut self.scratch.assim_mid, self.scratch.assim_mid_stride, n_lat);
            silu_inplace(&mut self.scratch.assim_mid, n_lat * self.scratch.assim_mid_stride);
            linear_batch(&self.scratch.assim_mid, self.scratch.assim_mid_stride, &self.weights.assim_delta, &mut self.scratch.assim_dh, hs, n_lat);
            linear_batch(&self.scratch.assim_mid, self.scratch.assim_mid_stride, &self.weights.assim_gate, &mut self.scratch.assim_g, hs, n_lat);
            gated_assim_batch(
                &self.scratch.assim_h_pred, &self.scratch.assim_dh, &self.scratch.assim_g,
                &mut self.scratch.assim_h_out, h_dim, hs, n_lat,
            );
            for (k, &bi) in self.scratch.lat_batch_pos.iter().enumerate() {
                self.scratch.h_batch_post[bi * hs..bi * hs + h_dim]
                    .copy_from_slice(&self.scratch.assim_h_out[k * hs..k * hs + h_dim]);
            }
        }

        // STEP 3B: SIMD-Batched OOD Fallback Keyframe Assimilation
        let n_fb = self.scratch.fb_batch_pos.len();
        if n_fb > 0 {
            let fbin_s = self.scratch.fb_in_stride;
            for (k, &bi) in self.scratch.fb_batch_pos.iter().enumerate() {
                let dst = k * fbin_s;
                let hsrc = bi * hs;
                self.scratch.fb_in[dst..dst + h_dim]
                    .copy_from_slice(&self.scratch.h_batch_pred[hsrc..hsrc + h_dim]);
                self.scratch.fb_h_pred[k * hs..k * hs + h_dim]
                    .copy_from_slice(&self.scratch.h_batch_pred[hsrc..hsrc + h_dim]);
                if let Some(DecodedPacket::Fallback { y_norm, vf_norm, vl_norm, vyaw, bone_dirs, .. }) = &self.scratch.parsed[bi] {
                    self.scratch.fb_in[dst + h_dim] = (*y_norm - 1.05).clamp(-1.5, 2.5);
                    self.scratch.fb_in[dst + h_dim + 1] = (*vf_norm / 6.5).clamp(-2.5, 2.5);
                    self.scratch.fb_in[dst + h_dim + 2] = (*vl_norm / 6.5).clamp(-2.5, 2.5);
                    self.scratch.fb_in[dst + h_dim + 3] = (*vyaw / 3.0).clamp(-2.5, 2.5);
                    self.scratch.fb_in[dst + h_dim + 4..dst + h_dim + 4 + NUM_BONES * 3].copy_from_slice(bone_dirs);
                }
            }
            linear_batch(&self.scratch.fb_in, fbin_s, &self.weights.fb_fc1, &mut self.scratch.fb_mid, self.scratch.assim_mid_stride, n_fb);
            silu_inplace(&mut self.scratch.fb_mid, n_fb * self.scratch.assim_mid_stride);
            linear_batch(&self.scratch.fb_mid, self.scratch.assim_mid_stride, &self.weights.fb_delta, &mut self.scratch.fb_dh, hs, n_fb);
            linear_batch(&self.scratch.fb_mid, self.scratch.assim_mid_stride, &self.weights.fb_gate, &mut self.scratch.fb_g, hs, n_fb);
            gated_assim_batch(
                &self.scratch.fb_h_pred, &self.scratch.fb_dh, &self.scratch.fb_g,
                &mut self.scratch.fb_h_out, h_dim, hs, n_fb,
            );
            for (k, &bi) in self.scratch.fb_batch_pos.iter().enumerate() {
                self.scratch.h_batch_post[bi * hs..bi * hs + h_dim]
                    .copy_from_slice(&self.scratch.fb_h_out[k * hs..k * hs + h_dim]);
            }
        }

        // STEP 4: SIMD-Batched Age-Aware 2-Layer Residual-Skip Pose Synthesis + Cross-Rig 17-Joint FK
        let pis = self.scratch.pose_in_stride;
        let pms = self.scratch.pose_mid_stride;
        for i in 0..count {
            let eid = inputs[i].entity_id as usize;
            let ent = &self.entities[eid];
            let dst = i * pis;
            self.scratch.pose_in_buf[dst..dst + h_dim]
                .copy_from_slice(&self.scratch.h_batch_post[i * hs..i * hs + h_dim]);
            self.scratch.pose_in_buf[dst + h_dim..dst + h_dim + z_tot]
                .copy_from_slice(&ent.z_cached[..z_tot]);
            self.scratch.pose_in_buf[dst + h_dim + z_tot] = (ent.ticks_since / 30.0).clamp(0.0, 2.0);
        }
        linear_batch(&self.scratch.pose_in_buf, pis, &self.weights.pose_fc1, &mut self.scratch.pose_mid1_buf, pms, count);
        silu_inplace(&mut self.scratch.pose_mid1_buf, count * pms);
        linear_batch(&self.scratch.pose_mid1_buf, pms, &self.weights.pose_fc2, &mut self.scratch.pose_mid2_buf, pms, count);
        silu_add_inplace(&mut self.scratch.pose_mid2_buf, &self.scratch.pose_mid1_buf, count * pms);
        linear_batch(&self.scratch.pose_mid2_buf, pms, &self.weights.pose_out, &mut self.scratch.pose_out_buf, self.scratch.pose_out_stride, count);

        for i in 0..count {
            let eid = inputs[i].entity_id as usize;
            self.scratch.entity_h[eid * hs..eid * hs + h_dim]
                .copy_from_slice(&self.scratch.h_batch_post[i * hs..i * hs + h_dim]);

            let ent = &mut self.entities[eid];
            let ll = ent.rig.leg_len;
            let po = i * self.scratch.pose_out_stride;

            let yn_p = 1.05 + 1.85 * self.scratch.pose_out_buf[po].tanh();
            let fw = ent.fb_w;
            let yn_eff = yn_p * (1.0 - fw) + ent.fb_y_hold * fw;
            let root_y = yn_eff * ll;

            let mut dirs_eff = [0.0f32; NUM_BONES * 3];
            for b in 0..NUM_BONES {
                let d0 = self.scratch.pose_out_buf[po + 1 + b * 3];
                let d1 = self.scratch.pose_out_buf[po + 1 + b * 3 + 1];
                let d2 = self.scratch.pose_out_buf[po + 1 + b * 3 + 2];
                let inv_p = 1.0 / (d0 * d0 + d1 * d1 + d2 * d2).sqrt().max(1e-6);
                let m0 = (d0 * inv_p) * (1.0 - fw) + ent.fb_dirs_hold[b * 3] * fw;
                let m1 = (d1 * inv_p) * (1.0 - fw) + ent.fb_dirs_hold[b * 3 + 1] * fw;
                let m2 = (d2 * inv_p) * (1.0 - fw) + ent.fb_dirs_hold[b * 3 + 2] * fw;
                let inv_m = 1.0 / (m0 * m0 + m1 * m1 + m2 * m2).sqrt().max(1e-6);
                dirs_eff[b * 3] = m0 * inv_m;
                dirs_eff[b * 3 + 1] = m1 * inv_m;
                dirs_eff[b * 3 + 2] = m2 * inv_m;
            }

            let c_l = 1.0 / (1.0 + (-self.scratch.pose_out_buf[po + 1 + NUM_BONES * 3]).exp());
            let c_r = 1.0 / (1.0 + (-self.scratch.pose_out_buf[po + 2 + NUM_BONES * 3]).exp());

            let root_x = ent.x_sim + ent.vis_ex;
            let root_z = ent.z_sim + ent.vis_ez;
            let root_yaw = wrap_angle(ent.yaw_sim + ent.vis_eyaw);

            let out = &mut outputs[i];
            out.root_x = root_x;
            out.root_z = root_z;
            out.root_y = root_y;
            out.root_yaw = root_yaw;
            out.bone_dirs = dirs_eff;
            out.used_fallback = if fw > 0.5 { 1 } else { 0 };
            out.pkt_accepted = self.scratch.accepted_flag[i];

            forward_kinematics_17(
                root_x, root_z, root_y, root_yaw,
                &dirs_eff, &ent.rig.bone_lengths, &mut out.joints,
            );

            // Closed-Form Analytical Contact-Locked 2-Bone Leg IK (bit-exact with PyTorch!)
            if self.enable_contact_ik && ent.dec_initialized {
                let legs: [(usize, usize, usize, usize, usize, usize, f32); 2] = [
                    (11, 12, 13, 11, 12, 0, c_l),
                    (14, 15, 16, 14, 15, 1, c_r),
                ];
                if !ent.ik_initialized {
                    ent.ik_initialized = true;
                    ent.leg_pin[0] = [out.joints[13 * 3], out.joints[13 * 3 + 1], out.joints[13 * 3 + 2]];
                    ent.leg_pin[1] = [out.joints[16 * 3], out.joints[16 * 3 + 1], out.joints[16 * 3 + 2]];
                    ent.leg_lock = [0.0, 0.0];
                } else {
                    let cy = root_yaw.cos();
                    let sy = root_yaw.sin();
                    for &(hip_i, knee_i, foot_i, bt, bs, ci, c_prob) in &legs {
                        let hx = out.joints[hip_i * 3];
                        let hy = out.joints[hip_i * 3 + 1];
                        let hz = out.joints[hip_i * 3 + 2];
                        let kx = out.joints[knee_i * 3];
                        let ky = out.joints[knee_i * 3 + 1];
                        let kz = out.joints[knee_i * 3 + 2];
                        let fx = out.joints[foot_i * 3];
                        let fy = out.joints[foot_i * 3 + 1];
                        let fz = out.joints[foot_i * 3 + 2];

                        let stance = ((c_prob - 0.40) / 0.28).clamp(0.0, 1.0) * (1.0 - fw);
                        let dx = fx - ent.leg_pin[ci][0];
                        let dy = fy - ent.leg_pin[ci][1];
                        let dz = fz - ent.leg_pin[ci][2];
                        let dist_pin = (dx * dx + dy * dy + dz * dz + 1e-12).sqrt();

                        if ent.leg_lock[ci] < 0.05 {
                            ent.leg_pin[ci] = [fx, fy, fz];
                        } else {
                            let a_xz = 0.04 + 0.25 * ((dist_pin - 0.14) / 0.25).clamp(0.0, 1.0);
                            let a_y = 0.15;
                            ent.leg_pin[ci][0] += a_xz * (fx - ent.leg_pin[ci][0]);
                            ent.leg_pin[ci][2] += a_xz * (fz - ent.leg_pin[ci][2]);
                            ent.leg_pin[ci][1] += a_y * (fy.max(0.03) - ent.leg_pin[ci][1]);
                        }

                        let rate = if stance > ent.leg_lock[ci] { 0.70 } else { 0.50 };
                        ent.leg_lock[ci] += rate * (stance - ent.leg_lock[ci]);
                        let guard = (1.0 - (dist_pin - 0.24).max(0.0) / 0.22).clamp(0.0, 1.0);
                        let w_eff = ent.leg_lock[ci] * guard;

                        if w_eff > 1e-4 {
                            let tx = fx + w_eff * (ent.leg_pin[ci][0] - fx);
                            let ty = fy + w_eff * (ent.leg_pin[ci][1] - fy);
                            let tz = fz + w_eff * (ent.leg_pin[ci][2] - fz);
                            let vx = tx - hx;
                            let vy = ty - hy;
                            let vz = tz - hz;
                            let d_raw = (vx * vx + vy * vy + vz * vz).sqrt();
                            if d_raw > 1e-6 {
                                let l1 = ent.rig.bone_lengths[bt];
                                let l2 = ent.rig.bone_lengths[bs];
                                let inv_d = 1.0 / d_raw;
                                let ux = vx * inv_d;
                                let uy = vy * inv_d;
                                let uz = vz * inv_d;
                                let d = d_raw.clamp((l1 - l2).abs() + 0.02, (l1 + l2) * 0.996);

                                let krx = kx - hx;
                                let kry = ky - hy;
                                let krz = kz - hz;
                                let dot_ku = krx * ux + kry * uy + krz * uz;
                                let mut px = krx - dot_ku * ux;
                                let mut py = kry - dot_ku * uy;
                                let mut pz = krz - dot_ku * uz;
                                let mut pn = (px * px + py * py + pz * pz).sqrt();
                                if pn < 1e-4 {
                                    let dot_fu = sy * ux + cy * uz;
                                    px = sy - dot_fu * ux;
                                    py = -dot_fu * uy;
                                    pz = cy - dot_fu * uz;
                                    pn = (px * px + py * py + pz * pz).sqrt();
                                }
                                let inv_pn = 1.0 / pn.max(1e-6);
                                let nx = px * inv_pn;
                                let ny = py * inv_pn;
                                let nz = pz * inv_pn;

                                let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
                                let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();

                                let knx = hx + (l1 * cos_a) * ux + (l1 * sin_a) * nx;
                                let kny = hy + (l1 * cos_a) * uy + (l1 * sin_a) * ny;
                                let knz = hz + (l1 * cos_a) * uz + (l1 * sin_a) * nz;
                                let fnx = hx + d * ux;
                                let fny = hy + d * uy;
                                let fnz = hz + d * uz;

                                out.joints[knee_i * 3] = knx;
                                out.joints[knee_i * 3 + 1] = kny;
                                out.joints[knee_i * 3 + 2] = knz;
                                out.joints[foot_i * 3] = fnx;
                                out.joints[foot_i * 3 + 1] = fny;
                                out.joints[foot_i * 3 + 2] = fnz;

                                let inv_l1 = 1.0 / l1.max(1e-6);
                                let twx = (knx - hx) * inv_l1;
                                let twy = (kny - hy) * inv_l1;
                                let twz = (knz - hz) * inv_l1;
                                out.bone_dirs[bt * 3] = twx * cy - twz * sy;
                                out.bone_dirs[bt * 3 + 1] = twy;
                                out.bone_dirs[bt * 3 + 2] = twx * sy + twz * cy;

                                let inv_l2 = 1.0 / l2.max(1e-6);
                                let swx = (fnx - knx) * inv_l2;
                                let swy = (fny - kny) * inv_l2;
                                let swz = (fnz - knz) * inv_l2;
                                out.bone_dirs[bs * 3] = swx * cy - swz * sy;
                                out.bone_dirs[bs * 3 + 1] = swy;
                                out.bone_dirs[bs * 3 + 2] = swx * sy + swz * cy;
                            }
                        }
                    }
                }
            }
        }

        true
    }
}
