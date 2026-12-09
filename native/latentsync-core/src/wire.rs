//! Versioned, Endian-Safe Binary Wire Protocol (v2 — 4-Tier Hierarchical 2-Stage Residual FSQ).
//! Bit-exact match to `src/wire_v2.py`.

pub const WIRE_VERSION: u8 = 2;
pub const NUM_JOINTS: usize = 17;
pub const NUM_BONES: usize = 16;
pub const NUM_LODS: usize = 4;
pub const MAX_LATENT_TOT: usize = 32;
pub const SEQ_BITS: u32 = 11;
pub const SEQ_MASK: u16 = (1 << SEQ_BITS) - 1; // 2047
pub const FALLBACK_TOTAL_BYTES: usize = 45;
pub const CELL_HALF: f32 = 50.0;

#[derive(Clone, Copy, Debug)]
pub struct LodWireSpec {
    pub lod: u8,
    pub base_dims: usize,
    pub base_bits: u8,
    pub res_dims: usize,
    pub res_bits: u8,
    pub x_bits: u8,
    pub z_bits: u8,
    pub yaw_bits: u8,
}

impl LodWireSpec {
    pub fn for_lod(lod: u8, z_base: usize, z_res: usize) -> Option<Self> {
        match lod {
            0 => Some(Self {
                lod: 0, base_dims: z_base, base_bits: 4,
                res_dims: z_res, res_bits: if z_res > 0 { 4 } else { 0 },
                x_bits: 14, z_bits: 14, yaw_bits: 10,
            }),
            1 => Some(Self {
                lod: 1, base_dims: z_base, base_bits: 4,
                res_dims: 0, res_bits: 0,
                x_bits: 14, z_bits: 14, yaw_bits: 10,
            }),
            2 => Some(Self {
                lod: 2, base_dims: z_base.min(10), base_bits: 3,
                res_dims: 0, res_bits: 0,
                x_bits: 13, z_bits: 13, yaw_bits: 8,
            }),
            3 => Some(Self {
                lod: 3, base_dims: z_base.min(4), base_bits: 3,
                res_dims: 0, res_bits: 0,
                x_bits: 10, z_bits: 10, yaw_bits: 8,
            }),
            _ => None,
        }
    }

    pub fn total_bytes(&self) -> usize {
        let bits = 16
            + self.x_bits as usize
            + self.z_bits as usize
            + self.yaw_bits as usize
            + self.base_dims * self.base_bits as usize
            + self.res_dims * self.res_bits as usize;
        (bits + 7) / 8
    }
}

/// RFC 1982 wrap-safe signed 11-bit sequence delta in [-1024, +1023].
#[inline(always)]
pub fn seq_delta_11b(new_seq: u16, old_seq: u16) -> i16 {
    let d = (new_seq.wrapping_sub(old_seq)) & SEQ_MASK;
    if d >= (1 << (SEQ_BITS - 1)) {
        (d as i16) - (1 << SEQ_BITS)
    } else {
        d as i16
    }
}

struct BitWriter<'a> {
    buf: &'a mut [u8],
    bit_pos: usize,
}

impl<'a> BitWriter<'a> {
    #[inline]
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }

    #[inline]
    fn push(&mut self, val: u32, nbits: u8) {
        let n = nbits as usize;
        for i in (0..n).rev() {
            let b = ((val >> i) & 1) as u8;
            if b != 0 {
                self.buf[self.bit_pos >> 3] |= 1 << (7 - (self.bit_pos & 7));
            }
            self.bit_pos += 1;
        }
    }
}

struct BitReader<'a> {
    buf: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }

    #[inline]
    fn pop(&mut self, nbits: u8) -> u32 {
        let mut val: u32 = 0;
        for _ in 0..nbits {
            let b = (self.buf[self.bit_pos >> 3] >> (7 - (self.bit_pos & 7))) & 1;
            val = (val << 1) | (b as u32);
            self.bit_pos += 1;
        }
        val
    }
}

#[inline]
fn round_half_even(x: f32) -> i32 {
    x.round_ties_even() as i32
}

#[inline]
fn q_int(val: f32, vmin: f32, vmax: f32, bits: u8) -> u32 {
    let levels = ((1u32 << bits) - 1) as f32;
    let u = ((val - vmin) / (vmax - vmin)).clamp(0.0, 1.0);
    round_half_even(u * levels).clamp(0, (1i32 << bits) - 1) as u32
}

#[inline]
fn deq_f32(q: u32, vmin: f32, vmax: f32, bits: u8) -> f32 {
    let levels = ((1u32 << bits) - 1) as f32;
    vmin + (q as f32 / levels) * (vmax - vmin)
}

#[inline]
fn q_yaw(yaw: f32, bits: u8) -> u32 {
    let levels = 1u32 << bits;
    let tau = core::f32::consts::TAU;
    let pi = core::f32::consts::PI;
    let u = ((yaw + pi).rem_euclid(tau)) / tau;
    ((u * levels as f32 + 0.5).floor() as u32) % levels
}

#[inline]
fn deq_yaw(q: u32, bits: u8) -> f32 {
    let levels = (1u32 << bits) as f32;
    (q as f32 / levels) * core::f32::consts::TAU - core::f32::consts::PI
}

/// Octahedral encode unit 3D vector -> [-1, 1]^2.
#[inline]
pub fn oct_encode(vx: f32, vy: f32, vz: f32) -> (f32, f32) {
    let l1 = (vx.abs() + vy.abs() + vz.abs()).max(1e-8);
    let px = vx / l1;
    let py = vy / l1;
    if vz < 0.0 {
        let sx = if px >= 0.0 { 1.0 } else { -1.0 };
        let sy = if py >= 0.0 { 1.0 } else { -1.0 };
        ((1.0 - py.abs()) * sx, (1.0 - px.abs()) * sy)
    } else {
        (px, py)
    }
}

/// Octahedral decode [-1, 1]^2 -> unit 3D vector.
#[inline]
pub fn oct_decode(ox: f32, oy: f32) -> [f32; 3] {
    let z = 1.0 - ox.abs() - oy.abs();
    let t = (-z).max(0.0);
    let x = ox + if ox >= 0.0 { -t } else { t };
    let y = oy + if oy >= 0.0 { -t } else { t };
    let inv = 1.0 / (x * x + y * y + z * z).sqrt().max(1e-8);
    [x * inv, y * inv, z * inv]
}

#[derive(Clone, Debug)]
pub enum DecodedPacket {
    Latent {
        lod: u8,
        tick_seq: u16,
        x: f32,
        z: f32,
        yaw: f32,
        z_q: [f32; MAX_LATENT_TOT], // Fixed-size stack buffer (zero heap alloc!)
    },
    Fallback {
        tick_seq: u16,
        x: f32,
        z: f32,
        yaw: f32,
        y_norm: f32,
        vf_norm: f32,
        vl_norm: f32,
        vy_norm: f32,
        vyaw: f32,
        bone_dirs: [f32; NUM_BONES * 3],
    },
}

#[allow(clippy::too_many_arguments)]
pub fn pack_latent_packet(
    tick_seq: u16,
    lod: u8,
    x: f32,
    z: f32,
    yaw: f32,
    z_q: &[f32],
    z_base: usize,
    z_res: usize,
    out_buf: &mut [u8],
) -> Option<usize> {
    let spec = LodWireSpec::for_lod(lod, z_base, z_res)?;
    let total = spec.total_bytes();
    if out_buf.len() < total {
        return None;
    }
    for b in out_buf[..total].iter_mut() {
        *b = 0;
    }
    let hdr: u16 = ((WIRE_VERSION as u16) & 0x3)
        | (0 << 2)
        | (((lod as u16) & 0x3) << 3)
        | ((tick_seq & SEQ_MASK) << 5);
    out_buf[0] = (hdr & 0xFF) as u8;
    out_buf[1] = (hdr >> 8) as u8;

    let mut bw = BitWriter::new(&mut out_buf[2..total]);
    bw.push(q_int(x, -CELL_HALF, CELL_HALF, spec.x_bits), spec.x_bits);
    bw.push(q_int(z, -CELL_HALF, CELL_HALF, spec.z_bits), spec.z_bits);
    bw.push(q_yaw(yaw, spec.yaw_bits), spec.yaw_bits);

    let levels_b = ((1u32 << spec.base_bits) - 1) as f32;
    let max_qb = (1i32 << spec.base_bits) - 1;
    for d in 0..spec.base_dims {
        let u = ((z_q[d] + 1.0) * 0.5).clamp(0.0, 1.0);
        let q = round_half_even(u * levels_b).clamp(0, max_qb) as u32;
        bw.push(q, spec.base_bits);
    }

    if spec.res_dims > 0 && spec.res_bits > 0 {
        let levels_r = ((1u32 << spec.res_bits) - 1) as f32;
        let max_qr = (1i32 << spec.res_bits) - 1;
        for d in 0..spec.res_dims {
            let u = ((z_q[z_base + d] + 1.0) * 0.5).clamp(0.0, 1.0);
            let q = round_half_even(u * levels_r).clamp(0, max_qr) as u32;
            bw.push(q, spec.res_bits);
        }
    }
    Some(total)
}

#[allow(clippy::too_many_arguments)]
pub fn pack_fallback_packet(
    tick_seq: u16,
    x: f32,
    z: f32,
    yaw: f32,
    y_norm: f32,
    vf_norm: f32,
    vl_norm: f32,
    vy_norm: f32,
    vyaw: f32,
    bone_dirs: &[f32; NUM_BONES * 3],
    out_buf: &mut [u8],
) -> Option<usize> {
    if out_buf.len() < FALLBACK_TOTAL_BYTES {
        return None;
    }
    for b in out_buf[..FALLBACK_TOTAL_BYTES].iter_mut() {
        *b = 0;
    }
    let hdr: u16 = ((WIRE_VERSION as u16) & 0x3) | (1 << 2) | ((tick_seq & SEQ_MASK) << 5);
    out_buf[0] = (hdr & 0xFF) as u8;
    out_buf[1] = (hdr >> 8) as u8;

    let mut bw = BitWriter::new(&mut out_buf[2..FALLBACK_TOTAL_BYTES]);
    bw.push(q_int(x, -CELL_HALF, CELL_HALF, 14), 14);
    bw.push(q_int(z, -CELL_HALF, CELL_HALF, 14), 14);
    bw.push(q_yaw(yaw, 10), 10);
    bw.push(q_int(y_norm, -0.2, 3.2, 10), 10);
    bw.push(q_int(vf_norm, -9.0, 9.0, 10), 10);
    bw.push(q_int(vl_norm, -9.0, 9.0, 10), 10);
    bw.push(q_int(vy_norm, -8.0, 8.0, 8), 8);
    bw.push(q_int(vyaw, -8.0, 8.0, 8), 8);
    for b in 0..NUM_BONES {
        let (ox, oy) = oct_encode(bone_dirs[b * 3], bone_dirs[b * 3 + 1], bone_dirs[b * 3 + 2]);
        bw.push(q_int(ox, -1.0, 1.0, 8), 8);
        bw.push(q_int(oy, -1.0, 1.0, 8), 8);
    }
    Some(FALLBACK_TOTAL_BYTES)
}

pub fn unpack_packet(pkt: &[u8], z_base: usize, z_res: usize) -> Option<DecodedPacket> {
    if pkt.len() < 2 {
        return None;
    }
    let hdr = u16::from_le_bytes([pkt[0], pkt[1]]);
    let ver = (hdr & 0x3) as u8;
    if ver != WIRE_VERSION {
        return None;
    }
    let is_fallback = ((hdr >> 2) & 1) != 0;
    let lod = ((hdr >> 3) & 0x3) as u8;
    let tick_seq = (hdr >> 5) & SEQ_MASK;

    let mut br = BitReader::new(&pkt[2..]);
    if !is_fallback {
        let spec = LodWireSpec::for_lod(lod, z_base, z_res)?;
        if pkt.len() < spec.total_bytes() {
            return None;
        }
        let x = deq_f32(br.pop(spec.x_bits), -CELL_HALF, CELL_HALF, spec.x_bits);
        let z = deq_f32(br.pop(spec.z_bits), -CELL_HALF, CELL_HALF, spec.z_bits);
        let yaw = deq_yaw(br.pop(spec.yaw_bits), spec.yaw_bits);

        let mut z_q = [0.0f32; MAX_LATENT_TOT];
        let levels_b = ((1u32 << spec.base_bits) - 1) as f32;
        for d in 0..spec.base_dims {
            let q = br.pop(spec.base_bits);
            z_q[d] = (q as f32 / levels_b) * 2.0 - 1.0;
        }
        if spec.res_dims > 0 && spec.res_bits > 0 {
            let levels_r = ((1u32 << spec.res_bits) - 1) as f32;
            for d in 0..spec.res_dims {
                let q = br.pop(spec.res_bits);
                z_q[z_base + d] = (q as f32 / levels_r) * 2.0 - 1.0;
            }
        }
        Some(DecodedPacket::Latent { lod, tick_seq, x, z, yaw, z_q })
    } else {
        if pkt.len() < FALLBACK_TOTAL_BYTES {
            return None;
        }
        let x = deq_f32(br.pop(14), -CELL_HALF, CELL_HALF, 14);
        let z = deq_f32(br.pop(14), -CELL_HALF, CELL_HALF, 14);
        let yaw = deq_yaw(br.pop(10), 10);
        let y_norm = deq_f32(br.pop(10), -0.2, 3.2, 10);
        let vf_norm = deq_f32(br.pop(10), -9.0, 9.0, 10);
        let vl_norm = deq_f32(br.pop(10), -9.0, 9.0, 10);
        let vy_norm = deq_f32(br.pop(8), -8.0, 8.0, 8);
        let vyaw = deq_f32(br.pop(8), -8.0, 8.0, 8);
        let mut bone_dirs = [0.0f32; NUM_BONES * 3];
        for b in 0..NUM_BONES {
            let ox = deq_f32(br.pop(8), -1.0, 1.0, 8);
            let oy = deq_f32(br.pop(8), -1.0, 1.0, 8);
            let v = oct_decode(ox, oy);
            bone_dirs[b * 3] = v[0];
            bone_dirs[b * 3 + 1] = v[1];
            bone_dirs[b * 3 + 2] = v[2];
        }
        Some(DecodedPacket::Fallback {
            tick_seq, x, z, yaw, y_norm, vf_norm, vl_norm, vy_norm, vyaw, bone_dirs,
        })
    }
}
