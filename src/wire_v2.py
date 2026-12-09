"""
Phase 2 & 4: Production Binary Wire Protocol (v2 — 4-Tier Hierarchical 2-Stage Residual FSQ)
& Adversarial Network Impairment Simulator.

Binary Packet Format (Little-Endian, Versioned, Endian-Safe):
  Bytes 0..2: uint16 LE Header:
      bits [0..1]   (2b): protocol version = 2
      bit  [2]      (1b): is_fallback (0 = SLDC semantic latent, 1 = OOD octahedral keyframe)
      bits [3..4]   (2b): lod tier (0 = Hero-HQ 2-Stage ResFSQ, 1 = Hero-Base, 2 = Mid, 3 = Far)
      bits [5..15] (11b): tick_seq (0..2047, wrap-safe RFC 1982 signed delta, 68.2s @ 30Hz)

  Bytes 2+: Bit-packed Payload (MSB-first within bytes):
    If is_fallback == 0 (Semantic Latent, for Z_base=16, Z_res=16):
      - Anchor: x (14/14/13/10b), z (14/14/13/10b), yaw (10/10/8/8b)
      - Stage-1 Base FSQ Latent: base_dims * base_bits
      - Stage-2 Residual FSQ Latent (LOD-0 only): res_dims * res_bits
      Exact total wire sizes (for Z_base=16, Z_res=16):
        * LOD-0 Hero-HQ:   16b hdr + 38b anc + 16*4b base + 16*4b res = 182b -> 23 B wire (21 B pay, 1.68k @10Hz)
        * LOD-1 Hero-Base: 16b hdr + 38b anc + 16*4b base             = 118b -> 15 B wire (13 B pay, 1.04k @10Hz)
        * LOD-2 Mid Crowd: 16b hdr + 34b anc + 10*3b base             =  80b -> 10 B wire ( 8 B pay, 0.64k @10Hz)
        * LOD-3 Far Crowd: 16b hdr + 28b anc +  4*3b base             =  56b ->  7 B wire ( 5 B pay, 0.40k @10Hz)

    If is_fallback == 1 (OOD Fallback Keyframe):
      - Anchor: x (14b), z (14b), yaw (10b), y_norm (10b) = 48b
      - Velocities: v_fwd_norm (10b), v_lat_norm (10b), v_y_norm (8b), v_yaw (8b) = 36b
      - 16 Octahedral Unit Bone Directions (8b + 8b = 16b each) = 256b
      Total = 16 + 48 + 36 + 256 = 356b -> 45 bytes (0.20 cm precision on ANY unseen pose!)
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from channel import ANCHOR_LOD0, ANCHOR_LOD1, ANCHOR_LOD2, AnchorSpec
from lafan1_ingest import NUM_BONES, oct_decode_np, oct_encode_np

WIRE_VERSION = 2
SEQ_BITS = 11
SEQ_MOD = 1 << SEQ_BITS  # 2048
NUM_LODS = 4


@dataclass(frozen=True)
class WireLODSpec:
    lod: int
    name: str
    base_dims: int
    base_bits: int
    res_dims: int
    res_bits: int
    anchor: AnchorSpec

    def payload_bits(self) -> int:
        return self.anchor.total_bits + self.base_dims * self.base_bits + self.res_dims * self.res_bits

    def payload_bytes(self) -> int:
        return (self.payload_bits() + 7) // 8

    def total_bytes(self) -> int:
        return (16 + self.payload_bits() + 7) // 8


def make_lod_specs(z_base: int = 16, z_res: int = 16) -> Dict[int, WireLODSpec]:
    mid_dims = min(10, z_base)
    far_dims = min(4, z_base)
    return {
        0: WireLODSpec(0, "LOD0-HeroHQ",   z_base,   4, z_res, 4 if z_res > 0 else 0, ANCHOR_LOD0),
        1: WireLODSpec(1, "LOD1-HeroBase", z_base,   4, 0,     0,                     ANCHOR_LOD0),
        2: WireLODSpec(2, "LOD2-Mid",      mid_dims, 3, 0,     0,                     ANCHOR_LOD1),
        3: WireLODSpec(3, "LOD3-Far",      far_dims, 3, 0,     0,                     ANCHOR_LOD2),
    }


FALLBACK_TOTAL_BYTES = (16 + 48 + 36 + NUM_BONES * 16 + 7) // 8  # 45 bytes exact


def seq_delta_11b(new_seq: int, old_seq: int) -> int:
    """RFC 1982 wrap-safe signed 11-bit sequence delta in [-1024, +1023]."""
    d = (new_seq - old_seq) & (SEQ_MOD - 1)
    if d >= (SEQ_MOD >> 1):
        d -= SEQ_MOD
    return d


class BitWriter:
    def __init__(self):
        self.bits: List[int] = []

    def push(self, val: int, nbits: int):
        v = int(val)
        for i in range(nbits - 1, -1, -1):
            self.bits.append((v >> i) & 1)

    def to_bytes(self) -> bytes:
        nbytes = (len(self.bits) + 7) // 8
        out = bytearray(nbytes)
        for i, b in enumerate(self.bits):
            if b:
                out[i >> 3] |= 1 << (7 - (i & 7))
        return bytes(out)


class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def pop(self, nbits: int) -> int:
        val = 0
        for _ in range(nbits):
            b = (self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1
            val = (val << 1) | b
            self.pos += 1
        return val


def _q_int(val: float, vmin: float, vmax: float, bits: int) -> int:
    levels = (1 << bits) - 1
    u = min(max((val - vmin) / (vmax - vmin), 0.0), 1.0)
    return int(round(u * levels))


def _deq_float(q: int, vmin: float, vmax: float, bits: int) -> float:
    levels = (1 << bits) - 1
    return vmin + (q / levels) * (vmax - vmin)


def _q_yaw(yaw: float, bits: int) -> int:
    levels = 1 << bits
    u = ((yaw + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi)
    return int(math.floor(u * levels + 0.5)) % levels


def _deq_yaw(q: int, bits: int) -> float:
    levels = 1 << bits
    return (q / levels) * (2.0 * math.pi) - math.pi


def pack_latent_packet(
    tick_seq: int,
    lod: int,
    x: float,
    z: float,
    yaw: float,
    z_q: np.ndarray,
    z_base: int = 16,
    z_res: int = 16,
) -> bytes:
    """Pack a versioned, little-endian SLDC v3 2-stage residual latent binary packet."""
    specs = make_lod_specs(z_base, z_res)
    spec = specs[lod]
    hdr = (WIRE_VERSION & 0x3) | (0 << 2) | ((lod & 0x3) << 3) | ((tick_seq & 0x7FF) << 5)
    bw = BitWriter()
    half = spec.anchor.cell_size * 0.5
    bw.push(_q_int(x, -half, half, spec.anchor.x_bits), spec.anchor.x_bits)
    bw.push(_q_int(z, -half, half, spec.anchor.z_bits), spec.anchor.z_bits)
    bw.push(_q_yaw(yaw, spec.anchor.yaw_bits), spec.anchor.yaw_bits)

    levels_b = (1 << spec.base_bits) - 1
    for d in range(spec.base_dims):
        u = min(max((float(z_q[d]) + 1.0) * 0.5, 0.0), 1.0)
        bw.push(int(round(u * levels_b)), spec.base_bits)

    if spec.res_dims > 0 and spec.res_bits > 0:
        levels_r = (1 << spec.res_bits) - 1
        for d in range(spec.res_dims):
            u = min(max((float(z_q[z_base + d]) + 1.0) * 0.5, 0.0), 1.0)
            bw.push(int(round(u * levels_r)), spec.res_bits)

    return struct.pack("<H", hdr) + bw.to_bytes()


def pack_fallback_packet(
    tick_seq: int,
    x: float,
    z: float,
    yaw: float,
    y_norm: float,
    vf_norm: float,
    vl_norm: float,
    vy_norm: float,
    vyaw: float,
    bone_dirs: np.ndarray,
) -> bytes:
    """Pack a versioned 45-byte OOD Octahedral Fallback Keyframe packet."""
    hdr = (WIRE_VERSION & 0x3) | (1 << 2) | (0 << 3) | ((tick_seq & 0x7FF) << 5)
    bw = BitWriter()
    half = ANCHOR_LOD0.cell_size * 0.5
    bw.push(_q_int(x, -half, half, 14), 14)
    bw.push(_q_int(z, -half, half, 14), 14)
    bw.push(_q_yaw(yaw, 10), 10)
    bw.push(_q_int(y_norm, -0.2, 3.2, 10), 10)
    bw.push(_q_int(vf_norm, -9.0, 9.0, 10), 10)
    bw.push(_q_int(vl_norm, -9.0, 9.0, 10), 10)
    bw.push(_q_int(vy_norm, -8.0, 8.0, 8), 8)
    bw.push(_q_int(vyaw, -8.0, 8.0, 8), 8)

    oct_xy = oct_encode_np(bone_dirs)  # (16, 2)
    for b in range(NUM_BONES):
        bw.push(_q_int(float(oct_xy[b, 0]), -1.0, 1.0, 8), 8)
        bw.push(_q_int(float(oct_xy[b, 1]), -1.0, 1.0, 8), 8)
    return struct.pack("<H", hdr) + bw.to_bytes()


def unpack_packet(pkt: bytes, z_base: int = 16, z_res: int = 16) -> Dict:
    """Parse any versioned binary LatentSync v2 packet (latent LOD 0..3 or 45B OOD fallback)."""
    if len(pkt) < 2:
        raise ValueError("Packet truncated (< 2 bytes)")
    (hdr,) = struct.unpack("<H", pkt[:2])
    version = hdr & 0x3
    if version != WIRE_VERSION:
        raise ValueError(f"Unsupported wire version: {version}")
    is_fallback = bool((hdr >> 2) & 1)
    lod = (hdr >> 3) & 0x3
    tick_seq = (hdr >> 5) & 0x7FF

    br = BitReader(pkt[2:])
    if not is_fallback:
        spec = make_lod_specs(z_base, z_res)[lod]
        if len(pkt) < spec.total_bytes():
            raise ValueError(f"Truncated latent packet: got {len(pkt)}, need {spec.total_bytes()}")
        half = spec.anchor.cell_size * 0.5
        x = _deq_float(br.pop(spec.anchor.x_bits), -half, half, spec.anchor.x_bits)
        z = _deq_float(br.pop(spec.anchor.z_bits), -half, half, spec.anchor.z_bits)
        yaw = _deq_yaw(br.pop(spec.anchor.yaw_bits), spec.anchor.yaw_bits)

        z_q = np.zeros(z_base + z_res, dtype=np.float32)
        levels_b = float((1 << spec.base_bits) - 1)
        for d in range(spec.base_dims):
            q = br.pop(spec.base_bits)
            z_q[d] = (q / levels_b) * 2.0 - 1.0

        if spec.res_dims > 0 and spec.res_bits > 0:
            levels_r = float((1 << spec.res_bits) - 1)
            for d in range(spec.res_dims):
                q = br.pop(spec.res_bits)
                z_q[z_base + d] = (q / levels_r) * 2.0 - 1.0

        return {
            "version": version, "is_fallback": False, "lod": lod, "tick_seq": tick_seq,
            "x": x, "z": z, "yaw": yaw, "z_q": z_q,
        }
    else:
        if len(pkt) < FALLBACK_TOTAL_BYTES:
            raise ValueError(f"Truncated fallback packet: got {len(pkt)}, need {FALLBACK_TOTAL_BYTES}")
        half = ANCHOR_LOD0.cell_size * 0.5
        x = _deq_float(br.pop(14), -half, half, 14)
        z = _deq_float(br.pop(14), -half, half, 14)
        yaw = _deq_yaw(br.pop(10), 10)
        y_norm = _deq_float(br.pop(10), -0.2, 3.2, 10)
        vf_norm = _deq_float(br.pop(10), -9.0, 9.0, 10)
        vl_norm = _deq_float(br.pop(10), -9.0, 9.0, 10)
        vy_norm = _deq_float(br.pop(8), -8.0, 8.0, 8)
        vyaw = _deq_float(br.pop(8), -8.0, 8.0, 8)
        oct_xy = np.zeros((NUM_BONES, 2), dtype=np.float32)
        for b in range(NUM_BONES):
            oct_xy[b, 0] = _deq_float(br.pop(8), -1.0, 1.0, 8)
            oct_xy[b, 1] = _deq_float(br.pop(8), -1.0, 1.0, 8)
        bone_dirs = oct_decode_np(oct_xy).astype(np.float32)
        return {
            "version": version, "is_fallback": True, "lod": 0, "tick_seq": tick_seq,
            "x": x, "z": z, "yaw": yaw, "y_norm": y_norm,
            "vf_norm": vf_norm, "vl_norm": vl_norm, "vy_norm": vy_norm, "vyaw": vyaw,
            "bone_dirs": bone_dirs,
        }


# =============================================================================
# Phase 4: Adversarial Network Channel Simulator (Drops + Jitter + Reorder + Dupes + Long Blackouts)
# =============================================================================

@dataclass
class AdversarialChannelConfig:
    loss_rate: float = 0.30
    mean_burst_len: float = 5.0
    send_stride: int = 1
    base_delay_ticks: int = 1
    jitter_spike_prob: float = 0.15
    max_jitter_ticks: int = 4
    duplicate_prob: float = 0.08
    blackout_window: Optional[Tuple[int, int]] = None


def simulate_adversarial_delivery(
    num_ticks: int,
    cfg: AdversarialChannelConfig,
    seed: int = 0,
) -> Tuple[List[List[int]], Dict[str, int]]:
    rng = np.random.default_rng(seed)
    arrivals: List[List[int]] = [[] for _ in range(num_ticks)]
    arrivals[0].append(0)

    p_loss = min(max(cfg.loss_rate, 0.0), 0.95)
    eff_burst = max(1.2, cfg.mean_burst_len / cfg.send_stride)
    p_b2g = min(1.0, 1.0 / eff_burst)
    p_g2b = min(0.95, p_b2g * p_loss / max(0.05, 1.0 - p_loss)) if p_loss > 1e-4 else 0.0
    in_bad = False

    sent = 1
    dropped = 0
    duplicated = 0

    for t in range(1, num_ticks):
        if t % cfg.send_stride != 0:
            continue
        sent += 1
        if cfg.blackout_window is not None and cfg.blackout_window[0] <= t < cfg.blackout_window[1]:
            dropped += 1
            continue
        if p_loss > 1e-4:
            if in_bad:
                if rng.random() < p_b2g:
                    in_bad = False
            else:
                if rng.random() < p_g2b:
                    in_bad = True
        if in_bad:
            dropped += 1
            continue

        if cfg.max_jitter_ticks > 0 and rng.random() < cfg.jitter_spike_prob:
            extra = int(rng.integers(1, cfg.max_jitter_ticks + 1))
        elif cfg.max_jitter_ticks > 0:
            extra = int(rng.integers(0, min(2, cfg.max_jitter_ticks + 1)))
        else:
            extra = 0
        arr_t = t + cfg.base_delay_ticks + extra
        if arr_t < num_ticks:
            arrivals[arr_t].append(t)
        if rng.random() < cfg.duplicate_prob:
            dup_t = arr_t + int(rng.integers(0, 3))
            if dup_t < num_ticks:
                arrivals[dup_t].append(t)
                duplicated += 1

    last_seq = 0
    reordered_rejected = 0
    dupes_rejected = 0
    accepted = 1
    for t in range(1, num_ticks):
        for s_tick in arrivals[t]:
            d = seq_delta_11b(s_tick & 0x7FF, last_seq)
            if d > 0:
                last_seq = s_tick & 0x7FF
                accepted += 1
            elif d == 0:
                dupes_rejected += 1
            else:
                reordered_rejected += 1

    return arrivals, {
        "sent": sent,
        "dropped": dropped,
        "duplicated_injected": duplicated,
        "reordered_rejected": reordered_rejected,
        "dupes_rejected": dupes_rejected,
        "accepted_monotonic": accepted,
    }


if __name__ == "__main__":
    z_test = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    for lod in (0, 1, 2, 3):
        pkt = pack_latent_packet(tick_seq=2047, lod=lod, x=12.34, z=-19.87, yaw=1.23, z_q=z_test, z_base=16, z_res=16)
        dec = unpack_packet(pkt, z_base=16, z_res=16)
        assert not dec["is_fallback"] and dec["lod"] == lod and dec["tick_seq"] == 2047
        print(f"  LOD-{lod}: {len(pkt):2d} B wire | err_x={abs(dec['x']-12.34)*100:.2f}cm | err_yaw={math.degrees(abs(dec['yaw']-1.23)):.2f}deg")

    dirs = np.random.default_rng(7).normal(size=(NUM_BONES, 3)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    fb = pack_fallback_packet(2049, 5.5, -8.2, -0.9, 1.05, 3.2, -0.4, 0.2, 1.1, dirs)
    dec_fb = unpack_packet(fb)
    assert dec_fb["is_fallback"] and dec_fb["tick_seq"] == 1
    cos_sim = float(np.sum(dirs * dec_fb["bone_dirs"], axis=-1).min())
    print(f"  Fallback Keyframe: {len(fb)} B wire | min bone cosine sim={cos_sim:.6f}")
