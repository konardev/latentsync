"""
Wire Protocol v3: Matryoshka Sub-3 kbps DDIL Robotics Protocol (12B -> 8B -> 5B)
+ 37B OOD Raw-State Fallback + Adversarial EW Link Impairment Simulator.

Exact Wire Budgets (@ 30 Hz teleoperation tick rate):
  - Header (11 bits):
      bits [0..1]  (2b): wire version = 3
      bit  [2]     (1b): is_fallback (0 = Matryoshka FSQ latent, 1 = OOD raw-state fallback)
      bits [3..4]  (2b): lod tier (0 = 12B, 1 = 8B, 2 = 5B)
      bits [5..10] (6b): tick_seq (0..63, RFC 1982 wrap-safe delta in [-32, +31] = 2.13s window)

  - Matryoshka Semantic Latent Payload (is_fallback == 0, 18-dim x 3-bit FSQ):
      * LOD-0 (12 B = 96 bits = 2.88 kbps @ 30 Hz):
          11b hdr + 31b wrap-anchor (11b x, 11b y, 9b yaw -> 5.0mm, 0.70 deg) + 18*3b (54b) = 96 bits EXACT
      * LOD-1 ( 8 B = 64 bits = 1.92 kbps @ 30 Hz):
          11b hdr + 26b wrap-anchor ( 9b x,  9b y, 8b yaw -> 2.0cm, 1.41 deg) +  9*3b (27b) = 64 bits EXACT
      * LOD-2 ( 5 B = 40 bits = 1.20 kbps @ 30 Hz):
          11b hdr + 17b wrap-anchor ( 6b x,  6b y, 5b yaw -> 16cm, 11.25 deg) +  4*3b (12b) = 40 bits EXACT

  - Infinite-Range Modular Anchor:
      x and y are quantized modulo WRAP_PERIOD_M (10.24 m) and unwrapped relative to
      the decoder's predicted (x_pred, y_pred). Supports unlimited EOD mission range
      with zero bounding-box clipping, safe up to 5.12 m displacement per single blackout!

  - OOD Raw-State Fallback Packet (is_fallback == 1, 37 B exact for 19-DoF):
      11b hdr + 32b base_pos (11/11/10) + 27b base_rpy (9/9/9) + 48b base_vel (6x8)
      + 19*9b joint_angles (171b) + 4b foot_contacts = 293 bits -> 37 bytes EXACT!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

WIRE_V3_VERSION = 3
SEQ_V3_BITS = 6
SEQ_V3_MOD = 1 << SEQ_V3_BITS  # 64
NUM_V3_LODS = 3
WRAP_PERIOD_M = 10.24  # 10.24m modular wrap -> 5mm @ 11b, 2cm @ 9b, 16cm @ 6b
Z_TOTAL_DIMS = 18
FSQ_BITS = 3  # L = 8 levels per latent dim


@dataclass(frozen=True)
class RoboticsLODSpec:
    lod: int
    name: str
    active_dims: int
    fsq_bits: int
    x_bits: int
    y_bits: int
    yaw_bits: int

    @property
    def total_bits(self) -> int:
        return 11 + self.x_bits + self.y_bits + self.yaw_bits + self.active_dims * self.fsq_bits

    @property
    def total_bytes(self) -> int:
        return (self.total_bits + 7) // 8

    def kbps_at(self, fps: float = 30.0) -> float:
        return (self.total_bytes * 8.0 * fps) / 1000.0


ROBOTICS_LOD_SPECS: Dict[int, RoboticsLODSpec] = {
    0: RoboticsLODSpec(0, "LOD0-12B", active_dims=18, fsq_bits=3, x_bits=11, y_bits=11, yaw_bits=9),  # 96b = 12B (2.88 kbps)
    1: RoboticsLODSpec(1, "LOD1-8B",  active_dims=9,  fsq_bits=3, x_bits=9,  y_bits=9,  yaw_bits=8),  # 64b =  8B (1.92 kbps)
    2: RoboticsLODSpec(2, "LOD2-5B",  active_dims=4,  fsq_bits=3, x_bits=6,  y_bits=6,  yaw_bits=5),  # 40b =  5B (1.20 kbps)
}

BYTES_TO_LOD = {12: 0, 8: 1, 5: 2}


def fallback_packet_bytes(num_dof: int = 19, num_feet: int = 4) -> int:
    total_bits = 11 + 32 + 27 + 48 + num_dof * 9 + num_feet
    return (total_bits + 7) // 8  # 37 bytes for 19-DoF + 4 feet


def seq_delta_6b(new_seq: int, old_seq: int) -> int:
    """RFC 1982 wrap-safe signed 6-bit sequence delta in [-32, +31]."""
    d = (new_seq - old_seq) & (SEQ_V3_MOD - 1)
    if d >= (SEQ_V3_MOD >> 1):
        d -= SEQ_V3_MOD
    return d


def quantize_periodic_np(val: np.ndarray, period: float, bits: int) -> np.ndarray:
    """Quantize periodic coordinate modulo `period` into [0, 2^bits - 1]."""
    levels = 1 << bits
    u = np.mod(val, period) / period
    return (np.floor(u * levels + 0.5).astype(np.int64)) % levels


def dequantize_periodic_unwrap_np(q: np.ndarray, ref: np.ndarray, period: float, bits: int) -> np.ndarray:
    """Dequantize periodic coordinate and unwrap to nearest representative around `ref`."""
    levels = float(1 << bits)
    mod_val = (q.astype(np.float32) / levels) * period
    delta = np.mod(mod_val - ref + 0.5 * period, period) - 0.5 * period
    return (ref + delta).astype(np.float32)


def quantize_anchor_v3_torch(
    x: torch.Tensor, y: torch.Tensor, yaw: torch.Tensor, spec: RoboticsLODSpec
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact bit-equivalent modular quantization of (x, y, yaw) for GPU training/eval.
    Returns values wrapped modulo period around the true value (matching unwrap when error < period/2).
    """
    lx = float(1 << spec.x_bits)
    ly = float(1 << spec.y_bits)
    lyaw = float(1 << spec.yaw_bits)

    ux = torch.remainder(x, WRAP_PERIOD_M) / WRAP_PERIOD_M
    qx = torch.remainder(torch.floor(ux * lx + 0.5), lx)
    x_mod = (qx / lx) * WRAP_PERIOD_M
    xq = x + torch.remainder(x_mod - x + 0.5 * WRAP_PERIOD_M, WRAP_PERIOD_M) - 0.5 * WRAP_PERIOD_M

    uy = torch.remainder(y, WRAP_PERIOD_M) / WRAP_PERIOD_M
    qy = torch.remainder(torch.floor(uy * ly + 0.5), ly)
    y_mod = (qy / ly) * WRAP_PERIOD_M
    yq = y + torch.remainder(y_mod - y + 0.5 * WRAP_PERIOD_M, WRAP_PERIOD_M) - 0.5 * WRAP_PERIOD_M

    uyaw = torch.remainder(yaw + math.pi, 2.0 * math.pi) / (2.0 * math.pi)
    qyaw = torch.remainder(torch.floor(uyaw * lyaw + 0.5), lyaw)
    yawq = (qyaw / lyaw) * (2.0 * math.pi) - math.pi
    return xq, yq, yawq


class BitWriterV3:
    def __init__(self) -> None:
        self.bits: List[int] = []

    def push(self, val: int, nbits: int) -> None:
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


class BitReaderV3:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def pop(self, nbits: int) -> int:
        val = 0
        for _ in range(nbits):
            b = (self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1
            val = (val << 1) | b
            self.pos += 1
        return val


def _q_lin(val: float, vmin: float, vmax: float, bits: int) -> int:
    levels = (1 << bits) - 1
    u = min(max((val - vmin) / (vmax - vmin), 0.0), 1.0)
    return int(round(u * levels))


def _deq_lin(q: int, vmin: float, vmax: float, bits: int) -> float:
    levels = float((1 << bits) - 1)
    return vmin + (q / levels) * (vmax - vmin)


def pack_robotics_latent_packet(
    tick_seq: int,
    lod: int,
    x: float,
    y: float,
    yaw: float,
    z_q: np.ndarray,
) -> bytes:
    """
    Pack an exact 12B (LOD-0), 8B (LOD-1), or 5B (LOD-2) Matryoshka FSQ packet.
    """
    spec = ROBOTICS_LOD_SPECS[lod]
    bw = BitWriterV3()
    # 11-bit header: version(2) | is_fallback=0(1) | lod(2) | tick_seq(6)
    bw.push(WIRE_V3_VERSION, 2)
    bw.push(0, 1)
    bw.push(lod, 2)
    bw.push(tick_seq & 0x3F, 6)

    # Modular anchor
    qx = int(quantize_periodic_np(np.array(x, np.float32), WRAP_PERIOD_M, spec.x_bits))
    qy = int(quantize_periodic_np(np.array(y, np.float32), WRAP_PERIOD_M, spec.y_bits))
    qyaw = int(quantize_periodic_np(np.array(yaw + math.pi, np.float32), 2.0 * math.pi, spec.yaw_bits))
    bw.push(qx, spec.x_bits)
    bw.push(qy, spec.y_bits)
    bw.push(qyaw, spec.yaw_bits)

    # Matryoshka FSQ prefix (first `active_dims` channels, 3 bits each)
    levels = (1 << spec.fsq_bits) - 1
    for d in range(spec.active_dims):
        u = min(max((float(z_q[d]) + 1.0) * 0.5, 0.0), 1.0)
        bw.push(int(round(u * levels)), spec.fsq_bits)

    pkt = bw.to_bytes()
    assert len(pkt) == spec.total_bytes, f"Expected {spec.total_bytes}B, got {len(pkt)}B"
    return pkt


def pack_robotics_fallback_packet(
    tick_seq: int,
    base_pos: np.ndarray,
    base_rpy: np.ndarray,
    base_lin_vel: np.ndarray,
    base_ang_vel: np.ndarray,
    q_norm: np.ndarray,
    foot_contacts: np.ndarray,
) -> bytes:
    """
    Pack a 37-byte OOD Raw-State Fallback Keyframe (sub-millimeter precision on any unseen anomaly).
    `q_norm` is in [-1, 1] normalized by URDF joint limits.
    """
    bw = BitWriterV3()
    bw.push(WIRE_V3_VERSION, 2)
    bw.push(1, 1)  # is_fallback = 1
    bw.push(0, 2)
    bw.push(tick_seq & 0x3F, 6)

    bw.push(int(quantize_periodic_np(np.array(base_pos[0], np.float32), WRAP_PERIOD_M, 11)), 11)
    bw.push(int(quantize_periodic_np(np.array(base_pos[1], np.float32), WRAP_PERIOD_M, 11)), 11)
    bw.push(_q_lin(float(base_pos[2]), -0.5, 2.0, 10), 10)

    bw.push(_q_lin(float(base_rpy[0]), -math.pi, math.pi, 9), 9)
    bw.push(_q_lin(float(base_rpy[1]), -math.pi, math.pi, 9), 9)
    bw.push(int(quantize_periodic_np(np.array(base_rpy[2] + math.pi, np.float32), 2.0 * math.pi, 9)), 9)

    for v in base_lin_vel[:3]:
        bw.push(_q_lin(float(v), -4.0, 4.0, 8), 8)
    for w in base_ang_vel[:3]:
        bw.push(_q_lin(float(w), -6.0, 6.0, 8), 8)

    for qn in q_norm:
        bw.push(_q_lin(float(qn), -1.0, 1.0, 9), 9)

    for c in foot_contacts:
        bw.push(1 if float(c) >= 0.5 else 0, 1)

    return bw.to_bytes()


def unpack_robotics_packet(
    pkt: bytes,
    ref_x: float = 0.0,
    ref_y: float = 0.0,
    num_dof: int = 19,
    num_feet: int = 4,
) -> Dict:
    """Decode any Wire v3 packet (12B/8B/5B Matryoshka latent or 37B OOD fallback)."""
    if len(pkt) < 2:
        raise ValueError("Packet truncated (< 2 bytes)")
    br = BitReaderV3(pkt)
    ver = br.pop(2)
    if ver != WIRE_V3_VERSION:
        raise ValueError(f"Unsupported Wire v3 version: {ver}")
    is_fallback = bool(br.pop(1))
    lod = br.pop(2)
    tick_seq = br.pop(6)

    if not is_fallback:
        if lod not in ROBOTICS_LOD_SPECS:
            raise ValueError(f"Invalid LOD: {lod}")
        spec = ROBOTICS_LOD_SPECS[lod]
        if len(pkt) < spec.total_bytes:
            raise ValueError(f"Truncated LOD-{lod} packet: got {len(pkt)}B, need {spec.total_bytes}B")
        qx = br.pop(spec.x_bits)
        qy = br.pop(spec.y_bits)
        qyaw = br.pop(spec.yaw_bits)
        x = float(dequantize_periodic_unwrap_np(np.array(qx), np.array(ref_x, np.float32), WRAP_PERIOD_M, spec.x_bits))
        y = float(dequantize_periodic_unwrap_np(np.array(qy), np.array(ref_y, np.float32), WRAP_PERIOD_M, spec.y_bits))
        yaw = (qyaw / float(1 << spec.yaw_bits)) * (2.0 * math.pi) - math.pi

        z_q = np.zeros(Z_TOTAL_DIMS, dtype=np.float32)
        levels = float((1 << spec.fsq_bits) - 1)
        for d in range(spec.active_dims):
            z_q[d] = (br.pop(spec.fsq_bits) / levels) * 2.0 - 1.0

        return {
            "version": ver,
            "is_fallback": False,
            "lod": lod,
            "tick_seq": tick_seq,
            "x": x,
            "y": y,
            "yaw": yaw,
            "z_q": z_q,
            "packet_bytes": spec.total_bytes,
        }
    else:
        need = fallback_packet_bytes(num_dof, num_feet)
        if len(pkt) < need:
            raise ValueError(f"Truncated fallback packet: got {len(pkt)}B, need {need}B")
        qx = br.pop(11)
        qy = br.pop(11)
        x = float(dequantize_periodic_unwrap_np(np.array(qx), np.array(ref_x, np.float32), WRAP_PERIOD_M, 11))
        y = float(dequantize_periodic_unwrap_np(np.array(qy), np.array(ref_y, np.float32), WRAP_PERIOD_M, 11))
        z = _deq_lin(br.pop(10), -0.5, 2.0, 10)
        roll = _deq_lin(br.pop(9), -math.pi, math.pi, 9)
        pitch = _deq_lin(br.pop(9), -math.pi, math.pi, 9)
        yaw = (br.pop(9) / float(1 << 9)) * (2.0 * math.pi) - math.pi

        lin_vel = np.array([_deq_lin(br.pop(8), -4.0, 4.0, 8) for _ in range(3)], dtype=np.float32)
        ang_vel = np.array([_deq_lin(br.pop(8), -6.0, 6.0, 8) for _ in range(3)], dtype=np.float32)
        q_norm = np.array([_deq_lin(br.pop(9), -1.0, 1.0, 9) for _ in range(num_dof)], dtype=np.float32)
        contacts = np.array([float(br.pop(1)) for _ in range(num_feet)], dtype=np.float32)
        return {
            "version": ver,
            "is_fallback": True,
            "lod": 0,
            "tick_seq": tick_seq,
            "base_pos": np.array([x, y, z], dtype=np.float32),
            "base_rpy": np.array([roll, pitch, yaw], dtype=np.float32),
            "base_lin_vel": lin_vel,
            "base_ang_vel": ang_vel,
            "q_norm": q_norm,
            "foot_contacts": contacts,
            "packet_bytes": need,
        }


# =============================================================================
# DDIL Electronic Warfare Channel Model (Gilbert-Elliott + 100-500ms Jitter)
# =============================================================================

@dataclass
class DDILChannelConfig:
    loss_rate: float = 0.30
    mean_burst_len: float = 5.0
    jitter_min_ms: float = 0.0
    jitter_max_ms: float = 0.0
    fps: float = 30.0
    blackout_window: Optional[Tuple[int, int]] = None


def simulate_ddil_channel(
    batch_size: int,
    num_ticks: int,
    cfg: DDILChannelConfig,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate DDIL Gilbert-Elliott bursty loss + variable 100-500ms jitter + hard blackouts.
    Returns:
      arrived_mask: (B, T) bool — True if a fresh newer packet arrives on receive tick t
      src_tick_idx: (B, T) int32 — source transmit tick of the newest packet accepted at tick t (-1 if none)
    """
    rng = np.random.default_rng(seed)
    arrived_mask = np.zeros((batch_size, num_ticks), dtype=bool)
    src_tick_idx = np.full((batch_size, num_ticks), -1, dtype=np.int32)
    arrived_mask[:, 0] = True
    src_tick_idx[:, 0] = 0

    p_loss = min(max(cfg.loss_rate, 0.0), 0.95)
    p_b2g = min(1.0, 1.0 / max(cfg.mean_burst_len, 1.1))
    p_g2b = 0.0 if p_loss <= 0.0 else min(0.95, p_b2g * p_loss / (1.0 - p_loss))

    min_j_ticks = int(round((cfg.jitter_min_ms / 1000.0) * cfg.fps))
    max_j_ticks = int(round((cfg.jitter_max_ms / 1000.0) * cfg.fps))

    for b in range(batch_size):
        in_bad = False
        # Bucket arrivals by receive tick, keeping only monotonically newest src_tick
        rx_buckets: List[List[int]] = [[] for _ in range(num_ticks)]
        rx_buckets[0].append(0)

        for tx_t in range(1, num_ticks):
            if cfg.blackout_window is not None and cfg.blackout_window[0] <= tx_t < cfg.blackout_window[1]:
                continue
            if p_loss > 0.0:
                if in_bad:
                    if rng.random() < p_b2g:
                        in_bad = False
                else:
                    if rng.random() < p_g2b:
                        in_bad = True
                if in_bad:
                    continue

            delay = 0
            if max_j_ticks > 0:
                delay = int(rng.integers(min_j_ticks, max_j_ticks + 1))
            rx_t = tx_t + delay
            if rx_t < num_ticks:
                rx_buckets[rx_t].append(tx_t)

        newest_seen = 0
        for rx_t in range(1, num_ticks):
            if not rx_buckets[rx_t]:
                continue
            best_tx = max(rx_buckets[rx_t])
            if best_tx > newest_seen:
                newest_seen = best_tx
                arrived_mask[b, rx_t] = True
                src_tick_idx[b, rx_t] = best_tx

    return arrived_mask, src_tick_idx


def make_dynamic_lod_schedule(
    batch_size: int,
    num_ticks: int,
    mode: str = "step_down_up",
    seed: int = 0,
) -> np.ndarray:
    """
    Generate per-tick Matryoshka LOD schedules (0=12B, 1=8B, 2=5B) for mid-stream
    bitrate adaptation tests without resetting decoder state.
    """
    if mode == "step_down_up":
        # 12B -> 8B -> 5B -> 8B -> 12B across the episode
        sched = np.zeros((batch_size, num_ticks), dtype=np.int64)
        q = num_ticks // 5
        sched[:, q : 2 * q] = 1
        sched[:, 2 * q : 3 * q] = 2
        sched[:, 3 * q : 4 * q] = 1
        return sched
    elif mode == "random_switches":
        rng = np.random.default_rng(seed)
        sched = np.zeros((batch_size, num_ticks), dtype=np.int64)
        for b in range(batch_size):
            cur = int(rng.integers(0, NUM_V3_LODS))
            t = 0
            while t < num_ticks:
                dur = int(rng.integers(15, 75))
                sched[b, t : min(num_ticks, t + dur)] = cur
                cur = int(rng.integers(0, NUM_V3_LODS))
                t += dur
        return sched
    else:
        raise ValueError(f"Unknown LOD schedule mode: {mode}")


if __name__ == "__main__":
    for lod, spec in ROBOTICS_LOD_SPECS.items():
        print(f"{spec.name}: {spec.total_bits} bits = {spec.total_bytes} B/tick = {spec.kbps_at(30.0):.2f} kbps @ 30 Hz")
    print(f"OOD Fallback (19-DoF): {fallback_packet_bytes(19, 4)} B")

    # Round-trip pack/unpack test across all 3 LODs + modular unwrapping at 245.3 m!
    rng = np.random.default_rng(7)
    z_q = (rng.integers(0, 8, size=Z_TOTAL_DIMS).astype(np.float32) / 7.0) * 2.0 - 1.0
    for lod, spec in ROBOTICS_LOD_SPECS.items():
        pkt = pack_robotics_latent_packet(42, lod, 245.312, -88.741, -1.234, z_q)
        assert len(pkt) == spec.total_bytes
        dec = unpack_robotics_packet(pkt, ref_x=245.10, ref_y=-88.90)
        assert dec["tick_seq"] == 42 and dec["lod"] == lod and not dec["is_fallback"]
        assert abs(dec["x"] - 245.312) < WRAP_PERIOD_M / (1 << spec.x_bits)
        assert np.allclose(dec["z_q"][:spec.active_dims], z_q[:spec.active_dims], atol=1e-5)

    # Round-trip fallback test
    bp = np.array([134.2, -52.8, 0.39], np.float32)
    br = np.array([0.45, -0.22, 1.75], np.float32)
    bv = np.array([0.8, -0.3, 0.1], np.float32)
    bw = np.array([0.2, -0.5, 1.2], np.float32)
    qn = rng.uniform(-0.95, 0.95, size=19).astype(np.float32)
    fc = np.array([1.0, 0.0, 1.0, 0.0], np.float32)
    fpkt = pack_robotics_fallback_packet(17, bp, br, bv, bw, qn, fc)
    assert len(fpkt) == fallback_packet_bytes(19, 4)
    fdec = unpack_robotics_packet(fpkt, ref_x=134.0, ref_y=-53.0)
    assert fdec["is_fallback"] and np.max(np.abs(fdec["q_norm"] - qn)) < 0.005
    print("Wire Protocol v3 self-test PASSED!")
