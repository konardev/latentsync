"""
Network Channel Impairment Models & Bit-Exact Wire Quantization Utilities.

Includes:
  - IID Bernoulli packet loss
  - Gilbert-Elliott 2-state Markov bursty packet loss (exact stationary loss rate)
  - Hard blackout interval injection (300ms / 500ms / 1000ms)
  - Bit-exact anchor & angle quantizers (shared identically across all methods)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass(frozen=True)
class AnchorSpec:
    x_bits: int
    z_bits: int
    yaw_bits: int
    cell_size: float = 100.0  # meters (-50m .. +50m spatial interest cell)

    @property
    def total_bits(self) -> int:
        return self.x_bits + self.z_bits + self.yaw_bits


# LOD Anchor Quantization Specs (exact wire bit budgets)
ANCHOR_LOD0 = AnchorSpec(x_bits=14, z_bits=14, yaw_bits=10, cell_size=100.0)  # 38 bits (6.1mm, 0.35 deg)
ANCHOR_LOD1 = AnchorSpec(x_bits=13, z_bits=13, yaw_bits=8, cell_size=100.0)   # 34 bits (12.2mm, 1.4 deg)
ANCHOR_LOD2 = AnchorSpec(x_bits=10, z_bits=10, yaw_bits=8, cell_size=100.0)   # 28 bits (9.8cm, 1.4 deg)


def quantize_uniform_np(val: np.ndarray, vmin: float, vmax: float, bits: int) -> np.ndarray:
    levels = (1 << bits) - 1
    u = np.clip((val - vmin) / (vmax - vmin), 0.0, 1.0)
    q = np.round(u * levels)
    return vmin + (q / levels) * (vmax - vmin)


def quantize_uniform_torch(val: torch.Tensor, vmin: float, vmax: float, bits: int) -> torch.Tensor:
    levels = float((1 << bits) - 1)
    u = torch.clamp((val - vmin) / (vmax - vmin), 0.0, 1.0)
    q = torch.round(u * levels)
    return vmin + (q / levels) * (vmax - vmin)


def quantize_anchor_np(
    x: np.ndarray, z: np.ndarray, yaw: np.ndarray, spec: AnchorSpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    half = spec.cell_size * 0.5
    xq = quantize_uniform_np(x, -half, half, spec.x_bits)
    zq = quantize_uniform_np(z, -half, half, spec.z_bits)
    # Periodic angle quantization
    levels_y = 1 << spec.yaw_bits
    u = ((yaw + math.pi) % (2.0 * math.pi)) / (2.0 * math.pi)
    q = np.floor(u * levels_y + 0.5) % levels_y
    yq = (q / levels_y) * (2.0 * math.pi) - math.pi
    return xq.astype(np.float32), zq.astype(np.float32), yq.astype(np.float32)


def quantize_anchor_torch(
    x: torch.Tensor, z: torch.Tensor, yaw: torch.Tensor, spec: AnchorSpec
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    half = spec.cell_size * 0.5
    xq = quantize_uniform_torch(x, -half, half, spec.x_bits)
    zq = quantize_uniform_torch(z, -half, half, spec.z_bits)
    levels_y = float(1 << spec.yaw_bits)
    u = torch.remainder(yaw + math.pi, 2.0 * math.pi) / (2.0 * math.pi)
    q = torch.remainder(torch.floor(u * levels_y + 0.5), levels_y)
    yq = (q / levels_y) * (2.0 * math.pi) - math.pi
    return xq, zq, yq


def generate_packet_mask(
    batch_size: int,
    num_ticks: int,
    loss_rate: float = 0.0,
    mode: str = "iid",
    mean_burst_len: float = 4.0,
    send_stride: int = 1,
    blackout_window: Optional[tuple[int, int]] = None,
    seed: int = 0,
) -> np.ndarray:
    """
    Generate boolean mask (B, T) where True = packet arrived at client on tick t.
    Tick 0 always arrives (spawn/initial handshake).
    send_stride: 1 = 30Hz, 2 = 15Hz, 3 = 10Hz, 6 = 5Hz.
    mode: 'iid' or 'gilbert_elliott'.
    """
    rng = np.random.default_rng(seed)
    mask = np.zeros((batch_size, num_ticks), dtype=bool)
    mask[:, 0] = True

    send_ticks = np.arange(0, num_ticks, send_stride)

    if loss_rate <= 0.0:
        mask[:, send_ticks] = True
    elif mode == "iid":
        arrived = rng.random((batch_size, len(send_ticks))) >= loss_rate
        arrived[:, 0] = True
        mask[:, send_ticks] = arrived
    elif mode == "gilbert_elliott":
        # 2-state Markov chain operating at the packet-transmission sequence
        p_loss = min(max(loss_rate, 1e-4), 0.95)
        # Scale burst length by send_stride so burst duration in wall-clock ticks is consistent
        eff_burst = max(1.2, mean_burst_len / send_stride)
        p_b2g = min(1.0, 1.0 / eff_burst)
        p_g2b = min(0.95, p_b2g * p_loss / (1.0 - p_loss))

        for b in range(batch_size):
            # Start in Good state (packet 0 arrived)
            in_bad = False
            mask[b, 0] = True
            for idx in range(1, len(send_ticks)):
                t = send_ticks[idx]
                if in_bad:
                    if rng.random() < p_b2g:
                        in_bad = False
                else:
                    if rng.random() < p_g2b:
                        in_bad = True
                mask[b, t] = not in_bad
    else:
        raise ValueError(f"Unknown channel mode: {mode}")

    if blackout_window is not None:
        t0, t1 = blackout_window
        mask[:, max(1, t0):min(num_ticks, t1)] = False

    return mask


if __name__ == "__main__":
    m_iid = generate_packet_mask(256, 300, loss_rate=0.30, mode="iid", seed=1)
    m_ge = generate_packet_mask(256, 300, loss_rate=0.30, mode="gilbert_elliott", mean_burst_len=5.0, seed=1)
    print(f"IID 30% realized loss: {1.0 - m_iid[:, 1:].mean():.4f}")
    print(f"GE  30% realized loss: {1.0 - m_ge[:, 1:].mean():.4f}")
    # Measure realized burst lengths on GE
    bursts = []
    for row in m_ge[:, 1:]:
        cur = 0
        for v in row:
            if not v:
                cur += 1
            elif cur > 0:
                bursts.append(cur)
                cur = 0
        if cur > 0:
            bursts.append(cur)
    print(f"GE mean burst len: {np.mean(bursts):.2f} ticks (max={np.max(bursts)} ticks = {np.max(bursts)/30:.2f}s)")
