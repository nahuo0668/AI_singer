"""Neural building blocks shared by the acoustic model and the vocoder.

Everything here is a clean-room re-implementation of the structures described
in ``docs/ATTRIBUTION.md``; module and parameter names are chosen so that a
released SoulX-Singer checkpoint loads with ``strict=True``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import PITCH


class GlobalResponseNorm(nn.Module):
    """ConvNeXtV2 global response normalisation.

    Suppresses feature-map redundancy: each channel is rescaled by its share of
    the layer-wide L2 energy.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=1, keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    """ConvNeXtV2 block for 1-D sequences: depthwise conv -> GRN -> pointwise."""

    def __init__(self, dim: int, hidden_dim: int | None = None, kernel_size: int = 7):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(hidden_dim)
        self.pwconv2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``(B, T, D)``."""
        y = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        y = self.norm(y)
        y = self.pwconv1(y)
        y = self.act(y)
        y = self.grn(y)
        y = self.pwconv2(y)
        return x + y


def f0_to_coarse(f0: torch.Tensor, shift: int = 0) -> torch.Tensor:
    """Vectorised F0 -> 20-cent bin index; bin 0 means unvoiced."""
    uv = f0 <= 0
    safe = torch.clamp(f0, min=PITCH.f0_min)
    cents = 1200.0 * torch.log2(safe / PITCH.f0_min)
    coarse = torch.round(cents / PITCH.cents_per_bin).long() + 1
    coarse = torch.clamp(coarse, 1, PITCH.f0_bin - 1)
    if shift:
        voiced = ~uv
        coarse[voiced] = torch.clamp(coarse[voiced] + shift, 1, PITCH.f0_bin - 1)
    coarse[uv] = 0
    return coarse


def build_pitch_template(f0: torch.Tensor, sample_rate: int = 24000, hop: int = 480) -> torch.Tensor:
    """Build an explicit pitch-periodic pulse train from an F0 curve.

    Inspiration (not code) comes from the ``pulse_folded`` input of the
    RefineGAN2 vocoder shipped with ACE Studio: giving a pitch-aware vocoder
    the glottal excitation explicitly frees it from recovering periodicity from
    the mel alone.  See ``docs/BLACKBOX_ANALYSIS.md``.

    ``f0`` is ``(B, T)`` in Hz (0 = unvoiced); the result is ``(B, T * hop)``.
    """
    n = f0.shape[-1] * hop
    f0_up = F.interpolate(f0.float().unsqueeze(1), size=n, mode="linear", align_corners=False).squeeze(1)
    voiced = f0_up > 0
    safe = torch.where(voiced, f0_up, torch.full_like(f0_up, 220.0))
    phase = torch.cumsum(safe / sample_rate, dim=-1)
    wrapped = torch.floor(phase)
    pulse = torch.zeros_like(phase)
    pulse[:, 1:] = (wrapped[:, 1:] != wrapped[:, :-1]).float() * voiced[:, 1:].float()
    # soften the impulse so the network can refine it
    return F.avg_pool1d(pulse.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
