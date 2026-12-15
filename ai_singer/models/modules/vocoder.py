"""Neural vocoder abstraction.

Backends
--------
``soulx``
    The Vocos-style vocoder shipped inside the SoulX-Singer checkpoint: a
    ConvNeXtV2 backbone over mel frames followed by an ISTFT head that predicts
    the complex STFT and inverts it.  Loaded with the pretrained weights.
``refinegan``
    A pitch-template guided network, following the design (not the code) of
    the RefineGAN2 ONNX model found locally in ACE Studio.  Used when F0 is
    available and the highest fidelity is wanted.
``null``
    Identity passthrough for tests (mel shape in, silent audio out).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import AUDIO
from .content_encoder import ConvNeXtV2Block


# ---------------------------------------------------------------------------
# Vocos-style vocoder (matches the released checkpoint)
# ---------------------------------------------------------------------------
class _ConvNeXtBlockGamma(nn.Module):
    """ConvNeXt block as used by Vocos.

    Depthwise convolution, a non-affine LayerNorm, then the pointwise pair with
    a GELU between them.  ``gamma`` is a per-channel layer scale applied to the
    block output before the residual connection -- the released vocoder stores
    exactly that one vector (``convnext.{i}.gamma``) plus the convolutions.
    """

    def __init__(self, dim: int, hidden_dim: int, kernel_size: int = 7, eps: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(hidden_dim, dim)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``(B, D, T)``."""
        residual = x
        y = self.dwconv(x).transpose(1, 2)  # (B, T, D)
        y = self.norm(y)
        y = self.pwconv1(y)
        y = self.act(y)
        y = self.pwconv2(y)
        y = self.gamma * y
        return residual + y.transpose(1, 2)


class VocosBackbone(nn.Module):
    """Mel frames -> hidden features, ConvNeXtV2 style."""

    def __init__(
        self,
        input_dim: int = 128,
        dim: int = 1024,
        num_layers: int = 30,
        hidden_dim: int = 4096,
        kernel_size: int = 7,
    ):
        super().__init__()
        self.embed = nn.Conv1d(input_dim, dim, kernel_size, padding=kernel_size // 2)
        self.norm = nn.LayerNorm(dim)
        self.convnext = nn.ModuleList(
            [_ConvNeXtBlockGamma(dim, hidden_dim, kernel_size) for _ in range(num_layers)]
        )
        self.final_layer_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``(B, input_dim, T)`` -> ``(B, T, dim)``."""
        h = self.embed(x)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            h = block(h)
        return self.final_layer_norm(h.transpose(1, 2))


class ISTFTHead(nn.Module):
    """Predict a complex STFT and invert it to a waveform.

    The linear layer emits ``n_fft + 2`` values per frame: magnitude and phase
    for ``n_fft // 2 + 1`` bins.  Magnitude is exponentiated and clipped:
    without the clip a single over-confident bin explodes the output.

    The inverse transform uses ``same`` padding rather than ``center``: the
    released vocoder was trained with that convention, and ``torch.istft``
    cannot express it (its NOLA check fails at the edges), so the overlap-add
    is done by hand and the padding trimmed afterwards.
    """

    def __init__(self, dim: int, n_fft: int = 1920, hop_length: int = 480, clip_val: float = 1e2):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.clip_val = clip_val
        self.out = nn.Linear(dim, n_fft + 2)
        self.istft = nn.Module()
        self.istft.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``(B, T, dim)`` -> ``(B, 1, T * hop)``."""
        x = self.out(x).transpose(1, 2)  # (B, n_fft+2, T)
        mag, p = x.chunk(2, dim=1)
        mag = torch.clamp(torch.exp(mag), max=self.clip_val)
        # The head predicts an unconstrained phase angle, so wrap it explicitly
        # into the complex plane with cos/sin rather than torch.polar.
        spec = mag * (torch.cos(p) + 1j * torch.sin(p))
        wav = self._istft_same(spec)
        return wav.unsqueeze(1)

    def _istft_same(self, spec: torch.Tensor) -> torch.Tensor:
        """Overlap-add with ``same`` padding, matching the training STFT."""
        window = self.istft.window.to(spec.device)
        frames = torch.fft.irfft(spec, n=self.n_fft, dim=1)  # (B, n_fft, T)
        frames = frames * window[None, :, None]
        b, n, t = frames.shape
        out_len = self.hop_length * (t - 1) + n
        audio = torch.zeros(b, out_len, device=spec.device, dtype=frames.dtype)
        norm = torch.zeros(out_len, device=spec.device, dtype=frames.dtype)
        win_sq = window**2
        for i in range(t):
            s = i * self.hop_length
            audio[:, s : s + n] += frames[:, :, i]
            norm[s : s + n] += win_sq
        audio = audio / norm.clamp(min=1e-8)[None, :]
        # "same" padding trims (win_length - hop_length) / 2 samples each side
        pad = (self.n_fft - self.hop_length) // 2
        return audio[:, pad : pad + t * self.hop_length]


class VocosVocoder(nn.Module):
    """Vocos: ConvNeXt backbone + ISTFT head."""

    def __init__(
        self,
        input_dim: int = 128,
        dim: int = 1024,
        num_layers: int = 30,
        hidden_dim: int = 4096,
        n_fft: int = 1920,
        hop_length: int = 480,
    ):
        super().__init__()
        self.backbone = VocosBackbone(input_dim, dim, num_layers, hidden_dim)
        self.head = ISTFTHead(dim, n_fft, hop_length)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(mel))


# ---------------------------------------------------------------------------
# public wrapper
# ---------------------------------------------------------------------------
class Vocoder(nn.Module):
    """Pluggable mel-to-waveform module."""

    def __init__(self, backend: str = "soulx"):
        super().__init__()
        self.backend = backend
        self.model: Optional[nn.Module] = None
        if backend == "soulx":
            self.model = VocosVocoder()

    def set_network(self, network: nn.Module) -> None:
        self.model = network

    def forward(
        self,
        mel: torch.Tensor,
        f0: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Convert mel to waveform.

        ``mel`` is ``(B, M, T)``.  Returns ``(B, 1, T * hop_size)``.
        """
        if self.backend == "null" or self.model is None:
            return self._null_vocoder(mel)
        if self.backend == "refinegan":
            return self.model(mel, f0=f0, noise=noise)
        return self.model(mel)

    @staticmethod
    def _null_vocoder(mel: torch.Tensor) -> torch.Tensor:
        n = mel.shape[-1] * AUDIO.hop_size
        return torch.zeros(mel.shape[0], 1, n, device=mel.device, dtype=mel.dtype)


# ---------------------------------------------------------------------------
# mel front-end module (carried inside the checkpoint)
# ---------------------------------------------------------------------------
class _MelBuffers(nn.Module):
    """Holds the mel filterbank and analysis window as checkpoint tensors."""

    def __init__(self, n_mels: int = 128, n_fft: int = 1920):
        super().__init__()
        from ...audio.processing import mel_basis

        self.register_buffer("mel_basis", torch.from_numpy(mel_basis()))
        self.register_buffer("hann_window", torch.hann_window(n_fft))


class MelModule(nn.Module):
    """Log-mel analysis matching the model's training front-end."""

    def __init__(self, n_mels: int = 128, n_fft: int = 1920):
        super().__init__()
        self.model = _MelBuffers(n_mels, n_fft)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """``audio`` is ``(B, N)`` or ``(N,)`` -> normalised log-mel ``(B, n_mels, T)``."""
        if audio.dim() == 1:
            audio = audio[None, :]
        # The released front-end pads by (n_fft - hop) / 2 and runs the STFT
        # without centring, which yields exactly N // hop frames.
        pad = (AUDIO.n_fft - AUDIO.hop_size) // 2
        audio = F.pad(audio.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec = torch.stft(
            audio,
            n_fft=AUDIO.n_fft,
            hop_length=AUDIO.hop_size,
            win_length=AUDIO.win_size,
            window=self.model.hann_window.to(audio.device),
            center=False,
            return_complex=True,
        )
        mag = spec.abs()
        mel = torch.matmul(self.model.mel_basis.to(audio.device), mag)
        logmel = torch.log(mel.clamp(min=1e-5))
        return (logmel - AUDIO.mel_mean) / float(np.sqrt(AUDIO.mel_var))
