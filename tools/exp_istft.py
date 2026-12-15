"""Verify the hand-rolled ISTFT is the inverse of the released analysis STFT."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.models.modules.vocoder import ISTFTHead

torch.manual_seed(0)
head = ISTFTHead(dim=8)
n_fft, hop = head.n_fft, head.hop_length
win = head.istft.window

x = torch.randn(1, 48000)
pad = (n_fft - hop) // 2
xp = F.pad(x.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
spec = torch.stft(xp, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=False, return_complex=True)
print("spec", tuple(spec.shape))

y = head._istft_same(spec)
print("out", tuple(y.shape), "in", tuple(x.shape))
n = min(y.shape[-1], x.shape[-1])
print("corr", float(torch.corrcoef(torch.stack([x[0, :n], y[0, :n]]))[0, 1]))
print("max abs err", float((x[0, :n] - y[0, :n]).abs().max()))
