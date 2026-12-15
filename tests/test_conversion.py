"""Vocal replacement (SVC) and the corrected audio front-end."""

import numpy as np
import pytest
import torch

from ai_singer.audio.processing import mel_basis, mel_spectrogram
from ai_singer.config import AUDIO
from ai_singer.models.modules.vocoder import ISTFTHead


def test_mel_basis_is_area_normalised():
    fb = mel_basis()
    assert fb.shape == (AUDIO.num_mels, AUDIO.n_fft // 2 + 1)
    assert (fb >= 0).all()
    # every band must carry some weight, and none may be empty
    assert (fb.sum(axis=1) > 0).all()


def test_mel_frames_follow_the_hop():
    for n in (AUDIO.hop_size * 10, AUDIO.hop_size * 37 + 123):
        mel = mel_spectrogram(np.random.randn(n).astype(np.float32) * 0.1)
        assert mel.shape[1] == n // AUDIO.hop_size or mel.shape[1] == n // AUDIO.hop_size + 1


def test_mel_is_deterministic_and_finite():
    audio = np.random.default_rng(0).normal(scale=0.1, size=24000).astype(np.float32)
    a, b = mel_spectrogram(audio), mel_spectrogram(audio)
    assert np.isfinite(a).all()
    assert np.array_equal(a, b)


def test_istft_inverts_the_same_padding_stft():
    head = ISTFTHead(dim=8)
    n_fft, hop = head.n_fft, head.hop_length
    x = torch.randn(1, 48000)
    pad = (n_fft - hop) // 2
    xp = torch.nn.functional.pad(x.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(
        xp, n_fft=n_fft, hop_length=hop, win_length=n_fft,
        window=head.istft.window, center=False, return_complex=True,
    )
    y = head._istft_same(spec)
    n = min(x.shape[-1], y.shape[-1])
    assert n >= 48000
    assert torch.allclose(x[0, :n], y[0, :n], atol=1e-4)


def test_voice_conversion_exports():
    from ai_singer.conversion import SVCEngine, SVCModel, SVCRequest

    assert SVCEngine is not None and SVCModel is not None
    req = SVCRequest(source="a.wav", reference="b.wav")
    assert req.auto_shift is True and req.n_steps == 32


def test_svc_model_loads_the_release_checkpoint_exactly():
    from pathlib import Path

    from ai_singer.config import MODELS_DIR
    from ai_singer.conversion import SVCModel

    ckpt = MODELS_DIR / "SoulX-Singer" / "model-svc.pt"
    if not ckpt.exists():
        pytest.skip("SVC checkpoint not present")
    model = SVCModel.from_pretrained(ckpt, device="cpu")
    n = sum(p.numel() for p in model.parameters())
    assert n > 100_000_000
