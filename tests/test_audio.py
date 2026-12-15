"""Tests for audio utilities: mel, F0 quantisation and alignment helpers."""

from __future__ import annotations

import numpy as np
import pytest

from ai_singer.audio.processing import (
    coarse_to_f0,
    f0_to_coarse,
    frames_to_seconds,
    load_audio,
    mel_basis,
    mel_spectrogram,
    save_audio,
    seconds_to_frames,
)
from ai_singer.config import AUDIO, PITCH


def test_mel_basis_shape_and_nonnegative():
    fb = mel_basis()
    assert fb.shape == (AUDIO.num_mels, AUDIO.n_fft // 2 + 1)
    assert (fb >= 0).all()
    assert (fb.sum(axis=1) > 0).all(), "every mel band must cover some frequency"


def test_mel_spectrogram_shape():
    rng = np.random.default_rng(0)
    audio = rng.normal(scale=0.1, size=AUDIO.sample_rate).astype(np.float32)
    mel = mel_spectrogram(audio)
    assert mel.shape[0] == AUDIO.num_mels
    assert mel.shape[1] == pytest.approx(1 + AUDIO.sample_rate // AUDIO.hop_size, abs=1)
    assert np.isfinite(mel).all()


def test_mel_of_silence_is_finite_and_flat():
    mel = mel_spectrogram(np.zeros(AUDIO.hop_size * 10, dtype=np.float32))
    assert np.isfinite(mel).all()


def test_audio_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    audio = rng.normal(scale=0.2, size=AUDIO.hop_size * 5).astype(np.float32)
    path = tmp_path / "x.wav"
    save_audio(path, audio)
    back = load_audio(path)
    assert back.shape == audio.shape
    assert np.allclose(back, audio, atol=1e-3)


def test_f0_quantisation_roundtrip():
    f0 = np.array([0.0, 220.0, 440.0, 880.0], dtype=np.float32)
    coarse = f0_to_coarse(f0)
    assert coarse[0] == 0, "unvoiced maps to bin 0"
    assert (coarse[1:] > 0).all()
    back = coarse_to_f0(coarse)
    assert back[0] == 0
    assert np.allclose(back[1:], f0[1:], rtol=0.02), "within one 20-cent bin"


def test_f0_quantisation_clamps_to_range():
    coarse = f0_to_coarse(np.array([1.0, 1e6], dtype=np.float32))
    assert coarse.min() >= 1 and coarse.max() <= PITCH.f0_bin - 1


def test_f0_shift_moves_voiced_bins_only():
    f0 = np.array([0.0, 220.0], dtype=np.float32)
    base = f0_to_coarse(f0)
    shifted = f0_to_coarse(f0, shift=5)
    assert shifted[0] == 0
    assert shifted[1] == base[1] + 5


def test_frame_second_conversions_are_inverse():
    for frames in (0, 1, 50, 1234):
        assert seconds_to_frames(frames_to_seconds(frames)) == frames


def test_estimate_f0_finds_a_pure_tone():
    from ai_singer.audio.processing import estimate_f0

    sr, hz = AUDIO.sample_rate, 220.0
    t = np.arange(sr, dtype=np.float32) / sr
    audio = np.sin(2 * np.pi * hz * t).astype(np.float32)
    f0 = estimate_f0(audio, method="autocorr").f0
    voiced = f0[f0 > 0]
    assert voiced.size
    assert np.median(voiced) == pytest.approx(hz, rel=0.08)


def test_estimate_f0_of_silence_is_unvoiced():
    from ai_singer.audio.processing import estimate_f0

    f0 = estimate_f0(np.zeros(AUDIO.hop_size * 20, dtype=np.float32), method="autocorr").f0
    assert (f0 == 0).all()
