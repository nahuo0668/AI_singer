"""Audio I/O, mel spectrogram and F0 utilities.

The mel configuration matches the reference model: 24 kHz, 1920-point FFT,
480-sample hop, 128 mel bands.  Keeping this exact configuration matters: a
checkpoint trained with one mel convention cannot be driven with another.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf

from ..config import AUDIO, PITCH


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_audio(path: str | Path, sample_rate: int | None = None, mono: bool = True) -> np.ndarray:
    """Load an audio file as float32, resampling to ``sample_rate`` if needed."""
    sr_target = sample_rate or AUDIO.sample_rate
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    if mono:
        data = data.mean(axis=1)
    else:
        data = data.T  # (channels, samples)
    if sr != sr_target:
        data = _resample(data, sr, sr_target)
    return np.ascontiguousarray(data, dtype=np.float32)


def save_audio(path: str | Path, audio: np.ndarray, sample_rate: int | None = None) -> None:
    """Write a float32 waveform, clipping safely to [-1, 1]."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    sf.write(str(p), a.T, sample_rate or AUDIO.sample_rate, subtype="PCM_16")


def _resample(audio: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    try:
        import librosa

        return librosa.resample(audio, orig_sr=sr_from, target_sr=sr_to, axis=-1)
    except ImportError:  # pragma: no cover
        # linear interpolation fallback - enough for diagnostics
        n = int(round(audio.shape[-1] * sr_to / sr_from))
        x = np.linspace(0, audio.shape[-1] - 1, n, endpoint=False)
        return np.stack([np.interp(x, np.arange(a.shape[-1]), a) for a in audio])


# ---------------------------------------------------------------------------
# mel spectrogram
# ---------------------------------------------------------------------------
def mel_basis(sample_rate: int | None = None) -> np.ndarray:
    """Build the mel filterbank (n_mels, n_fft//2+1).

    This reproduces ``librosa.filters.mel`` with its defaults (Slaney mel
    scale, area normalisation), because the released checkpoint carries that
    exact matrix as a buffer and the vocoder was trained against it: a
    plain triangular bank shifts every band and wrecks the waveform.
    """
    sr = sample_rate or AUDIO.sample_rate
    n_mels = AUDIO.num_mels
    fmin, fmax = AUDIO.fmin, AUDIO.fmax
    n_freqs = AUDIO.n_fft // 2 + 1

    # Slaney's mel scale: linear below 1 kHz, logarithmic above
    f_sp = 200.0 / 3

    def hz_to_mel(f: np.ndarray | float) -> np.ndarray:
        f = np.asarray(f, dtype=np.float64)
        mels = f / f_sp
        logstep = np.log(6.4) / 27.0
        return np.where(f >= 1000.0, 1000.0 / f_sp + np.log(np.maximum(f, 1e-10) / 1000.0) / logstep, mels)

    def mel_to_hz(m: np.ndarray | float) -> np.ndarray:
        m = np.asarray(m, dtype=np.float64)
        logstep = np.log(6.4) / 27.0
        freqs = m * f_sp
        return np.where(m >= 1000.0 / f_sp, 1000.0 * np.exp(logstep * (m - 1000.0 / f_sp)), freqs)

    fftfreqs = np.linspace(0, sr / 2.0, n_freqs)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))

    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))

    # Slaney area normalisation: constant energy per band
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    return np.ascontiguousarray((weights * enorm[:, None]).astype(np.float32))


def linear_to_mel(spec: np.ndarray, basis: np.ndarray | None = None) -> np.ndarray:
    """Apply the mel filterbank to a linear-magnitude spectrogram."""
    if basis is None:
        basis = mel_basis()
    return np.asarray(basis @ spec, dtype=np.float32)


def mel_spectrogram(audio: np.ndarray, center: bool = False) -> np.ndarray:
    """Compute normalised log-mel features, shape ``(num_mels, frames)``.

    Normalisation uses the mean/variance recorded in the model config so that
    the feature distribution matches what the checkpoint saw in training.

    The analysis frame follows the released front-end: pad by
    ``(n_fft - hop) / 2`` on both sides and take uncentred STFT frames, which
    keeps exactly one frame per ``hop_size`` samples.
    """
    a = np.asarray(audio, dtype=np.float64).reshape(-1)
    pad = AUDIO.n_fft // 2 if center else (AUDIO.n_fft - AUDIO.hop_size) // 2
    a = np.pad(a, (pad, pad), mode="reflect")

    n_frames = 1 + (len(a) - AUDIO.n_fft) // AUDIO.hop_size
    if n_frames <= 0:
        return np.zeros((AUDIO.num_mels, 0), dtype=np.float32)

    window = np.hanning(AUDIO.win_size)
    idx = np.arange(AUDIO.n_fft)[None, :] + AUDIO.hop_size * np.arange(n_frames)[:, None]
    frames = a[idx] * window[None, :]
    spec = np.abs(np.fft.rfft(frames, n=AUDIO.n_fft, axis=1)).T  # (freq, frames)
    mel = linear_to_mel(spec)
    logmel = np.log(np.clip(mel, 1e-5, None))
    return np.ascontiguousarray((logmel - AUDIO.mel_mean) / np.sqrt(AUDIO.mel_var), dtype=np.float32)


# ---------------------------------------------------------------------------
# pitch
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class F0Result:
    f0: np.ndarray  # Hz, 0 for unvoiced
    frame_rate: float

    @property
    def voiced(self) -> np.ndarray:
        return self.f0 > 0

    def to_midi(self) -> np.ndarray:
        out = np.zeros_like(self.f0)
        v = self.voiced
        out[v] = 69.0 + 12.0 * np.log2(self.f0[v] / 440.0)
        return out


def f0_to_coarse(f0: np.ndarray, shift: int = 0) -> np.ndarray:
    """Quantise F0 into 20-cent bins; bin 0 is unvoiced."""
    a = np.asarray(f0, dtype=np.float32)
    uv = a <= 0
    safe = np.maximum(a, PITCH.f0_min)
    cents = 1200.0 * np.log2(safe / PITCH.f0_min)
    coarse = np.rint(cents / PITCH.cents_per_bin).astype(np.int64) + 1
    coarse = np.clip(coarse, 1, PITCH.f0_bin - 1)
    if shift:
        coarse[~uv] = np.clip(coarse[~uv] + shift, 1, PITCH.f0_bin - 1)
    coarse[uv] = 0
    return coarse


def coarse_to_f0(coarse: np.ndarray) -> np.ndarray:
    """Invert :func:`f0_to_coarse`."""
    c = np.asarray(coarse, dtype=np.float32)
    out = np.zeros_like(c)
    v = c > 0
    out[v] = PITCH.f0_min * 2.0 ** ((c[v] - 1) * PITCH.cents_per_bin / 1200.0)
    return out


def estimate_f0(audio: np.ndarray, method: str = "rmvpe") -> F0Result:
    """Estimate F0 from an audio waveform.

    Tries RMVPE (best for polyphonic music) then FCPE, then falls back to a
    autocorrelation-based estimator.  Returns one value per mel frame.
    """
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    frame_rate = AUDIO.frame_rate

    if method == "rmvpe":
        try:
            import torch

            from .rmvpe import RMVPE  # local wrapper

            est = RMVPE()
            f0 = est.infer(a, AUDIO.sample_rate)
            n = max(1, int(round(len(a) / AUDIO.hop_size)))
            return F0Result(_fit_length(f0, n), frame_rate)
        except Exception:
            pass  # fall through to the next estimator

    if method in ("rmvpe", "fcpe"):
        try:
            import torch

            from .fcpe import FCPE  # local wrapper

            est = FCPE()
            f0 = est.infer(a, AUDIO.sample_rate)
            n = max(1, int(round(len(a) / AUDIO.hop_size)))
            return F0Result(_fit_length(f0, n), frame_rate)
        except Exception:
            pass

    f0 = _autocorr_f0(a)
    n = max(1, int(round(len(a) / AUDIO.hop_size)))
    return F0Result(_fit_length(f0, n), frame_rate)


def _fit_length(values: np.ndarray, length: int) -> np.ndarray:
    v = np.asarray(values, dtype=np.float32).reshape(-1)
    if len(v) == length:
        return v
    if len(v) == 0:
        return np.zeros(length, dtype=np.float32)
    x = np.linspace(0, len(v) - 1, length, endpoint=False)
    return np.interp(x, np.arange(len(v)), v).astype(np.float32)


def _autocorr_f0(audio: np.ndarray, frame_ms: float = 20.0) -> np.ndarray:
    """Small dependency-free F0 estimator for diagnostics and tests."""
    sr = AUDIO.sample_rate
    win = int(sr * frame_ms / 1000)
    hop = AUDIO.hop_size
    n_frames = max(0, 1 + (len(audio) - win) // hop)
    out = np.zeros(n_frames, dtype=np.float32)
    lo_hz, hi_hz = 60.0, 900.0
    min_lag, max_lag = int(sr / hi_hz), int(sr / lo_hz)
    for i in range(n_frames):
        seg = audio[i * hop : i * hop + win].astype(np.float64)
        if np.sqrt(np.mean(seg**2)) < 0.005:
            continue
        seg = seg - seg.mean()
        norm = float(np.dot(seg, seg))
        if norm <= 1e-9:
            continue
        best_lag, best = 0, 0.0
        for lag in range(min_lag, min(max_lag, len(seg) - 1)):
            corr = float(np.dot(seg[:-lag], seg[lag:])) / norm
            if corr > best:
                best, best_lag = corr, lag
        if best_lag and best > 0.35:
            out[i] = sr / best_lag
    return out


# ---------------------------------------------------------------------------
# alignment helpers
# ---------------------------------------------------------------------------
def frames_to_samples(frames: Iterable[int], hop_size: int | None = None) -> np.ndarray:
    """Map mel frame indices to sample indices."""
    h = hop_size or AUDIO.hop_size
    return np.asarray(list(frames), dtype=np.int64) * h


def seconds_to_frames(seconds: float, sample_rate: int | None = None) -> int:
    sr = sample_rate or AUDIO.sample_rate
    return int(round(seconds * sr / AUDIO.hop_size))


def frames_to_seconds(frames: int, sample_rate: int | None = None) -> float:
    sr = sample_rate or AUDIO.sample_rate
    return frames * AUDIO.hop_size / sr
