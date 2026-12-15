"""SVC wiring check: does the conversion follow the source content and the prompt timbre?

The SVC checkpoint has no phoneme/note encoders -- its condition is the F0
contour plus a Whisper content feature, and the timbre comes from the mel
prompt.  This script measures which of those actually take effect.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import estimate_f0, load_audio, mel_spectrogram, save_audio


def mel_corr(a, b):
    n = min(a.shape[1], b.shape[1])
    a, b = a[:, :n], b[:, :n]
    vals = [np.corrcoef(a[i], b[i])[0, 1] for i in range(a.shape[0]) if a[i].std() > 1e-6 and b[i].std() > 1e-6]
    return float(np.nanmean(vals))


def f0_stats(ref, out):
    fr = estimate_f0(ref, method="autocorr").f0
    fo = estimate_f0(out, method="autocorr").f0
    n = min(len(fr), len(fo))
    fr, fo = fr[:n], fo[:n]
    both = (fr > 0) & (fo > 0)
    if both.sum() < 10:
        return float("nan"), float("nan")
    cents = 1200 * np.log2(fo[both] / fr[both])
    return float(np.median(cents)), float(np.mean(np.abs(cents) < 50))


src = load_audio(ROOT / "song_data/pgx11.mp3")
jx = load_audio(ROOT / "song_data/jx11.mp3")
pgx = load_audio(ROOT / "song_data/pgx22.mp3")
src_mel = mel_spectrogram(src)

for label in ["self", "ref"]:
    out = load_audio(ROOT / f"song_data/_exp_svc_{label}.wav")
    om = mel_spectrogram(out)
    cents, near = f0_stats(src, out)
    print(
        f"{label:5s} vs src: mel {mel_corr(src_mel, om):+.3f}  f0 cents {cents:+8.1f}  within50c {near:.1%}"
    )

print(
    f"jx11 vs pgx22 reference timbre distance: {abs(mel_corr(mel_spectrogram(jx), mel_spectrogram(pgx))):.3f}"
)
