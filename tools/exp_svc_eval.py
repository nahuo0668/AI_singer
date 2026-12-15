import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import load_audio, mel_spectrogram, estimate_f0
from ai_singer.config import AUDIO


def corr(a, b):
    n = min(a.shape[1], b.shape[1])
    a, b = a[:, :n], b[:, :n]
    return float(np.mean([np.corrcoef(a[i], b[i])[0, 1] for i in range(a.shape[0]) if a[i].std() > 1e-6 and b[i].std() > 1e-6]))


def f0_compare(a, b):
    fa = estimate_f0(a, method="autocorr").f0
    fb = estimate_f0(b, method="autocorr").f0
    n = min(len(fa), len(fb))
    fa, fb = fa[:n], fb[:n]
    both = (fa > 0) & (fb > 0)
    if both.sum() < 10:
        return 0.0, 0.0
    cents = 1200 * np.log2(fb[both] / fa[both])
    return float(np.median(cents)), float(np.mean(np.abs(cents) < 50))


src = load_audio(ROOT / "song_data/pgx11.mp3")
for label in ["self", "ref"]:
    out = load_audio(ROOT / f"song_data/_exp_svc_{label}.wav")
    print(
        f"{label:5s} mel-corr vs src={corr(mel_spectrogram(src), mel_spectrogram(out)):+.3f}  "
        f"f0 median-cents={f0_compare(src, out)[0]:+7.1f}  f0 within-50c={f0_compare(src, out)[1]:.1%}"
    )
