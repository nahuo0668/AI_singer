"""Did the SVC keep the song's performance (timing/pitch) and change the timbre?

Pitch is compared in *relative* terms: the conversion intentionally shifts the
register, so what matters is whether the melodic contour tracks the source.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import estimate_f0, load_audio, mel_spectrogram

src = load_audio(ROOT / "song_data/bantangzhuyi_vocals.mp3")
out = load_audio(ROOT / "song_data/outputs/_svc_smoke.wav")
ref = load_audio(ROOT / "song_data/pgx11.mp3")
print(f"src {len(src)/24000:.1f}s  out {len(out)/24000:.1f}s  rms src {np.sqrt((src**2).mean()):.3f} out {np.sqrt((out**2).mean()):.3f}")

fs = estimate_f0(src, method="autocorr").f0
fo = estimate_f0(out, method="autocorr").f0
n = min(len(fs), len(fo))
fs, fo = fs[:n], fo[:n]
both = (fs > 0) & (fo > 0)
print(f"voiced overlap {both.mean():.1%} of frames")

# contour correlation after removing the constant register offset
cents = 1200 * np.log2(fo[both] / fs[both])
print(f"median offset {np.median(cents):+7.1f} cents, IQR {np.percentile(cents,75)-np.percentile(cents,25):7.1f} cents")
print(f"within +-50 cents of the median: {np.mean(np.abs(cents - np.median(cents)) < 50):.1%}")


def env(m):
    e = m.mean(axis=1)
    return e - e.mean()


ms, mo, mr = mel_spectrogram(src), mel_spectrogram(out), mel_spectrogram(ref)
print(f"\ntimbre distance  source->output {np.linalg.norm(env(ms)-env(mo)):.2f}")
print(f"timbre distance  reference->output {np.linalg.norm(env(mr)-env(mo)):.2f}")
print(f"timbre distance  source->reference {np.linalg.norm(env(ms)-env(mr)):.2f}")
