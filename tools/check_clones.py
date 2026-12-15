"""Check that the six cloned samples are actually distinct voices."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import load_audio, mel_spectrogram

names = ["jx11", "jx22", "jx33", "pgx11", "pgx22", "pgx33"]
mels = {n: mel_spectrogram(load_audio(ROOT / f"song_data/outputs/clone_{n}.wav")) for n in names}


def corr(a, b):
    n = min(a.shape[1], b.shape[1])
    return float(np.nanmean([np.corrcoef(a[i, :n], b[i, :n])[0, 1] for i in range(a.shape[0])]))


print("pairwise mel correlation of the rendered samples")
print("       " + "  ".join(f"{n:>6s}" for n in names))
for a in names:
    row = "  ".join(f"{corr(mels[a], mels[b]):+6.2f}" for b in names)
    print(f"{a:>6s} {row}")

# each sample should be closest to its own source clip
print("\nclosest source clip for each sample")
for n in names:
    dists = {c: corr(mels[n], mel_spectrogram(load_audio(ROOT / f"song_data/{c}.mp3"))[:, :400]) for c in names}
    best = max(dists, key=dists.get)
    print(f"  {n:>6s} -> {best:>6s} ({dists[best]:+.3f})   own-rank {sorted(dists, key=dists.get, reverse=True).index(n)+1}/6")
