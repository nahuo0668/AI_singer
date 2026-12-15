"""Do the voice's stored reference prompt and its render agree?

The fair test is not "does the render match the raw source clip" (different
melody), but "does the prompt mel actually steer the render" -- i.e. is each
render closest to its own prompt rather than to another voice's prompt.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import load_audio, mel_spectrogram
from ai_singer.voices import VoiceLibrary

names = ["jx11", "jx22", "jx33", "pgx11", "pgx22", "pgx33"]
lib = VoiceLibrary()
prompts = {n: np.load(lib.require(f"voice-{n}").meta["reference_mel"]) for n in names}
renders = {n: mel_spectrogram(load_audio(ROOT / f"song_data/outputs/clone_{n}.wav")) for n in names}


def corr(a, b, frames=200):
    n = min(a.shape[1], b.shape[1], frames)
    return float(np.nanmean([np.corrcoef(a[i, :n], b[i, :n])[0, 1] for i in range(a.shape[0])]))


print("render vs prompt (rows render, cols prompt)")
print("       " + "  ".join(f"{n:>6s}" for n in names))
hits = 0
for n in names:
    row = []
    for c in names:
        row.append(corr(renders[n], prompts[c]))
    best = names[int(np.argmax(row))]
    hits += best == n
    print(f"{n:>6s} " + "  ".join(f"{v:+.2f}" for v in row) + f"   best={best}")
print(f"\nown prompt matched: {hits}/6")
