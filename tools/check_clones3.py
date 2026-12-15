"""Timbre check using the time-averaged spectral envelope, not raw mel correlation."""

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


def env(m):
    # average log-mel over time, then remove the overall level so only the
    # spectral shape (timbre) remains
    e = m.mean(axis=1)
    return e - e.mean()


def dist(a, b):
    return float(np.linalg.norm(env(a) - env(b)))


print("spectral-envelope distance (lower = more similar timbre)")
print("        " + "  ".join(f"{n:>6s}" for n in names) + "     best")
hits = 0
for n in names:
    row = [dist(renders[n], prompts[c]) for c in names]
    best = names[int(np.argmin(row))]
    hits += best == n
    print(f" {n:>6s} " + "  ".join(f"{v:6.2f}" for v in row) + f"   {best}")
print(f"\nown prompt matched: {hits}/6")

# how different are the prompts from each other in the first place?
print("\nprompt-vs-prompt distances")
for a in names:
    print(f" {a:>6s} " + "  ".join(f"{dist(prompts[a], prompts[b]):6.2f}" for b in names))
