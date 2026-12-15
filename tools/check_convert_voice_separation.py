"""Confirm two different library voices produce audibly different replacements."""

import sys
from pathlib import Path

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

import numpy as np

from ai_singer.audio.processing import load_audio, mel_spectrogram
from ai_singer.conversion import SVCEngine, SVCRequest

eng = SVCEngine(lazy=True)
src = ROOT / "song_data/bantangzhuyi_vocals.mp3"
out_dir = ROOT / "data/projects/_renders"

voices = sys.argv[1:]
mels = {}
for name in voices:
    out = out_dir / f"cmp_{name.replace(' ', '_')}.wav"
    res = eng.convert(SVCRequest(source=src, reference=name, output_path=out, n_steps=4, segment_seconds=6))
    m = mel_spectrogram(load_audio(out))
    mels[name] = m.mean(axis=1)
    print(f"{name:24s} shift={res['pitch_shift']:+d} dur={res['duration']:.1f}s")

names = list(mels)
for i in range(len(names)):
    for k in range(i + 1, len(names)):
        a, b = mels[names[i]], mels[names[k]]
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        print(f"{names[i]} vs {names[k]}: cosine={cos:.4f} l2={np.linalg.norm(a - b):.3f}")
