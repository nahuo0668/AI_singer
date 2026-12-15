"""Per-note pitch check with a higher-resolution F0 estimator."""

import sys
from pathlib import Path

import numpy as np
import librosa

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.config import AUDIO
from ai_singer.engine import Note, Score, SynthEngine, SynthesisRequest

engine = SynthEngine(device="cuda", lazy=False)
notes = [Note(pitch=p, duration=0.6, lyric="aa") for p in (40, 45, 48, 52, 55, 60, 64, 67, 72, 76)]
score = Score(notes=notes, language="zh")
res = engine.synthesize(SynthesisRequest(score=score, voice="__none__", control="melody", n_steps=16))
wav = res["audio"]

f0 = librosa.yin(wav, fmin=60, fmax=1200, sr=AUDIO.sample_rate, frame_length=1920, hop_length=AUDIO.hop_size)
for i, n in enumerate(notes):
    seg = f0[int(i * n.duration * 50) : int((i + 1) * n.duration * 50)]
    seg = seg[np.isfinite(seg)]
    exp = 440 * 2 ** ((n.pitch - 69) / 12)
    got = float(np.median(seg)) if seg.size else float("nan")
    print(f"  midi {n.pitch:3d} expect {exp:7.1f} got {got:7.1f}  cents {1200*np.log2(got/exp):+7.1f}")
