"""Per-note pitch accuracy of the SVS path, and the effect of pitch_shift."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import estimate_f0
from ai_singer.engine import Note, Score, SynthEngine, SynthesisRequest

engine = SynthEngine(device="cuda", lazy=False)
notes = [Note(pitch=p, duration=0.6, lyric="aa") for p in (48, 55, 60, 67, 72)]
score = Score(notes=notes, language="zh")

for shift in (0,):
    res = engine.synthesize(
        SynthesisRequest(score=score, voice="__none__", control="melody", pitch_shift=shift, n_steps=16)
    )
    wav = res["audio"]
    f0 = estimate_f0(wav, method="autocorr").f0
    fr = 50
    print(f"pitch_shift={shift}")
    for i, n in enumerate(notes):
        seg = f0[int(i * n.duration * fr) : int((i + 1) * n.duration * fr)]
        v = seg[seg > 0]
        exp = 440 * 2 ** ((n.pitch - 69) / 12)
        got = float(np.median(v)) if v.size else float("nan")
        print(f"  midi {n.pitch:3d} expect {exp:7.1f} got {got:7.1f}  ratio {got/exp:5.2f}")
