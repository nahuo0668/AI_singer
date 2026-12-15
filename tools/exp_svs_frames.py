"""Frame-level F0 around the two failing notes (midi 55 and 60)."""

import sys
from pathlib import Path

import numpy as np
import librosa

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.config import AUDIO
from ai_singer.engine import Note, Score, SynthEngine, SynthesisRequest

engine = SynthEngine(device="cuda", lazy=False)
notes = [Note(pitch=p, duration=0.6, lyric="aa") for p in (52, 55, 60, 64)]
score = Score(notes=notes, language="zh")
res = engine.synthesize(SynthesisRequest(score=score, voice="__none__", control="melody", n_steps=16))
wav = res["audio"]
f0 = librosa.yin(wav, fmin=60, fmax=1200, sr=AUDIO.sample_rate, frame_length=1920, hop_length=AUDIO.hop_size)

for i, n in enumerate(notes):
    seg = f0[int(i * n.duration * 50) : int((i + 1) * n.duration * 50)]
    exp = 440 * 2 ** ((n.pitch - 69) / 12)
    print(f"midi {n.pitch} expect {exp:6.1f}: ", " ".join(f"{v:5.0f}" for v in seg[::2]))

# energy envelope, to see if a note is simply silent
env = np.abs(wav)
for i, n in enumerate(notes):
    seg = env[int(i * n.duration * AUDIO.sample_rate) : int((i + 1) * n.duration * AUDIO.sample_rate)]
    print(f"midi {n.pitch} rms {np.sqrt((seg**2).mean()):.3f}")
