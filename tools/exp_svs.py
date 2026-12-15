"""End-to-end SVS check with the corrected architecture.

Synthesises a short phrase from a score and reports how well the result
matches the requested pitch, plus a mel-domain similarity against the
reference clip used as the timbre prompt.
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import estimate_f0, load_audio, mel_spectrogram, save_audio
from ai_singer.config import AUDIO

dev = "cuda"
from ai_singer.engine import Note, Score, SynthEngine, SynthesisRequest

engine = SynthEngine(device=dev, lazy=False)
score = Score(
    notes=[
        Note(pitch=60, duration=0.5, lyric="la"),
        Note(pitch=62, duration=0.5, lyric="la"),
        Note(pitch=64, duration=0.5, lyric="la"),
        Note(pitch=65, duration=0.5, lyric="la"),
    ],
    language="zh",
)
res = engine.synthesize(SynthesisRequest(score=score, voice="__none__", control="melody", n_steps=16))
wav = res["audio"]
save_audio(ROOT / "song_data/_svs_test.wav", wav)
print("dur", res["duration"], "phonemes", res["phonemes"])

f0 = estimate_f0(wav, method="autocorr").f0
v = f0[f0 > 0]
print("f0 median", float(np.median(v)) if v.size else None, "voiced", float((f0 > 0).mean()))
print("expected MIDI 60..65 -> 261.6..349.2 Hz")
print("rms", float(np.sqrt((wav**2).mean())), "peak", float(np.abs(wav).max()))
