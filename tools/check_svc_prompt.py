"""Is the reference prompt actually steering the SVC timbre?

Convert the same source slice with two very different references (jx = high
female-ish, pgx = low male-ish) and see whether the outputs differ.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import load_audio, mel_spectrogram, save_audio
from ai_singer.conversion import SVCEngine

OUT = ROOT / "song_data/outputs"
engine = SVCEngine(device="cuda", lazy=False)

src = load_audio(ROOT / "song_data/bantangzhuyi_vocals.mp3")[: 24000 * 10]
refs = {"jx": "jx11.mp3", "pgx": "pgx11.mp3"}
outs = {}
for label, f in refs.items():
    ref_mel = mel_spectrogram(load_audio(ROOT / f"song_data/{f}")[: 24000 * 10])
    wav = engine.convert_segment(src, ref_mel, pitch_shift=0, n_steps=16, cfg=3.0)
    outs[label] = wav
    save_audio(OUT / f"_svc_ref_{label}.wav", wav)


def env(m):
    e = m.mean(axis=1)
    return e - e.mean()


mj = mel_spectrogram(outs["jx"])
mp = mel_spectrogram(outs["pgx"])
ms = mel_spectrogram(src)
rj = env(mel_spectrogram(load_audio(ROOT / "song_data/jx11.mp3")[: 24000 * 10]))
rp = env(mel_spectrogram(load_audio(ROOT / "song_data/pgx11.mp3")[: 24000 * 10]))

print(f"output jx vs output pgx   {np.linalg.norm(env(mj)-env(mp)):.3f}  (0 would mean the prompt is ignored)")
print(f"out-jx -> ref-jx {np.linalg.norm(env(mj)-rj):.3f}   out-jx -> ref-pgx {np.linalg.norm(env(mj)-rp):.3f}")
print(f"out-pgx -> ref-jx {np.linalg.norm(env(mp)-rj):.3f}   out-pgx -> ref-pgx {np.linalg.norm(env(mp)-rp):.3f}")
print(f"source  -> ref-jx {np.linalg.norm(env(ms)-rj):.3f}   source  -> ref-pgx {np.linalg.norm(env(ms)-rp):.3f}")

# frame-wise waveform difference
n = min(len(outs["jx"]), len(outs["pgx"]))
print(f"waveform corr between the two outputs: {np.corrcoef(outs['jx'][:n], outs['pgx'][:n])[0,1]:+.3f}")
