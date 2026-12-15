"""Shift-robust check of the vocoder: compare mel spectra, search best lag."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import load_audio
from ai_singer.models.modules.vocoder import MelModule, Vocoder

dev = "cuda"
sd = torch.load(ROOT / "pretrained_models/SoulX-Singer/model.pt", map_location="cpu", weights_only=True)
sd = sd.get("state_dict", sd)
mel_mod = MelModule().to(dev)
mel_mod.load_state_dict({k[len("mel.") :]: v for k, v in sd.items() if k.startswith("mel.")})
voc = Vocoder(backend="soulx").to(dev)
voc.load_state_dict({k[len("vocoder.") :]: v for k, v in sd.items() if k.startswith("vocoder.")})
mel_mod.eval()
voc.eval()

audio = load_audio(ROOT / "song_data/pgx11.mp3")[: 24000 * 4]
a = torch.from_numpy(audio)[None, :].to(dev)
with torch.no_grad():
    mel = mel_mod(a)
    wav = voc(mel)[0, 0]
    mel_out = mel_mod(wav[None, :])

mi = mel[0].cpu().numpy()
mo = mel_out[0].cpu().numpy()
print("mel in", mi.shape, "mel out", mo.shape)
n = min(mi.shape[1], mo.shape[1])
for lag in range(-4, 5):
    i0, o0 = max(0, lag), max(0, -lag)
    k = n - abs(lag)
    c = [np.corrcoef(mi[b, i0 : i0 + k], mo[b, o0 : o0 + k])[0, 1] for b in range(0, 128, 8)]
    print(f"  lag {lag:+d}: mel corr {np.nanmean(c):+.3f}")

# sample-level best lag
x = a[0].cpu().numpy()
y = wav.cpu().numpy()
n = min(len(x), len(y))
X = np.fft.rfft(x[:n], 2 * n)
Y = np.fft.rfft(y[:n], 2 * n)
cc = np.fft.irfft(X * np.conj(Y))
lag = int(np.argmax(np.abs(cc)))
print("best sample lag", lag, "peak corr", float(cc[lag] / (np.linalg.norm(x[:n]) * np.linalg.norm(y[:n]))))
