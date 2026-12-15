"""Compare my mel front-end against the checkpoint's own mel buffers."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import load_audio, mel_basis
from ai_singer.config import AUDIO
from ai_singer.models.modules.vocoder import MelModule

sd = torch.load(ROOT / "pretrained_models/SoulX-Singer/model.pt", map_location="cpu", weights_only=True)
sd = sd.get("state_dict", sd)
ck_basis = sd["mel.model.mel_basis"]
ck_win = sd["mel.model.hann_window"]
my_basis = torch.from_numpy(mel_basis())
my_win = torch.hann_window(AUDIO.n_fft)
print("mel_basis max diff", float((ck_basis - my_basis).abs().max()), "shapes", tuple(ck_basis.shape), tuple(my_basis.shape))
print("hann max diff", float((ck_win - my_win).abs().max()))

dev = "cuda"
mel_mod = MelModule().to(dev)
mel_mod.load_state_dict({k[len("mel.") :]: v for k, v in sd.items() if k.startswith("mel.")})

audio = load_audio(ROOT / "song_data/pgx11.mp3")[: 24000 * 2]
a = torch.from_numpy(audio)[None, :].to(dev)
with torch.no_grad():
    mine = mel_mod(a)
print("mel", tuple(mine.shape), "mean", float(mine.mean()), "std", float(mine.std()))
