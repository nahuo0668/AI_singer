"""Trace the vocoder stage by stage on a real mel."""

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

audio = load_audio(ROOT / "song_data/pgx11.mp3")[: 24000 * 2]
a = torch.from_numpy(audio)[None, :].to(dev)
with torch.no_grad():
    mel = mel_mod(a)
    m = voc.model
    h = m.backbone.embed(mel)
    print("after embed   ", tuple(h.shape), "mean", float(h.mean()), "std", float(h.std()))
    h = m.backbone.norm(h.transpose(1, 2)).transpose(1, 2)
    for i, blk in enumerate(m.backbone.convnext[:3]):
        h = blk(h)
        print(f"after block {i}", tuple(h.shape), "mean", float(h.mean()), "std", float(h.std()))
    for blk in m.backbone.convnext[3:]:
        h = blk(h)
    h = m.backbone.final_layer_norm(h.transpose(1, 2))
    print("after final   ", tuple(h.shape), "mean", float(h.mean()), "std", float(h.std()))
    out = m.head.out(h)
    mag, phase = out.transpose(1, 2).chunk(2, dim=1)
    print("mag  exp range", float(torch.exp(mag).min()), float(torch.exp(mag).max()), "mean", float(torch.exp(mag).mean()))
    print("phase range", float(phase.min()), float(phase.max()))
