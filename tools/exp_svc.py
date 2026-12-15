import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import load_audio, mel_spectrogram, save_audio, estimate_f0, f0_to_coarse
from ai_singer.config import AUDIO
from ai_singer.models.modules.flow_matching import CFMDecoder
from ai_singer.models.modules.vocoder import MelModule, Vocoder


class SVC(nn.Module):
    def __init__(self):
        super().__init__()
        self.f0_encoder = nn.Embedding(361, 512)
        self.cfm_decoder = CFMDecoder()
        self.vocoder = Vocoder(backend="soulx")
        self.mel = MelModule()


ckpt = ROOT / "pretrained_models/SoulX-Singer/model-svc.pt"
m = SVC()
sd = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
missing, unexpected = m.load_state_dict(sd, strict=False)
print("missing:", missing)
print("unexpected:", unexpected)
m = m.to("cuda").eval()

src = load_audio(ROOT / "song_data/pgx11.mp3")
ref = load_audio(ROOT / "song_data/jx11.mp3")
print("src", len(src) / AUDIO.sample_rate, "ref", len(ref) / AUDIO.sample_rate)

src_mel = mel_spectrogram(src)
ref_mel = mel_spectrogram(ref)[:, :300]
f0 = estimate_f0(src, method="autocorr").f0[: src_mel.shape[1]]
coarse = torch.as_tensor(f0_to_coarse(f0), device="cuda", dtype=torch.long)[None, :]
cond = m.f0_encoder(coarse)  # (1, T, 512)

# experiment 1: prompt = source mel itself -> reconstruction?
for label, prompt in [("self", src_mel[:, :300]), ("ref", ref_mel)]:
    pt = torch.as_tensor(prompt, device="cuda", dtype=torch.float32).T[None, :, :]
    cond_full = torch.cat([cond[:, :1, :].expand(-1, pt.shape[1], -1), cond], dim=1)
    gen = m.cfm_decoder.reverse_diffusion(
        prompt_mel=pt, condition=cond_full, n_timesteps=8, cfg=3.0
    )
    wav = m.vocoder(gen.transpose(1, 2)).squeeze(0).squeeze(0)
    out = ROOT / f"song_data/_exp_svc_{label}.wav"
    save_audio(out, wav.detach().cpu().numpy())
    print(label, "rms", float(wav.std()), "len", wav.shape[-1], "->", out.name)
