"""Check the vocoder round-trip and the SVS decoder with the corrected wiring."""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import load_audio, mel_spectrogram, save_audio
from ai_singer.config import AUDIO
from ai_singer.models.modules.vocoder import MelModule, Vocoder

torch.manual_seed(0)
dev = "cuda"
src = load_audio(ROOT / "song_data/pgx11.mp3")[: AUDIO.sample_rate * 4]
a = torch.from_numpy(src)[None, :].to(dev)

mel_mod = MelModule().to(dev)
voc = Vocoder(backend="soulx").to(dev)
sd = torch.load(ROOT / "pretrained_models/SoulX-Singer/model.pt", map_location="cpu", weights_only=True)
sd = sd.get("state_dict", sd)
voc.load_state_dict({k[len("vocoder.") :]: v for k, v in sd.items() if k.startswith("vocoder.")})
mel_mod.load_state_dict({k[len("mel.") :]: v for k, v in sd.items() if k.startswith("mel.")})
voc.eval()
mel_mod.eval()

with torch.no_grad():
    mel = mel_mod(a)
    wav = voc(mel)
print("mel", tuple(mel.shape), "wav", tuple(wav.shape), "expected", a.shape)

# align lengths for comparison
n = min(wav.shape[-1], a.shape[-1])
ref = a[0, :n].cpu().numpy()
out = wav[0, 0, :n].cpu().numpy()
ref = ref / (np.abs(ref).max() + 1e-9)
out = out / (np.abs(out).max() + 1e-9)
print("corr", float(np.corrcoef(ref, out)[0, 1]))
print("rms ref", float(np.sqrt((ref**2).mean())), "out", float(np.sqrt((out**2).mean())))
save_audio(ROOT / "song_data/_voc_roundtrip.wav", out)
