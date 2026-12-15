"""Diagnose the vocoder backbone: does it match the released parameter layout exactly?"""

import sys
from pathlib import Path

import torch

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.models.modules.vocoder import Vocoder

sd = torch.load(ROOT / "pretrained_models/SoulX-Singer/model.pt", map_location="cpu", weights_only=True)
sd = sd.get("state_dict", sd)
vsd = {k[len("vocoder.model.") :]: v for k, v in sd.items() if k.startswith("vocoder.model.")}

voc = Vocoder(backend="soulx")
mine = voc.model.state_dict()
print("ckpt tensors:", len(vsd), " mine:", len(mine))
print("missing:", [k for k in vsd if k not in mine][:10])
print("extra:", [k for k in mine if k not in vsd][:10])
print("shape mismatch:", [(k, vsd[k].shape, mine[k].shape) for k in vsd if k in mine and vsd[k].shape != mine[k].shape][:10])

for k in list(vsd)[:6]:
    print(f"  {k:45s} {tuple(vsd[k].shape)}")
print("...")
for k in [k for k in vsd if "head" in k or "final" in k]:
    print(f"  {k:45s} {tuple(vsd[k].shape)}")
