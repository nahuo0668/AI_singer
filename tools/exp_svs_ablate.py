"""Is the F0 condition actually reaching the model? Ablate it and compare."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.audio.processing import estimate_f0
from ai_singer.engine import Note, Score, SynthEngine, SynthesisRequest
from ai_singer.models import ScoreInput
from ai_singer.models.soulx_singer import SoulXSingerModel

engine = SynthEngine(device="cuda", lazy=False)
model: SoulXSingerModel = engine.model
notes = [Note(pitch=p, duration=0.6, lyric="aa") for p in (48, 72)]
score = Score(notes=notes, language="zh")
plan = engine.plan(score)
f0 = engine._f0_curve(score, plan["frames"])
ph = [engine.phoneset.id_of(s) if s in engine.phoneset else 0 for s in plan["phonemes"]]
nps = engine._note_pitch_sequence(score, plan["per_note"])
nts = engine._note_type_sequence(plan["per_note"])

for label, use_f0 in (("with f0", f0), ("zero f0", np.zeros_like(f0))):
    si = ScoreInput(
        phonemes=ph, note_pitch=nps, note_type=nts, mel2note=plan["mel2note"], f0=use_f0.tolist()
    )
    wav = model.infer(si, control="melody", n_steps=16, device="cuda").cpu().numpy()
    est = estimate_f0(wav, method="autocorr").f0
    v = est[est > 0]
    print(f"{label:8s} f0 median {np.median(v) if v.size else 0:7.1f}  rms {np.sqrt((wav**2).mean()):.3f}")

# also check the coarse bins the condition produces
from ai_singer.models.modules.content_encoder import f0_to_coarse

c = f0_to_coarse(torch.tensor(f0)[None, :])
print("coarse bins range", int(c.min()), int(c.max()), "first 5 notes", c[0, ::30][:8].tolist())
