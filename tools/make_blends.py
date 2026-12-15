"""Build three blended voices from the cloned seeds and render one sample each.

Blends follow the seed-recipe model: a base voice plus extra seeds, each with a
weight on the Timbre and Style axes.  A seed defaults to 0.2 on both axes
because it is an *alteration* of the base, not an equal partner.
"""

import sys
from pathlib import Path

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.cloning import VoiceBlender
from ai_singer.engine import Note, Score, SynthEngine, SynthesisRequest
from ai_singer.voices import VoiceLibrary

OUT = ROOT / "song_data" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

lib = VoiceLibrary()
blend = VoiceBlender(lib)
engine = SynthEngine(device="cuda", library=lib, lazy=False)

PHRASE = [
    Note(pitch=62, duration=0.5, lyric="la"),
    Note(pitch=64, duration=0.5, lyric="la"),
    Note(pitch=67, duration=0.5, lyric="la"),
    Note(pitch=69, duration=0.5, lyric="la"),
    Note(pitch=72, duration=0.7, lyric="la"),
]

# (blend name, base, [(seed, timbre, style)])
RECIPES = [
    ("blend-jx-pgx", "voice-jx11", [("voice-pgx11", 0.5, 0.3)]),
    ("blend-pgx-jx", "voice-pgx22", [("voice-jx33", 0.35, 0.6)]),
    ("blend-trio", "voice-jx22", [("voice-pgx33", 0.4, 0.2), ("voice-pgx11", 0.25, 0.5)]),
]

for name, base, seeds in RECIPES:
    if lib.get(name):
        lib.delete(name)
    blend.create(name, base)
    for seed, t, s in seeds:
        blend.add(name, seed, timbre=t, style=s)
    cond = blend.condition(name, mode="slerp")
    print(f"{name}: seeds={cond['seeds']} timbre_w={[round(w,2) for w in cond['weights']['timbre']]}")

    res = engine.synthesize(
        SynthesisRequest(
            score=Score(notes=PHRASE, language="zh"),
            voice=name,
            control="melody",
            n_steps=16,
            output_path=str(OUT / f"{name}.wav"),
        )
    )
    print(f"  -> {name}.wav  {res['duration']:.2f}s")
