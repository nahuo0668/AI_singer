"""Create six cloned voices from the six reference clips and render one
sample per voice.

Each clip is registered as a zero-shot clone (its mel becomes the in-context
timbre prompt, its statistics become the seed embedding), then a short phrase
is synthesised with that voice so the result is audible.
"""

import sys
from pathlib import Path

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.cloning import VoiceCloner
from ai_singer.engine import Note, Score, SynthEngine, SynthesisRequest
from ai_singer.voices import VoiceLibrary

CLIPS = ["jx11", "jx22", "jx33", "pgx11", "pgx22", "pgx33"]
OUT = ROOT / "song_data" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

lib = VoiceLibrary()
cloner = VoiceCloner(library=lib)
engine = SynthEngine(device="cuda", library=lib, lazy=False)

# a short phrase: "do re mi fa sol la" on 啦 -- one note per syllable
PHRASE = [
    Note(pitch=60, duration=0.45, lyric="la"),
    Note(pitch=62, duration=0.45, lyric="la"),
    Note(pitch=64, duration=0.45, lyric="la"),
    Note(pitch=65, duration=0.45, lyric="la"),
    Note(pitch=67, duration=0.45, lyric="la"),
    Note(pitch=69, duration=0.6, lyric="la"),
]

for name in CLIPS:
    voice_name = f"voice-{name}"
    if lib.get(voice_name):
        print(f"{voice_name}: already exists")
    else:
        v = cloner.clone(
            voice_name,
            ROOT / f"song_data/{name}.mp3",
            language="zh",
            description=f"Zero-shot clone from {name}.mp3",
            max_seconds=10.0,
        )
        print(f"{voice_name}: created (seed {v.seeds[0].ref})")

    res = engine.synthesize(
        SynthesisRequest(
            score=Score(notes=PHRASE, language="zh"),
            voice=voice_name,
            control="melody",
            n_steps=16,
            output_path=str(OUT / f"clone_{name}.wav"),
        )
    )
    print(f"  -> clone_{name}.wav  {res['duration']:.2f}s")
