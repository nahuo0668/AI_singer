"""Replace the song's vocal with one of the AI voices (full length)."""

import sys
from pathlib import Path

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.conversion import SVCEngine, SVCRequest

OUT = ROOT / "song_data/outputs"
engine = SVCEngine(device="cuda", lazy=False)

JOBS = [
    ("bantangzhuyi__voice-jx11", "jx11.mp3"),
    ("bantangzhuyi__voice-pgx11", "pgx11.mp3"),
    ("bantangzhuyi__blend-jx-pgx", "jx11.mp3"),
]

for name, ref in JOBS:
    res = engine.convert(
        SVCRequest(
            source=ROOT / "song_data/bantangzhuyi_vocals.mp3",
            reference=ROOT / f"song_data/{ref}",
            output_path=OUT / f"{name}.wav",
            segment_seconds=20.0,
            n_steps=32,
            cfg=3.0,
        )
    )
    print(f"{name}: {res['duration']:.1f}s  shift {res['pitch_shift']:+d} st  segments {res['segments']}")
