"""Smoke test the SVC engine on a short slice before running the full song."""

import sys
from pathlib import Path

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.conversion import SVCEngine, SVCRequest

engine = SVCEngine(device="cuda", lazy=False)
print("svc checkpoint available:", engine.is_model_available())
res = engine.convert(
    SVCRequest(
        source=ROOT / "song_data/bantangzhuyi_vocals.mp3",
        reference=ROOT / "song_data/jx11.mp3",
        output_path=ROOT / "song_data/outputs/_svc_smoke.wav",
        segment_seconds=8.0,
        n_steps=8,
    )
)
print(
    f"duration {res['duration']:.2f}s  shift {res['pitch_shift']:+d} st  segments {res['segments']}"
)
