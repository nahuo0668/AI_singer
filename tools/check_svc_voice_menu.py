"""Render the vocal-replacement reference menu to confirm the grouping."""

import sys
from pathlib import Path

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.voices import VoiceLibrary

voices = VoiceLibrary().list()
groups = [
    ("混合声线", [v for v in voices if v.is_blend]),
    ("克隆声线", [v for v in voices if not v.is_blend and v.kind == "cloned"]),
    ("其它声线", [v for v in voices if not v.is_blend and v.kind != "cloned"]),
]
print("— 选择声库声线 —")
for label, items in groups:
    if not items:
        continue
    print(f"  [{label}]")
    for v in items:
        print(f"    {v.name}")
