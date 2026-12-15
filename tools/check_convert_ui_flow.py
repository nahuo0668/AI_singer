"""Verify the convert job result is playable through /api/audio."""

import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from ai_singer.api import create_app

c = TestClient(create_app())

r = c.post(
    "/api/convert",
    json={
        "source": str(ROOT / "song_data/bantangzhuyi_vocals.mp3"),
        "reference": str(ROOT / "song_data/jx11.mp3"),
        "n_steps": 4,
        "segment_seconds": 6.0,
    },
)
print("submit", r.status_code, r.json()["id"])
job_id = r.json()["id"]

for _ in range(240):
    j = c.get(f"/api/jobs/{job_id}").json()
    if j["state"] in ("settled", "failed"):
        break
    time.sleep(2)
print("state", j["state"], j["error"] or "")

out = j["result"]["output_path"]
a = c.get(f"/api/audio?path={quote(out)}")
print("audio", a.status_code, a.headers.get("content-type"), len(a.content), "bytes")
print("first bytes", a.content[:4])
