"""Exercise the vocal-replacement API endpoint end to end."""

import sys
import time
from pathlib import Path

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from ai_singer.api import create_app

app = create_app()
c = TestClient(app)

r = c.post(
    "/api/convert",
    json={
        "source": str(ROOT / "song_data/bantangzhuyi_vocals.mp3"),
        "reference": str(ROOT / "song_data/jx11.mp3"),
        "n_steps": 4,
        "segment_seconds": 6.0,
    },
)
print("submit", r.status_code, r.json())
job_id = r.json()["id"]

for _ in range(240):
    j = c.get(f"/api/jobs/{job_id}").json()
    if j["state"] in ("settled", "failed"):
        break
    time.sleep(2)
print("final", j["state"], j["progress"], j["error"] or "")
print("result", j["result"])
