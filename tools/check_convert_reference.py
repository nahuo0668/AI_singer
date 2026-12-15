"""Verify an uploaded reference clip is usable for vocal replacement."""

import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from ai_singer.api import create_app

c = TestClient(create_app())

# 1. a bad reference must give a readable error, not a libsndfile crash
r = c.post(
    "/api/convert",
    json={"source": str(ROOT / "song_data/bantangzhuyi_vocals.mp3"), "reference": "no-such-voice", "segment_seconds": 6},
)
jid = r.json()["id"]
for _ in range(60):
    j = c.get(f"/api/jobs/{jid}").json()
    if j["state"] in ("settled", "failed"):
        break
    time.sleep(1)
print("bad reference ->", j["state"], "|", j["error"][:160])

# 2. upload a clip, then convert with the returned path
with open(ROOT / "song_data/jx11.mp3", "rb") as fh:
    up = c.post("/api/clone/upload", data={"name": f"clip-{int(time.time())}", "language": "zh"},
                files={"file": ("jx11.mp3", fh, "audio/mpeg")})
print("upload", up.status_code, "audio_path:", up.json().get("audio_path"))
audio_path = up.json()["audio_path"]

r = c.post(
    "/api/convert",
    json={"source": str(ROOT / "song_data/bantangzhuyi_vocals.mp3"), "reference": audio_path,
          "n_steps": 4, "segment_seconds": 6},
)
jid = r.json()["id"]
for _ in range(240):
    j = c.get(f"/api/jobs/{jid}").json()
    if j["state"] in ("settled", "failed"):
        break
    time.sleep(2)
print("uploaded reference ->", j["state"], j["error"] or "")
if j["state"] == "settled":
    out = j["result"]["output_path"]
    a = c.get(f"/api/audio?path={quote(out)}")
    print("audio", a.status_code, a.headers.get("content-type"), len(a.content), "bytes")
