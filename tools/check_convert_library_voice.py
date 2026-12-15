"""Replace a song's vocal using a voice from the library (cloned and blended)."""

import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from ai_singer.api import create_app

c = TestClient(create_app())

voices = c.get("/api/voices").json()["voices"]
cloned = next(v["name"] for v in voices if v.get("kind") == "cloned")
blend = next(v["name"] for v in voices if v.get("isBlend"))
print("using cloned:", cloned, "| blend:", blend)


def run(reference: str, label: str) -> None:
    r = c.post(
        "/api/convert",
        json={
            "source": str(ROOT / "song_data/bantangzhuyi_vocals.mp3"),
            "reference": reference,
            "n_steps": 4,
            "segment_seconds": 6,
        },
    )
    jid = r.json()["id"]
    for _ in range(240):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["state"] in ("settled", "failed"):
            break
        time.sleep(2)
    print(label, "->", j["state"], j["error"] or "")
    if j["state"] == "settled":
        out = j["result"]["output_path"]
        a = c.get(f"/api/audio?path={quote(out)}")
        print("   pitch_shift", j["result"]["pitch_shift"], "| audio", a.status_code,
              a.headers.get("content-type"), len(a.content), "bytes")


run(cloned, "cloned voice")
run(blend, "blended voice")
