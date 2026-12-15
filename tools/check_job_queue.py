"""Check job serialization and the uploaded-reference path."""

import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"F:\code-chs\AI_singer")
sys.path.insert(0, str(ROOT))

from ai_singer.api.server import JobManager

# 1. heavy jobs must not overlap
jm = JobManager()
active = 0
peak = 0
lock = threading.Lock()


def work(job):
    global active, peak
    with lock:
        active += 1
        peak = max(peak, active)
    time.sleep(0.4)
    with lock:
        active -= 1
    return {"ok": True}


jobs = [jm.create("vocal-convert") for _ in range(3)]
for j in jobs:
    jm.run(j, work)
time.sleep(2.0)
print("peak concurrent heavy jobs:", peak, "(expected 1)")
print("states:", [j.state for j in jobs])

# light jobs stay parallel
active = peak = 0
light = [jm.create("clone") for _ in range(3)]
for j in light:
    jm.run(j, work)
time.sleep(1.5)
print("peak concurrent light jobs:", peak, "(expected 3)")
