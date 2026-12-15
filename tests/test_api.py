"""Tests for the REST API surface."""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ai_singer.api.server import create_app


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["phonemes"] > 0
    assert "device" in body


def test_settings(client):
    body = client.get("/api/settings").json()
    assert body["audio"]["sample_rate"] == 24000
    assert "paths" in body


def test_phonemes_listing(client):
    body = client.get("/api/phonemes").json()
    assert body["count"] > 0
    assert "zh" in body["languages"]


def test_phonemes_filtered_by_language(client):
    body = client.get("/api/phonemes?lang=en").json()
    assert body["phonemes"]
    assert all(p["lang"] == "en" for p in body["phonemes"])


def test_phoneme_conversion(client):
    body = client.post("/api/phonemes/convert", json={"lyric": "你好 hello"}).json()
    assert body["symbols"]
    assert "zh" in body["languages"] and "en" in body["languages"]


def test_voice_crud(client):
    name = "api-test-voice"
    client.delete(f"/api/voices/{name}")
    created = client.post("/api/voices", json={"name": name})
    assert created.status_code == 200, created.text
    assert created.json()["name"] == name

    listed = client.get("/api/voices").json()
    assert any(v["name"] == name for v in listed["voices"])

    fetched = client.get(f"/api/voices/{name}")
    assert fetched.status_code == 200

    assert client.delete(f"/api/voices/{name}").status_code == 200
    assert client.get(f"/api/voices/{name}").status_code == 404


def test_voice_condition(client):
    name = "api-cond-voice"
    client.delete(f"/api/voices/{name}")
    client.post("/api/voices", json={"name": name})
    body = client.get(f"/api/voices/{name}/condition").json()
    assert len(body["timbre"]) == len(body["style"])
    assert body["seeds"] == [name]
    client.delete(f"/api/voices/{name}")


def test_seed_weight_edit(client):
    base, extra = "api-seed-base", "api-seed-extra"
    for n in (base, extra):
        client.delete(f"/api/voices/{n}")
        client.post("/api/voices", json={"name": n})
    mix = "api-seed-mix"
    client.delete(f"/api/voices/{mix}")
    client.post("/api/voices", json={"name": mix, "base": base})

    added = client.post(f"/api/voices/{mix}/seeds", json={"seed": extra})
    assert added.status_code == 200, added.text
    voice = added.json()
    ref = voice["seeds"][-1]["ref"]
    assert voice["seeds"][-1]["timbre"] == pytest.approx(0.2)

    patched = client.patch(f"/api/voices/{mix}/seeds/{ref}", json={"timbre": 0.8})
    assert patched.status_code == 200
    assert patched.json()["seeds"][-1]["timbre"] == pytest.approx(0.8)

    removed = client.delete(f"/api/voices/{mix}/seeds/{ref}")
    assert removed.status_code == 200
    for n in (base, extra, mix):
        client.delete(f"/api/voices/{n}")


def test_plan_endpoint(client):
    body = client.post(
        "/api/plan",
        json={"notes": [{"pitch": 60, "duration": 0.5, "lyric": "好"}], "language": "zh"},
    ).json()
    assert body["frames"] > 0
    assert body["phonemes"]


def test_blend_preview(client):
    name = "api-preview-voice"
    client.delete(f"/api/voices/{name}")
    client.post("/api/voices", json={"name": name})
    body = client.post(
        "/api/blends/preview", json={"seeds": [name], "weights": [1.0], "mode": "slerp"}
    ).json()
    assert body["dim"] > 0
    assert body["mode"] == "slerp"
    client.delete(f"/api/voices/{name}")


def test_jobs_listing(client):
    body = client.get("/api/jobs").json()
    assert "jobs" in body


def test_unknown_job_is_404(client):
    assert client.get("/api/jobs/doesnotexist").status_code == 404


def test_unknown_voice_is_404(client):
    assert client.get("/api/voices/no-such-voice").status_code == 404


def test_audio_upload_is_rejected_outside_renders(client):
    assert client.get("/api/audio", params={"path": "C:/Windows/win.ini"}).status_code == 403


def test_clone_analyze(client):
    sr = 24000
    t = np.arange(sr, dtype=np.float32) / sr
    sig = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)

    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    r = client.post("/api/clone/analyze", files={"file": ("ref.wav", buf, "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["duration"] == pytest.approx(1.0, abs=0.05)
    assert body["mel_bins"] == 128
    assert body["f0_median"] == pytest.approx(220, rel=0.1)
