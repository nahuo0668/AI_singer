"""FastAPI application: the local backend for the AI_singer Web UI.

Design
------
* One process owns the model, so a request never reloads weights.
* Long operations (dataset import, training) run as *jobs* with progress and
  are polled by the UI - the same job model the ACE Studio CLI exposes.
* Audio is returned as WAV bytes; the UI plays it directly.
"""

from __future__ import annotations

import io
import json
import logging
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..audio.processing import load_audio, mel_spectrogram, save_audio, estimate_f0
from ..cloning import VoiceBlender, VoiceCloner
from ..config import AUDIO, PROJECTS_DIR, RUNTIME, WEB_DIR, ensure_dirs, settings
from ..engine import Note, Score, SynthEngine, SynthesisRequest
from ..phoneme import PhoneSet, PhonemeFrontend
from ..training import VoicebankDataset, VoicebankTrainer
from ..voices import VoiceLibrary

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------
@dataclass
class Job:
    id: str
    kind: str
    state: str = "queued"  # queued | running | settled | failed
    progress: float = 0.0
    message: str = ""
    result: dict = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "state": self.state,
            "progress": round(self.progress, 4),
            "message": self.message,
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    # kinds that saturate the accelerator: never run two of them at once
    EXCLUSIVE_KINDS = frozenset({"vocal-convert", "synthesize", "train"})

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()
        # heavy jobs take the accelerator one at a time
        self._gpu_slot = threading.Lock()
        self._waiting: list[str] = []

    def create(self, kind: str) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], kind=kind)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.id, reverse=True)

    def run(self, job: Job, fn: Callable[[Job], dict]) -> Job:
        def _target() -> None:
            exclusive = job.kind in self.EXCLUSIVE_KINDS
            if exclusive:
                with self._lock:
                    self._waiting.append(job.id)
                    ahead = len(self._waiting) - 1
                if ahead:
                    job.state = "queued"
                    job.message = f"queued: {ahead} job(s) ahead on the accelerator"
                self._gpu_slot.acquire()
                with self._lock:
                    self._waiting.remove(job.id)
            try:
                job.state = "running"
                job.message = "started"
                job.result = fn(job) or {}
                job.state = "settled"
                job.progress = 1.0
                job.message = "done"
            except Exception as exc:  # noqa: BLE001 - report to the UI
                job.state = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.message = "failed"
                log.error("job %s failed: %s\n%s", job.id, exc, traceback.format_exc())
            finally:
                if exclusive:
                    self._gpu_slot.release()

        threading.Thread(target=_target, daemon=True, name=f"job-{job.id}").start()
        return job


# ---------------------------------------------------------------------------
# app state
# ---------------------------------------------------------------------------
class AppState:
    def __init__(self) -> None:
        ensure_dirs()
        self.phoneset = PhoneSet.build()
        self.library = VoiceLibrary()
        self.jobs = JobManager()
        self._engine: SynthEngine | None = None
        self._svc = None
        self._lock = threading.RLock()

    @property
    def engine(self) -> SynthEngine:
        with self._lock:
            if self._engine is None:
                self._engine = SynthEngine(
                    phoneset=self.phoneset, library=self.library, device="auto", lazy=True
                )
            return self._engine

    def frontend(self) -> PhonemeFrontend:
        return PhonemeFrontend(self.phoneset)

    @property
    def svc(self):
        from ..conversion import SVCEngine

        with self._lock:
            if self._svc is None:
                self._svc = SVCEngine(device=RUNTIME.resolved_device(), lazy=True)
            return self._svc


STATE = AppState()


# ---------------------------------------------------------------------------
# schemas
# ---------------------------------------------------------------------------
class NoteIn(BaseModel):
    pitch: int = Field(60, ge=0, le=127)
    duration: float = Field(0.5, gt=0)
    lyric: str = ""


class ScoreIn(BaseModel):
    notes: list[NoteIn]
    language: str = "zh"
    tempo: float = 120.0


class SynthesizeIn(BaseModel):
    score: ScoreIn
    voice: str
    control: str = "melody"
    pitch_shift: int = 0
    auto_shift: bool = True
    n_steps: int | None = None
    cfg: float | None = None


class VoiceCreateIn(BaseModel):
    name: str
    base: str | None = None
    model: str = "SoulX-Singer"
    language: str = "zh"
    description: str = ""
    tags: list[str] = []


class SeedAddIn(BaseModel):
    seed: str
    timbre: float | None = Field(None, ge=0, le=1)
    style: float | None = Field(None, ge=0, le=1)
    link: bool = False
    at: int | None = None


class SeedSetIn(BaseModel):
    timbre: float | None = Field(None, ge=0, le=1)
    style: float | None = Field(None, ge=0, le=1)
    link: bool | None = None


class BlendPreviewIn(BaseModel):
    seeds: list[str]
    weights: list[float]
    mode: str = "slerp"


class CloneIn(BaseModel):
    name: str
    audio_path: str
    language: str = "zh"
    description: str = ""
    max_seconds: float = 10.0


class DatasetImportIn(BaseModel):
    name: str
    folder: str
    metadata: str
    language: str = "zh"


class TrainIn(BaseModel):
    dataset: str
    voice: str
    epochs: int = 100
    batch_size: int = 4
    learning_rate: float = 1e-4
    init_from: str | None = None


class ConvertIn(BaseModel):
    source: str
    reference: str
    pitch_shift: int = 0
    auto_shift: bool = True
    n_steps: int = 32
    cfg: float = 3.0
    segment_seconds: float = 20.0


# ---------------------------------------------------------------------------
# app
# ---------------------------------------------------------------------------
def create_app() -> FastAPI:
    app = FastAPI(
        title="AI_singer API",
        version="0.1.0",
        description="AI voice library studio: build, clone and blend singing voices.",
    )

    @app.on_event("startup")
    def _startup() -> None:
        ensure_dirs()
        log.info("AI_singer API ready. root=%s device=%s", settings()["root"], RUNTIME.resolved_device())

    # -- meta ---------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict:
        return {
            "ok": True,
            "version": "0.1.0",
            "device": RUNTIME.resolved_device(),
            "model_available": STATE.engine.is_model_available(),
            "voices": STATE.library.stats()["count"],
            "phonemes": len(STATE.phoneset),
        }

    @app.get("/api/settings")
    def get_settings() -> dict:
        return settings()

    @app.get("/api/engine")
    def engine_info() -> dict:
        return STATE.engine.info()

    # -- phonemes -----------------------------------------------------------
    @api_route(app, "GET", "/api/phonemes")
    def phonemes(lang: str | None = None) -> dict:
        items = [
            {"symbol": p.symbol, "base": p.base, "lang": p.lang, "kind": p.kind, "hint": p.hint}
            for p in STATE.phoneset
            if lang is None or p.lang == lang
        ]
        return {
            "count": len(items),
            "languages": STATE.phoneset.languages(),
            "phonemes": items,
        }

    @api_route(app, "POST", "/api/phonemes/convert")
    def convert(payload: dict) -> dict:
        lyric = str(payload.get("lyric", ""))
        res = STATE.frontend().convert(lyric)
        return {
            "lyric": lyric,
            "symbols": res.symbols,
            "languages": res.languages,
            "unknown": res.unknown,
        }

    # -- voices -------------------------------------------------------------
    @api_route(app, "GET", "/api/voices")
    def list_voices() -> dict:
        voices = STATE.library.list()
        return {"count": len(voices), "voices": [v.to_dict() for v in voices], "stats": STATE.library.stats()}

    @api_route(app, "GET", "/api/voices/{name}")
    def get_voice(name: str) -> dict:
        v = STATE.library.get(name)
        if v is None:
            raise HTTPException(404, f"voice not found: {name}")
        return v.to_dict()

    @api_route(app, "POST", "/api/voices")
    def create_voice(payload: VoiceCreateIn) -> dict:
        if payload.base:
            v = STATE.library.create_blend(payload.name, payload.base, model=payload.model)
        else:
            v = STATE.library.create_single(
                payload.name,
                model=payload.model,
                language=payload.language,
                description=payload.description,
                tags=payload.tags,
            )
        return v.to_dict()

    @api_route(app, "DELETE", "/api/voices/{name}")
    def delete_voice(name: str) -> dict:
        if not STATE.library.delete(name):
            raise HTTPException(404, f"voice not found: {name}")
        return {"deleted": name}

    @api_route(app, "POST", "/api/voices/{name}/seeds")
    def add_seed(name: str, payload: SeedAddIn) -> dict:
        v = STATE.library.add_seed(
            name, payload.seed, timbre=payload.timbre, style=payload.style,
            link=payload.link, at=payload.at,
        )
        return v.to_dict()

    @api_route(app, "PATCH", "/api/voices/{name}/seeds/{ref}")
    def set_seed(name: str, ref: str, payload: SeedSetIn) -> dict:
        v = STATE.library.set_seed(
            name, ref,
            **{k: val for k, val in payload.model_dump().items() if val is not None},
        )
        return v.to_dict()

    @api_route(app, "DELETE", "/api/voices/{name}/seeds/{ref}")
    def remove_seed(name: str, ref: str) -> dict:
        return STATE.library.remove_seed(name, ref).to_dict()

    @api_route(app, "GET", "/api/voices/{name}/condition")
    def voice_condition(name: str) -> dict:
        cond = STATE.library.condition(name, STATE.phoneset)
        return {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in cond.items()
        }

    @api_route(app, "POST", "/api/blends/preview")
    def preview_blend(payload: BlendPreviewIn) -> dict:
        vec = VoiceBlender(STATE.library).preview_vector(payload.seeds, payload.weights, payload.mode)
        return {"dim": len(vec), "vector": vec[:16], "mode": payload.mode}

    # -- cloning ------------------------------------------------------------
    @api_route(app, "POST", "/api/clone")
    def clone(payload: CloneIn) -> dict:
        v = VoiceCloner(library=STATE.library).clone(
            payload.name, payload.audio_path, language=payload.language,
            description=payload.description, max_seconds=payload.max_seconds,
        )
        return v.to_dict()

    @api_route(app, "POST", "/api/clone/upload")
    async def clone_upload(
        name: str = Form(...),
        language: str = Form("zh"),
        file: UploadFile = File(...),
    ) -> dict:
        upload_dir = PROJECTS_DIR / "_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dst = upload_dir / (uuid.uuid4().hex[:8] + "_" + (file.filename or "ref.wav"))
        dst.write_bytes(await file.read())
        v = VoiceCloner(library=STATE.library).clone(name, dst, language=language)
        # the audio path is returned so vocal replacement can use the clip directly
        return {**v.to_dict(), "audio_path": str(dst)}

    @api_route(app, "POST", "/api/clone/analyze")
    async def analyze_reference(file: UploadFile = File(...)) -> dict:
        """Inspect a reference clip: duration, F0 range, mel shape."""
        upload_dir = PROJECTS_DIR / "_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dst = upload_dir / (uuid.uuid4().hex[:8] + "_" + (file.filename or "ref.wav"))
        dst.write_bytes(await file.read())
        audio = load_audio(dst)
        f0 = estimate_f0(audio).f0
        voiced = f0[f0 > 0]
        mel = mel_spectrogram(audio)
        return {
            "path": str(dst),
            "duration": len(audio) / AUDIO.sample_rate,
            "frames": int(mel.shape[1]),
            "mel_bins": int(mel.shape[0]),
            "f0_voiced_ratio": float((f0 > 0).mean()) if f0.size else 0.0,
            "f0_min": float(voiced.min()) if voiced.size else 0.0,
            "f0_max": float(voiced.max()) if voiced.size else 0.0,
            "f0_median": float(np.median(voiced)) if voiced.size else 0.0,
        }

    # -- datasets & training ------------------------------------------------
    @api_route(app, "GET", "/api/datasets")
    def list_datasets() -> dict:
        from ..config import DATASETS_DIR

        items = []
        for p in sorted(DATASETS_DIR.glob("*")):
            if p.is_dir():
                ds = VoicebankDataset.load(p.name)
                items.append(ds.stats())
        return {"count": len(items), "datasets": items}

    @api_route(app, "POST", "/api/datasets/import")
    def import_dataset(payload: DatasetImportIn) -> dict:
        job = STATE.jobs.create("dataset-import")

        def _work(j: Job) -> dict:
            ds = VoicebankDataset(payload.name)
            fe = STATE.frontend()
            rows = ds.add_folder(payload.folder, payload.metadata, frontend=fe, language=payload.language)
            j.progress = 0.7
            ds.coarse_align()
            ds.phoneset = STATE.phoneset
            ds.save()
            return {"dataset": payload.name, "imported": len(rows), "stats": ds.stats()}

        return STATE.jobs.run(job, _work).to_dict()

    @api_route(app, "POST", "/api/datasets/{name}/align")
    def align_dataset(name: str) -> dict:
        ds = VoicebankDataset.load(name)
        if not ds.utterances:
            raise HTTPException(404, f"dataset not found or empty: {name}")
        changed = ds.coarse_align()
        ds.save()
        return {"dataset": name, "aligned": changed, "stats": ds.stats()}

    @api_route(app, "POST", "/api/train")
    def train(payload: TrainIn) -> dict:
        job = STATE.jobs.create("voicebank-train")

        def _work(j: Job) -> dict:
            ds = VoicebankDataset.load(payload.dataset)
            if not ds.utterances:
                raise ValueError(f"dataset not found or empty: {payload.dataset}")
            trainer = VoicebankTrainer(ds, STATE.library)

            def progress(epoch: int, loss: float) -> None:
                j.progress = epoch / max(1, payload.epochs)
                j.message = f"epoch {epoch}/{payload.epochs} loss={loss:.5f}"

            return trainer.train(
                payload.voice,
                epochs=payload.epochs,
                batch_size=payload.batch_size,
                learning_rate=payload.learning_rate,
                init_from=payload.init_from,
                device=RUNTIME.resolved_device(),
                progress=progress,
            )

        return STATE.jobs.run(job, _work).to_dict()

    # -- vocal replacement (SVC) --------------------------------------------
    @api_route(app, "POST", "/api/convert")
    def convert(payload: ConvertIn) -> dict:
        """Replace a vocal's timbre with a reference voice, as a job."""
        job = STATE.jobs.create("vocal-convert")

        def _work(j: Job) -> dict:
            from ..conversion import SVCRequest

            out_dir = PROJECTS_DIR / "_renders"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"svc_{uuid.uuid4().hex[:10]}.wav"

            def progress(frac: float, msg: str) -> None:
                j.progress = frac
                j.message = msg

            res = STATE.svc.convert(
                SVCRequest(
                    source=payload.source,
                    reference=payload.reference,
                    output_path=out_path,
                    pitch_shift=payload.pitch_shift,
                    auto_shift=payload.auto_shift,
                    n_steps=payload.n_steps,
                    cfg=payload.cfg,
                    segment_seconds=payload.segment_seconds,
                ),
                progress=progress,
            )
            res.pop("audio", None)
            return res

        return STATE.jobs.run(job, _work).to_dict()

    # -- jobs ---------------------------------------------------------------
    @api_route(app, "GET", "/api/jobs")
    def list_jobs() -> dict:
        items = [j.to_dict() for j in STATE.jobs.list()]
        return {"count": len(items), "jobs": items}

    @api_route(app, "GET", "/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = STATE.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"job not found: {job_id}")
        return job.to_dict()

    # -- synthesis ----------------------------------------------------------
    @api_route(app, "POST", "/api/plan")
    def plan(payload: ScoreIn) -> dict:
        score = Score.from_dict(payload.model_dump())
        return STATE.engine.plan(score)

    @api_route(app, "POST", "/api/synthesize")
    def synthesize(payload: SynthesizeIn) -> Response:
        score = Score.from_dict(payload.score.model_dump())
        out_dir = PROJECTS_DIR / "_renders"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{uuid.uuid4().hex[:10]}.wav"
        try:
            res = STATE.engine.synthesize(
                SynthesisRequest(
                    score=score,
                    voice=payload.voice,
                    control=payload.control,
                    pitch_shift=payload.pitch_shift,
                    auto_shift=payload.auto_shift,
                    n_steps=payload.n_steps,
                    cfg=payload.cfg,
                    output_path=str(out_path),
                )
            )
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc))
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))

        buf = io.BytesIO()
        sf.write(buf, res["audio"], AUDIO.sample_rate, format="WAV", subtype="PCM_16")
        buf.seek(0)
        return Response(
            content=buf.read(),
            media_type="audio/wav",
            headers={
                "X-Duration": f"{res['duration']:.3f}",
                "X-Phonemes": json.dumps(res["phonemes"], ensure_ascii=False),
                "X-Output-Path": str(out_path),
            },
        )

    @api_route(app, "POST", "/api/synthesize/file")
    def synthesize_file(payload: SynthesizeIn) -> dict:
        """Same as /api/synthesize but returns JSON with the saved path."""
        score = Score.from_dict(payload.score.model_dump())
        out_dir = PROJECTS_DIR / "_renders"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{uuid.uuid4().hex[:10]}.wav"
        try:
            res = STATE.engine.synthesize(
                SynthesisRequest(
                    score=score, voice=payload.voice, control=payload.control,
                    pitch_shift=payload.pitch_shift, auto_shift=payload.auto_shift,
                    n_steps=payload.n_steps, cfg=payload.cfg, output_path=str(out_path),
                )
            )
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc))
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return {
            "output_path": str(out_path),
            "duration": res["duration"],
            "frames": res["frames"],
            "phonemes": res["phonemes"],
            "unknown": res["unknown"],
        }

    @api_route(app, "GET", "/api/audio")
    def get_audio(path: str) -> FileResponse:
        p = Path(path)
        renders = (PROJECTS_DIR / "_renders").resolve()
        try:
            p.resolve().relative_to(renders)
        except ValueError:
            raise HTTPException(403, "only rendered audio may be served")
        if not p.exists():
            raise HTTPException(404, path)
        return FileResponse(str(p), media_type="audio/wav")

    # -- static UI ----------------------------------------------------------
    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

    @app.exception_handler(ValueError)
    def _value_error(_request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    return app


def api_route(app: FastAPI, method: str, path: str):
    """Register a route on the app and return the decorated function."""
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        app.add_api_route(path, fn, methods=[method])
        return fn

    return decorator
