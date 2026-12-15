"""Singer library: voice records, seed recipes and timbre/style blending.

Concepts
--------
* **Voice** - a named, usable voice.  It is always backed by a *recipe*.
* **Seed** - the atomic timbre source.  A single-singer voice has one seed with
  weight 1.0; a blended voice has several seeds with weights on two axes:

  * ``timbre`` - identity / spectral colour
  * ``style``  - singing technique / expression

  This two-axis model mirrors the product behaviour observed in ACE Studio,
  where every voice is a seed recipe and ``blend add`` gives a new seed 0.2 on
  each axis by default (a seed is an alteration, not an equal partner).

* **Blend** - how the weights are collapsed into one conditioning vector.
  ``slerp`` preserves embedding norm on the hypersphere and is the default;
  ``lerp`` is simpler and useful for debugging; ``attention`` learns weights
  from the seed embeddings themselves (like Tutti's adaptive fuser).

On disk a voice is a small JSON file under ``data/voices``.  The actual model
weights live under ``data/checkpoints`` and are referenced by name, so a
library can grow without duplicating multi-GB checkpoints.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from ..config import LIBRARY, VOICES_DIR, ensure_dirs
from ..phoneme.phone_set import PhoneSet


# ---------------------------------------------------------------------------
# blending primitives
# ---------------------------------------------------------------------------
def _unit(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, eps)


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two vectors.

    ``t=0`` returns ``a``, ``t=1`` returns ``b``.  The norm of the result is
    preserved, which avoids the "washed out" timbre plain linear interpolation
    produces when the two embeddings point in different directions.
    """
    a, b = _unit(np.asarray(a, dtype=np.float64)), _unit(np.asarray(b, dtype=np.float64))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9995:
        return _unit(a + t * (b - a))
    theta = math.acos(dot)
    s = math.sin(theta)
    return (math.sin((1 - t) * theta) / s) * a + (math.sin(t * theta) / s) * b


def blend_vectors(vectors: list[np.ndarray], weights: list[float], mode: str = "slerp") -> np.ndarray:
    """Collapse several embeddings with the supplied weights.

    ``weights`` need not sum to one; they are normalised here.  The result is
    always L2-normalised so it can be used directly as a model condition.
    """
    if not vectors:
        raise ValueError("no vectors to blend")
    if len(vectors) != len(weights):
        raise ValueError("vectors and weights must have the same length")
    w = np.asarray(weights, dtype=np.float64)
    w = np.clip(w, 0.0, None)
    if w.sum() <= 0:
        w = np.ones_like(w)
    w = w / w.sum()

    if mode == "lerp":
        out = np.zeros_like(vectors[0], dtype=np.float64)
        for v, wi in zip(vectors, w):
            out += wi * np.asarray(v, dtype=np.float64)
        return _unit(out)

    if mode == "attention":
        # self-attention style soft weighting: each vector votes with its
        # dot product against the mean, making a lead/secondary distinction.
        stack = np.stack([_unit(v) for v in vectors]).astype(np.float64)
        mean = stack.mean(axis=0)
        logits = stack @ mean / math.sqrt(stack.shape[1])
        logits -= logits.max()
        att = np.exp(logits) * w
        att /= att.sum()
        return _unit(att @ stack)

    if mode == "slerp":
        # Sequential slerp: fold each new vector in with its relative weight.
        out = np.asarray(vectors[0], dtype=np.float64).copy()
        cumulative = w[0]
        for v, wi in zip(vectors[1:], w[1:]):
            cumulative += wi
            frac = wi / max(cumulative, 1e-8)
            out = slerp(out, v, frac)
        return _unit(out)

    raise ValueError(f"unknown blend mode: {mode}")


# ---------------------------------------------------------------------------
# data model
# ---------------------------------------------------------------------------
@dataclass
class Seed:
    """One timbre source in a recipe."""

    ref: str  # stable id, e.g. "seed:1001" or a voice name
    name: str
    timbre: float = 0.2
    style: float = 0.2
    link: bool = False
    origin: str = "premade"  # premade | cloned | collected | built
    checkpoint: str | None = None
    embedding_path: str | None = None

    def validate(self) -> None:
        if not 0.0 <= self.timbre <= 1.0:
            raise ValueError(f"timbre out of [0,1]: {self.timbre}")
        if not 0.0 <= self.style <= 1.0:
            raise ValueError(f"style out of [0,1]: {self.style}")
        if not self.ref:
            raise ValueError("seed ref must not be empty")


@dataclass
class Voice:
    """A voice library entry."""

    name: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    model: str = "SoulX-Singer"
    language: str = "zh"
    description: str = ""
    tags: list[str] = field(default_factory=list)
    seeds: list[Seed] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    kind: str = "built"  # built | cloned | blended | collected
    meta: dict = field(default_factory=dict)

    @property
    def is_blend(self) -> bool:
        return len(self.seeds) > 1

    @property
    def timbre_only(self) -> bool:
        return bool(self.meta.get("timbre_only", False))

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("voice name must not be empty")
        if not self.seeds:
            raise ValueError(f"voice {self.name!r} has no seeds")
        seen: set[str] = set()
        for s in self.seeds:
            s.validate()
            if s.ref in seen:
                raise ValueError(f"duplicate seed {s.ref!r} in voice {self.name!r}")
            seen.add(s.ref)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["isBlend"] = self.is_blend
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Voice":
        d = dict(d)
        d.pop("isBlend", None)
        seeds = [Seed(**s) for s in d.pop("seeds", [])]
        return cls(seeds=seeds, **d)


class VoiceLibrary:
    """JSON-file backed voice library.

    Thread-safe enough for the FastAPI use case: every mutation is a
    read-modify-write of one small file under a re-entrant lock.
    """

    def __init__(self, root: str | Path | None = None):
        ensure_dirs()
        self.root = Path(root) if root else VOICES_DIR
        self.root.mkdir(parents=True, exist_ok=True)
        import threading

        self._lock = threading.RLock()

    # -- paths --------------------------------------------------------------
    @staticmethod
    def _safe_filename(name: str) -> str:
        base = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_\-]+", "_", name.strip()).strip("_")
        return (base or "voice") + ".json"

    def _path(self, name: str) -> Path:
        return self.root / self._safe_filename(name)

    # -- CRUD ---------------------------------------------------------------
    def list(self) -> list[Voice]:
        voices: list[Voice] = []
        for p in sorted(self.root.glob("*.json")):
            try:
                voices.append(Voice.from_dict(json.loads(p.read_text(encoding="utf-8"))))
            except Exception:  # a corrupt entry must not take down the library
                continue
        return voices

    def get(self, name: str) -> Voice | None:
        p = self._path(name)
        if not p.exists():
            for v in self.list():
                if v.name == name or v.id == name:
                    p = self._path(v.name)
                    break
        if not p.exists():
            return None
        return Voice.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def require(self, name: str) -> Voice:
        v = self.get(name)
        if v is None:
            raise KeyError(f"voice not found: {name}")
        return v

    def save(self, voice: Voice) -> Voice:
        voice.validate()
        voice.updated_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._path(voice.name).write_text(
                json.dumps(voice.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return voice

    def delete(self, name: str) -> bool:
        v = self.get(name)
        if v is None:
            return False
        with self._lock:
            self._path(v.name).unlink(missing_ok=True)
        return True

    # -- builders -----------------------------------------------------------
    def create_single(
        self,
        name: str,
        *,
        checkpoint: str | None = None,
        embedding_path: str | None = None,
        model: str = "SoulX-Singer",
        language: str = "zh",
        description: str = "",
        tags: Iterable[str] = (),
        kind: str = "built",
    ) -> Voice:
        """Create a voice with one seed (the ordinary, non-blended case)."""
        ref = f"seed:{uuid.uuid4().hex[:8]}"
        seed = Seed(
            ref=ref,
            name=name,
            timbre=1.0,
            style=1.0,
            origin="cloned" if kind == "cloned" else "built",
            checkpoint=checkpoint,
            embedding_path=embedding_path,
        )
        return self.save(
            Voice(
                name=name,
                model=model,
                language=language,
                description=description,
                tags=list(tags),
                seeds=[seed],
                kind=kind,
            )
        )

    def create_blend(self, name: str, base: str, model: str = "SoulX-Singer") -> Voice:
        """Create a blend starting from one ordinary voice as its base."""
        source = self.require(base)
        seeds = [
            Seed(
                ref=s.ref,
                name=s.name,
                timbre=1.0,
                style=1.0 if not source.timbre_only else 0.0,
                link=s.link,
                origin=s.origin,
                checkpoint=s.checkpoint,
                embedding_path=s.embedding_path,
            )
            for s in source.seeds
        ]
        return self.save(
            Voice(
                name=name,
                model=model,
                language=source.language,
                description=f"Blend based on {base}",
                seeds=seeds,
                kind="blended",
                meta={"timbre_only": source.timbre_only},
            )
        )

    def add_seed(
        self,
        name: str,
        seed_voice: str,
        *,
        timbre: float | None = None,
        style: float | None = None,
        link: bool | None = None,
        at: int | None = None,
    ) -> Voice:
        """Add a seed to a recipe, as the app does: default weight 0.2."""
        voice = self.require(name)
        src = self.require(seed_voice)
        if voice.model != src.model:
            raise ValueError(f"seed {seed_voice!r} is on model {src.model!r}, recipe needs {voice.model!r}")
        if any(s.ref == src.seeds[0].ref for s in voice.seeds):
            raise ValueError(f"seed {seed_voice!r} is already in {name!r}")
        if voice.timbre_only and style is not None:
            raise ValueError(f"model {voice.model!r} is timbre-only; no style axis")

        t = LIBRARY.default_seed_timbre if timbre is None else timbre
        s = LIBRARY.default_seed_style if style is None else style
        base = src.seeds[0]
        new_seed = Seed(
            ref=base.ref,
            name=base.name,
            timbre=t,
            style=s,
            link=bool(link) if link is not None else False,
            origin=base.origin,
            checkpoint=base.checkpoint,
            embedding_path=base.embedding_path,
        )
        if new_seed.link:
            new_seed.style = new_seed.timbre
        pos = len(voice.seeds) if at is None else max(0, min(at, len(voice.seeds)))
        voice.seeds.insert(pos, new_seed)
        return self.save(voice)

    def set_seed(self, name: str, ref: str, **changes) -> Voice:
        voice = self.require(name)
        for s in voice.seeds:
            if s.ref == ref or s.name == ref:
                for k, v in changes.items():
                    if k not in {"timbre", "style", "link", "name"}:
                        raise ValueError(f"unknown seed field: {k}")
                    setattr(s, k, v)
                s.validate()
                if s.link:
                    s.style = s.timbre
                return self.save(voice)
        raise KeyError(f"seed not found in {name!r}: {ref}")

    def remove_seed(self, name: str, ref: str) -> Voice:
        voice = self.require(name)
        before = len(voice.seeds)
        voice.seeds = [s for s in voice.seeds if s.ref != ref and s.name != ref]
        if len(voice.seeds) == before:
            raise KeyError(f"seed not found in {name!r}: {ref}")
        if not voice.seeds:
            raise ValueError("a recipe must keep at least one seed")
        return self.save(voice)

    def promote_mix(self, name: str, source: str) -> Voice:
        """Save the live mix from a track into the library."""
        src = self.require(source)
        return self.save(
            Voice(
                name=name,
                model=src.model,
                language=src.language,
                description=f"Promoted from {source}",
                seeds=[Seed(**asdict(s)) for s in src.seeds],
                kind="blended",
                meta=dict(src.meta),
            )
        )

    # -- conditioning -------------------------------------------------------
    def condition(self, name: str, phoneset: PhoneSet | None = None) -> dict:
        """Collapse a voice's recipe into model conditioning tensors.

        Returns both timbre and style vectors (as numpy arrays) plus the raw
        recipe weights, so the synth engine can inject them at the right
        layers.  A single-seed voice yields a unit vector with weight 1.0.
        """
        voice = self.require(name)
        vectors_t: list[np.ndarray] = []
        vectors_s: list[np.ndarray] = []
        weights_t: list[float] = []
        weights_s: list[float] = []

        for seed in voice.seeds:
            if seed.embedding_path:
                emb = np.load(seed.embedding_path)
                emb = np.asarray(emb, dtype=np.float32).reshape(-1)
            else:
                # Deterministic fallback: a hash-derived unit vector.  A real
                # embedding is produced by the ref-encoder at voice creation
                # time; this keeps the data layer usable on an empty library.
                h = bytes(seed.ref.encode("utf-8"))
                rng = np.random.default_rng(int.from_bytes(h[:8].ljust(8, b"\0"), "little"))
                emb = rng.normal(size=192).astype(np.float32)
            vectors_t.append(emb)
            vectors_s.append(emb)  # style starts from the same identity vector
            weights_t.append(seed.timbre)
            weights_s.append(seed.style)

        mode = self._blend_mode(voice)
        return {
            "voice": voice.name,
            "model": voice.model,
            "timbre": blend_vectors(vectors_t, weights_t, mode),
            "style": blend_vectors(vectors_s, weights_s, mode),
            "weights": {"timbre": weights_t, "style": weights_s},
            "seeds": [s.name for s in voice.seeds],
            "timbre_only": voice.timbre_only,
            "mode": mode,
            "phoneset": phoneset.languages() if phoneset else voice.language,
        }

    @staticmethod
    def _blend_mode(voice: Voice) -> str:
        mode = voice.meta.get("blend_mode", LIBRARY.blend_mode)
        return str(mode)

    # -- introspection ------------------------------------------------------
    def stats(self) -> dict:
        voices = self.list()
        return {
            "count": len(voices),
            "blends": sum(v.is_blend for v in voices),
            "cloned": sum(v.kind == "cloned" for v in voices),
            "built": sum(v.kind == "built" for v in voices),
            "models": sorted({v.model for v in voices}),
        }
