"""Synthesis engine: the facade the API and CLI call.

Responsibility: turn a *score* (notes + lyrics) plus a *voice name* into
audio, hiding the details of phonemisation, duration prediction, pitch
handling and blending.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from ..audio.processing import load_audio, mel_spectrogram, save_audio
from ..config import AUDIO, PITCH, RUNTIME
from ..models import ScoreInput, SoulXSingerModel
from ..phoneme import PhoneSet, PhonemeFrontend
from ..voices import VoiceLibrary

log = logging.getLogger(__name__)


@dataclass
class Note:
    """One score note."""

    pitch: int  # MIDI
    duration: float  # seconds
    lyric: str = ""


@dataclass
class Score:
    notes: list[Note] = field(default_factory=list)
    language: str = "zh"
    tempo: float = 120.0

    @property
    def total_duration(self) -> float:
        return sum(n.duration for n in self.notes)

    def to_mel2note(self, phonemes_per_note: list[list[str]]) -> tuple[list[str], list[int]]:
        """Flatten per-note phonemes and build the frame alignment map."""
        flat: list[str] = []
        mel2note: list[int] = []
        for i, (note, phones) in enumerate(zip(self.notes, phonemes_per_note)):
            for p in phones:
                flat.append(p)
            n_frames = max(1, int(round(note.duration * AUDIO.frame_rate)))
            # distribute the note's frames over its phonemes, vowel-heavy
            idx = len(flat) - len(phones)
            for j in range(n_frames):
                frac = j / n_frames
                k = idx + min(len(phones) - 1, int(frac * len(phones))) if phones else idx
                mel2note.append(k)
        return flat, mel2note

    @classmethod
    def from_dict(cls, d: dict) -> "Score":
        notes = [Note(int(n["pitch"]), float(n["duration"]), str(n.get("lyric", ""))) for n in d.get("notes", [])]
        return cls(notes=notes, language=d.get("language", "zh"), tempo=float(d.get("tempo", 120.0)))


@dataclass
class SynthesisRequest:
    score: Score
    voice: str
    control: str = "melody"  # melody | score
    pitch_shift: int = 0
    auto_shift: bool = True
    n_steps: int | None = None
    cfg: float | None = None
    output_path: str | None = None


class SynthEngine:
    """Loads the model once and serves many requests."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        phoneset: PhoneSet | None = None,
        library: VoiceLibrary | None = None,
        device: str = "auto",
        lazy: bool = True,
    ):
        self.device = RUNTIME.resolved_device() if device == "auto" else device
        self.phoneset = phoneset or PhoneSet.build()
        self.frontend = PhonemeFrontend(self.phoneset)
        self.library = library or VoiceLibrary()
        self._model_path = model_path
        self._model: SoulXSingerModel | None = None
        if not lazy:
            self.model

    # -- model --------------------------------------------------------------
    @property
    def model(self) -> SoulXSingerModel:
        if self._model is None:
            log.info("loading model on %s", self.device)
            self._model = SoulXSingerModel.from_pretrained(
                self._model_path, device=self.device, phoneset=self.phoneset
            )
        return self._model

    def is_model_available(self) -> bool:
        from ..config import MODELS_DIR

        p = Path(self._model_path) if self._model_path else MODELS_DIR / "SoulX-Singer" / "model.pt"
        return p.exists()

    # -- planning -----------------------------------------------------------
    def plan(self, score: Score) -> dict:
        """Phonemise a score and build the alignment map, without synthesising."""
        per_note: list[list[str]] = []
        unknown: list[str] = []
        for note in score.notes:
            res = self.frontend.convert(note.lyric)
            per_note.append(res.symbols or ["sil"])
            unknown.extend(res.unknown)
        flat, mel2note = score.to_mel2note(per_note)
        return {
            "phonemes": flat,
            "per_note": per_note,
            "mel2note": mel2note,
            "frames": len(mel2note),
            "duration": len(mel2note) / AUDIO.frame_rate,
            "unknown": unknown,
        }

    def _note_pitch_sequence(self, score: Score, per_note: list[list[str]]) -> list[int]:
        out: list[int] = []
        for note, phones in zip(score.notes, per_note):
            out.extend([note.pitch] * len(phones))
        return out

    def _note_type_sequence(self, per_note: list[list[str]]) -> list[int]:
        # 1 = normal sung note, 0 = rest/silence
        out: list[int] = []
        for phones in per_note:
            kind = 0 if phones and phones[0] == "sil" else 1
            out.extend([kind] * len(phones))
        return out

    def _f0_curve(self, score: Score, n_frames: int) -> np.ndarray:
        """Render the score's pitch into a frame-wise F0 curve.

        Includes a small vibrato so the model hears a natural melodic contour,
        and a short glide at each note boundary.
        """
        f0 = np.zeros(n_frames, dtype=np.float32)
        t = 0
        for note in score.notes:
            n = max(1, int(round(note.duration * AUDIO.frame_rate)))
            hz = 440.0 * 2 ** ((note.pitch - 69) / 12)
            frames = np.arange(n, dtype=np.float32) / AUDIO.frame_rate
            # vibrato: 5.2 Hz, depth 30 cents, ramping in over the note
            ramp = np.clip(frames / 0.25, 0, 1) * np.clip((n / AUDIO.frame_rate - frames) / 0.15, 0, 1)
            vib = 30.0 * ramp * np.sin(2 * np.pi * 5.2 * frames)
            vals = hz * 2 ** (vib / 1200.0)
            end = min(t + n, n_frames)
            f0[t:end] = vals[: end - t]
            t = end
            if t >= n_frames:
                break
        return f0

    # -- synthesis ----------------------------------------------------------
    def synthesize(self, req: SynthesisRequest, progress=None) -> dict:
        """Run one synthesis request and return audio plus metadata."""
        plan = self.plan(req.score)
        per_note = plan["per_note"]
        n_frames = plan["frames"]
        if n_frames == 0:
            raise ValueError("score produced no frames")

        prompt_mel = None
        prompt_len = 0
        ref = self._reference_mel(req.voice)
        if ref is not None and ref.size:
            prompt_mel = ref
            prompt_len = ref.shape[-1]

        f0 = self._f0_curve(req.score, n_frames)
        phoneme_ids = [self.phoneset.id_of(s) if s in self.phoneset else 0 for s in plan["phonemes"]]
        note_pitch = self._note_pitch_sequence(req.score, per_note)
        note_type = self._note_type_sequence(per_note)

        if not self.is_model_available():
            raise FileNotFoundError(
                "SoulX-Singer checkpoint not found. Place model.pt under "
                "pretrained_models/SoulX-Singer/ (see docs/SETUP.md)."
            )

        score_input = ScoreInput(
            phonemes=phoneme_ids,
            note_pitch=note_pitch,
            note_type=note_type,
            mel2note=plan["mel2note"],
            f0=f0.tolist(),
            prompt_mel=prompt_mel,
            prompt_len=prompt_len,
        )
        audio = self.model.infer(
            score_input,
            control=req.control,
            n_steps=req.n_steps,
            cfg=req.cfg,
            pitch_shift=req.pitch_shift,
            auto_shift=req.auto_shift,
            device=self.device,
        )
        wav = audio.detach().cpu().numpy().reshape(-1).astype(np.float32)
        if req.output_path:
            save_audio(req.output_path, wav)
        return {
            "audio": wav,
            "sample_rate": AUDIO.sample_rate,
            "duration": len(wav) / AUDIO.sample_rate,
            "frames": n_frames,
            "phonemes": plan["phonemes"],
            "unknown": plan["unknown"],
            "output_path": req.output_path,
        }

    def _reference_mel(self, voice_name: str) -> np.ndarray | None:
        from ..cloning import VoiceCloner

        return VoiceCloner(library=self.library).reference_mel(voice_name)

    # -- diagnostics --------------------------------------------------------
    def info(self) -> dict:
        return {
            "device": self.device,
            "model_available": self.is_model_available(),
            "phonemes": len(self.phoneset),
            "languages": self.phoneset.languages(),
            "voices": self.library.stats(),
            "sample_rate": AUDIO.sample_rate,
            "frame_rate": AUDIO.frame_rate,
        }
