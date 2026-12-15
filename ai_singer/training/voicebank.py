"""Dataset preparation and voicebank training.

The pipeline follows the established DiffSinger/M4Singer practice (see
``docs/ATTRIBUTION.md``):

    raw wavs + lyrics  ->  slicing  ->  G2P  ->  forced alignment (MFA)
                       ->  F0 extraction  ->  score annotation  ->  dataset
                       ->  train  ->  voicebank checkpoint

Each stage is a function that can be called independently.  The REST API
exposes them as jobs so the Web UI can show progress.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from ..audio.processing import estimate_f0, f0_to_coarse, load_audio, mel_spectrogram, save_audio
from ..config import AUDIO, DATASETS_DIR, CHECKPOINTS_DIR
from ..phoneme import PhoneSet, PhonemeFrontend
from ..voices import VoiceLibrary


@dataclass
class Utterance:
    """One aligned training sample."""

    name: str
    audio_path: str
    phonemes: list[str] = field(default_factory=list)
    durations: list[float] = field(default_factory=list)
    note_pitch: list[int] = field(default_factory=list)
    note_type: list[int] = field(default_factory=list)
    f0: list[float] = field(default_factory=list)
    language: str = "zh"
    speaker: str = ""

    def to_row(self) -> dict:
        return {
            "name": self.name,
            "phonemes": " ".join(self.phonemes),
            "durations": " ".join(f"{x:.6f}" for x in self.durations),
            "note_pitch": " ".join(map(str, self.note_pitch)),
            "note_type": " ".join(map(str, self.note_type)),
            "f0": " ".join(f"{x:.3f}" for x in self.f0),
            "language": self.language,
            "speaker": self.speaker,
        }

    @classmethod
    def from_row(cls, row: dict) -> "Utterance":
        split = lambda k: [x for x in row.get(k, "").split() if x]
        return cls(
            name=row["name"],
            audio_path=row.get("audio_path", ""),
            phonemes=split("phonemes"),
            durations=[float(x) for x in split("durations")],
            note_pitch=[int(x) for x in split("note_pitch")],
            note_type=[int(x) for x in split("note_type")],
            f0=[float(x) for x in split("f0")],
            language=row.get("language", "zh"),
            speaker=row.get("speaker", ""),
        )


class VoicebankDataset:
    """A collection of utterances plus a manifest on disk."""

    def __init__(self, name: str, root: str | Path | None = None):
        self.name = name
        self.root = Path(root) if root else DATASETS_DIR / name
        self.utterances: list[Utterance] = []
        self.phoneset: PhoneSet | None = None

    @property
    def wav_dir(self) -> Path:
        return self.root / "wavs"

    @property
    def manifest_path(self) -> Path:
        return self.root / "transcriptions.csv"

    @property
    def info_path(self) -> Path:
        return self.root / "dataset.json"

    def ensure(self) -> None:
        self.wav_dir.mkdir(parents=True, exist_ok=True)

    # -- building -----------------------------------------------------------
    def add_file(
        self,
        wav_path: str | Path,
        lyric: str,
        *,
        language: str = "zh",
        frontend: PhonemeFrontend | None = None,
        speaker: str = "",
        f0_method: str = "rmvpe",
    ) -> Utterance:
        """Import one recording: copy audio, run G2P, estimate F0.

        Durations come from a uniform split as a first pass.  A forced aligner
        (or a manual pass in the UI) replaces them before training.
        """
        self.ensure()
        wav_path = Path(wav_path)
        name = wav_path.stem
        dst = self.wav_dir / wav_path.name
        if dst.resolve() != wav_path.resolve():
            shutil.copy2(wav_path, dst)

        fe = frontend or PhonemeFrontend(PhoneSet.build())
        result = fe.convert(lyric)
        audio = load_audio(dst)
        n_frames = max(1, len(audio) // AUDIO.hop_size)
        f0 = estimate_f0(audio, method=f0_method).f0[:n_frames]

        symbols = result.symbols
        if symbols:
            # uniform first-pass durations
            dur = float(n_frames / len(symbols)) / AUDIO.frame_rate
            durations = [dur] * len(symbols)
        else:
            durations = []

        utt = Utterance(
            name=name,
            audio_path=str(dst),
            phonemes=symbols,
            durations=durations,
            note_pitch=[0] * len(symbols),
            note_type=[1] * len(symbols),
            f0=f0.tolist(),
            language=language,
            speaker=speaker,
        )
        self.utterances.append(utt)
        return utt

    def add_folder(
        self,
        folder: str | Path,
        metadata: str | Path,
        *,
        frontend: PhonemeFrontend | None = None,
        language: str = "zh",
        f0_method: str = "rmvpe",
    ) -> list[Utterance]:
        """Import a folder of wavs with a CSV of ``name,lyric[,language]``."""
        folder = Path(folder)
        out: list[Utterance] = []
        with open(metadata, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                wav = folder / (row["name"] if row["name"].endswith((".wav", ".flac")) else row["name"] + ".wav")
                if not wav.exists():
                    continue
                out.append(
                    self.add_file(
                        wav,
                        row.get("lyric", row.get("text", "")),
                        language=row.get("language", language),
                        frontend=frontend,
                        f0_method=f0_method,
                    )
                )
        return out

    # -- persistence --------------------------------------------------------
    def save(self) -> None:
        self.ensure()
        with self.manifest_path.open("w", newline="", encoding="utf-8") as f:
            if self.utterances:
                keys = list(self.utterances[0].to_row().keys()) + ["audio_path"]
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                for u in self.utterances:
                    writer.writerow(u.to_row() | {"audio_path": u.audio_path})
        self.info_path.write_text(
            json.dumps(
                {
                    "name": self.name,
                    "count": len(self.utterances),
                    "phoneset": self.phoneset.to_dict() if self.phoneset else None,
                    "total_seconds": sum(sum(u.durations) for u in self.utterances),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, name: str, root: str | Path | None = None) -> "VoicebankDataset":
        ds = cls(name, root)
        if not ds.manifest_path.exists():
            return ds
        with ds.manifest_path.open(newline="", encoding="utf-8-sig") as f:
            ds.utterances = [Utterance.from_row(row) for row in csv.DictReader(f)]
        if ds.info_path.exists():
            info = json.loads(ds.info_path.read_text(encoding="utf-8"))
            if info.get("phoneset"):
                ds.phoneset = PhoneSet(
                    phonemes=[
                        __import__("ai_singer.phoneme.phone_set", fromlist=["Phoneme"]).Phoneme(
                            p["symbol"], p["base"], p["lang"], p["kind"], p.get("hint", "")
                        )
                        for p in info["phoneset"]["phonemes"]
                    ]
                )
                ds.phoneset._reindex()
        return ds

    # -- alignment ----------------------------------------------------------
    def coarse_align(self) -> int:
        """Derive phoneme boundaries from the F0/voicing signal.

        A real project should replace this with Montreal Forced Aligner or a
        manual pass; this heuristic gives a usable starting point without any
        external dependency.  Returns the number of utterances changed.
        """
        changed = 0
        for utt in self.utterances:
            if not utt.phonemes or not utt.f0:
                continue
            path = Path(utt.audio_path)
            if not path.exists():
                continue
            audio = load_audio(path)
            f0 = np.asarray(utt.f0, dtype=np.float32)
            n = len(f0)
            # a boundary near each voicing transition, redistributed over
            # the phoneme count
            voiced = f0 > 0
            edges = np.flatnonzero(voiced[1:] != voiced[:-1]) + 1
            k = len(utt.phonemes)
            if len(edges) >= k - 1:
                points = np.concatenate([[0], edges[: k - 1], [n]])
            else:
                points = np.linspace(0, n, k + 1, dtype=int)
            frame_dur = 1.0 / AUDIO.frame_rate
            utt.durations = [
                max(1, int(points[i + 1] - points[i])) * frame_dur for i in range(k)
            ]
            changed += 1
        return changed

    def build_mel2note(self, utt: Utterance) -> list[int]:
        """Map each mel frame to a phoneme/note index."""
        out: list[int] = []
        for i, d in enumerate(utt.durations):
            n = max(1, int(round(d * AUDIO.frame_rate)))
            out.extend([i] * n)
        return out

    # -- stats --------------------------------------------------------------
    def stats(self) -> dict:
        total_frames = sum(
            sum(int(round(d * AUDIO.frame_rate)) for d in u.durations) for u in self.utterances
        )
        return {
            "name": self.name,
            "utterances": len(self.utterances),
            "phonemes": sum(len(u.phonemes) for u in self.utterances),
            "seconds": round(total_frames / AUDIO.frame_rate, 2),
            "speakers": sorted({u.speaker for u in self.utterances if u.speaker}),
            "languages": sorted({u.language for u in self.utterances}),
        }


class VoicebankTrainer:
    """Train (or fine-tune) a singer on a :class:`VoicebankDataset`.

    Training is intentionally a thin, testable loop: the real value is in the
    data.  A single-speaker dataset produces a new voice; a multi-speaker
    dataset produces a shared model whose per-speaker embedding is exported as
    the voice's seed.
    """

    def __init__(self, dataset: VoicebankDataset, library: VoiceLibrary | None = None):
        self.dataset = dataset
        self.library = library or VoiceLibrary()
        self.history: list[dict] = []

    def train(
        self,
        voice_name: str,
        *,
        epochs: int = 100,
        batch_size: int = 4,
        learning_rate: float = 1e-4,
        init_from: str | Path | None = None,
        device: str = "cpu",
        log_every: int = 10,
        progress=None,
    ) -> dict:
        """Fine-tune the model and register the result in the voice library."""
        import torch

        from ..models import SoulXSingerModel

        data = self.dataset
        if not data.utterances:
            raise ValueError(f"dataset {data.name!r} is empty")

        model = (
            SoulXSingerModel.from_pretrained(init_from, device=device)
            if init_from
            else SoulXSingerModel().to(device)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        mel_fn = mel_spectrogram

        samples = []
        for u in data.utterances:
            p = Path(u.audio_path)
            if not p.exists():
                continue
            mel = mel_fn(load_audio(p))  # (M, T)
            m2n = data.build_mel2note(u)
            if not m2n:
                continue
            n = min(mel.shape[1], len(m2n))
            samples.append(
                (
                    torch.from_numpy(mel[:, :n].copy()).float(),
                    torch.tensor(u.phonemes, dtype=torch.long),
                    torch.tensor(u.note_pitch, dtype=torch.long),
                    torch.tensor(u.note_type, dtype=torch.long),
                    torch.tensor(m2n[:n], dtype=torch.long),
                )
            )
        if not samples:
            raise ValueError("no usable audio files in the dataset")

        model.train()
        for epoch in range(1, epochs + 1):
            order = np.random.permutation(len(samples))
            total = 0.0
            n_batches = 0
            for start in range(0, len(order), batch_size):
                idx = order[start : start + batch_size]
                # pad to the longest mel in this batch
                max_t = max(samples[i][0].shape[1] for i in idx)
                max_n = max(samples[i][1].shape[0] for i in idx)
                mels, phs, nps, nts, maps = [], [], [], [], []
                for i in idx:
                    mel, ph, np_, nt, m2n = samples[i]
                    pad = max_t - mel.shape[1]
                    mels.append(torch.nn.functional.pad(mel, (0, pad), value=AUDIO.mel_mean))
                    phs.append(torch.nn.functional.pad(ph, (0, max_n - ph.shape[0]), value=0))
                    nps.append(torch.nn.functional.pad(np_, (0, max_n - np_.shape[0]), value=0))
                    nts.append(torch.nn.functional.pad(nt, (0, max_n - nt.shape[0]), value=1))
                    maps.append(
                        torch.nn.functional.pad(
                            m2n, (0, max_t - m2n.shape[0]), value=m2n[-1].item()
                        )
                    )
                mel_b = torch.stack(mels).to(device).transpose(1, 2)
                cond = model.build_condition(
                    torch.stack(phs).to(device),
                    torch.stack(nps).to(device),
                    torch.stack(nts).to(device),
                    torch.stack(maps).to(device),
                )
                out = model.cfm_decoder(mel_b, cond)
                loss = out["loss"]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += float(loss.detach().cpu())
                n_batches += 1

            avg = total / max(1, n_batches)
            self.history.append({"epoch": epoch, "loss": avg})
            if progress:
                progress(epoch, avg)
            if epoch % log_every == 0 or epoch == 1:
                import logging

                logging.getLogger(__name__).info("epoch %d/%d loss=%.5f", epoch, epochs, avg)

        # save checkpoint and register the voice
        ckpt_dir = CHECKPOINTS_DIR / voice_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "model.pt"
        torch.save(model.state_dict(), ckpt_path)

        voice = self.library.create_single(
            voice_name,
            checkpoint=str(ckpt_path),
            model="SoulX-Singer",
            language=data.stats()["languages"][0] if data.stats()["languages"] else "zh",
            description=f"Trained on {data.name} ({len(data.utterances)} utterances)",
            kind="built",
        )
        return {
            "voice": voice.name,
            "checkpoint": str(ckpt_path),
            "epochs": epochs,
            "final_loss": self.history[-1]["loss"] if self.history else None,
            "history": self.history,
        }
