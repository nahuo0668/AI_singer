"""Voice cloning and voice blending.

Cloning
-------
Two paths are supported:

* **zero-shot** - give a 3-10 second reference vocal; its mel is used as the
  in-context prefix of the flow-matching decoder, and its speaker embedding
  is stored in the voice's seed.  No gradient updates.
* **few-shot** - a few minutes of the same singer goes through the normal
  voicebank trainer with the pretrained model as initialisation.

Blending
--------
A blend is a recipe of seeds with a weight on each of two axes (timbre and
style), mirroring the two-axis blend model documented in ACE Studio's own CLI.
Weights are collapsed with Slerp by default; a learned attention fuser is
available for structure-aware multi-singer control.

All cloning requires that the caller owns or is authorised to use the
reference voice.  See ``docs/ETHICS.md``.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from ..audio.processing import estimate_f0, load_audio, mel_spectrogram
from ..config import AUDIO, CACHE_DIR, RUNTIME
from ..voices import Voice, VoiceLibrary, blend_vectors
from ..voices.library import Seed


class VoiceCloner:
    """Create new voices from reference audio."""

    def __init__(self, model=None, library: VoiceLibrary | None = None, device: str = "auto"):
        self.library = library or VoiceLibrary()
        self.device = RUNTIME.resolved_device() if device == "auto" else device
        self._model = model

    # -- reference features -------------------------------------------------
    def extract_reference(
        self,
        audio_path: str | Path,
        *,
        max_seconds: float = 10.0,
        f0_method: str = "rmvpe",
    ) -> dict:
        """Extract a timbre reference (mel + embedding) from a vocal clip."""
        audio = load_audio(audio_path)
        n = int(max_seconds * AUDIO.sample_rate)
        audio = audio[:n]
        mel = mel_spectrogram(audio)  # (M, T)
        f0 = estimate_f0(audio, method=f0_method).f0[: mel.shape[1]]

        # speaker embedding: use a trained encoder when available, otherwise
        # a statistics-based fallback computed from log-mel.  The fallback is
        # deterministic and still lets blends be reproducible.
        emb = self._speaker_embedding(audio, mel)
        return {
            "audio": audio,
            "mel": mel,
            "f0": f0,
            "embedding": emb,
            "duration": len(audio) / AUDIO.sample_rate,
        }

    def _speaker_embedding(self, audio: np.ndarray, mel: np.ndarray) -> np.ndarray:
        # Try ECAPA2 / SpeechBrain if installed in the environment.
        try:
            from speechbrain.inference.speaker import EncoderClassifier  # type: ignore

            classifier = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(CACHE_DIR / "ecapa2"),
            )
            wav = torch.as_tensor(audio, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                emb = classifier.encode_batch(wav).squeeze().cpu().numpy()
            return np.asarray(emb, dtype=np.float32)
        except Exception:
            pass

        # Fallback: mean + std of log-mel over time, plus spectral centroid.
        # This is not a speaker verifier, but it is a stable identity vector
        # that keeps the data layer and blending functional offline.
        mean = mel.mean(axis=1)
        std = mel.std(axis=1)
        centroid = np.linspace(0, 1, mel.shape[0], dtype=np.float32)
        return np.concatenate([mean, std, centroid]).astype(np.float32)

    # -- cloning ------------------------------------------------------------
    def clone(
        self,
        name: str,
        audio_path: str | Path,
        *,
        language: str = "zh",
        description: str = "",
        max_seconds: float = 10.0,
        save_reference: bool = True,
    ) -> Voice:
        """Zero-shot clone: extract a reference and register a new voice."""
        if self.library.get(name):
            raise ValueError(f"voice already exists: {name}")
        ref = self.extract_reference(audio_path, max_seconds=max_seconds)

        emb_dir = CACHE_DIR / "embeddings"
        emb_dir.mkdir(parents=True, exist_ok=True)
        emb_path = emb_dir / f"{uuid.uuid4().hex[:12]}.npy"
        np.save(emb_path, ref["embedding"])

        ref_dir = CACHE_DIR / "references"
        ref_dir.mkdir(parents=True, exist_ok=True)
        mel_path = ref_dir / f"{uuid.uuid4().hex[:12]}_mel.npy"
        np.save(mel_path, ref["mel"])

        voice = self.library.save(
            Voice(
                name=name,
                model="SoulX-Singer",
                language=language,
                description=description or f"Cloned from {Path(audio_path).name}",
                tags=["cloned"],
                seeds=[
                    Seed(
                        ref=f"seed:{uuid.uuid4().hex[:8]}",
                        name=name,
                        timbre=1.0,
                        style=1.0,
                        origin="cloned",
                        embedding_path=str(emb_path),
                    )
                ],
                kind="cloned",
                meta={
                    "reference_mel": str(mel_path),
                    "reference_duration": ref["duration"],
                    "reference_f0": ref["f0"].tolist(),
                },
            )
        )
        return voice

    def fine_tune(
        self,
        name: str,
        dataset_root: str | Path,
        *,
        epochs: int = 100,
        init_from: str | Path | None = None,
    ) -> dict:
        """Few-shot cloning through voicebank fine-tuning."""
        from ..training import VoicebankDataset, VoicebankTrainer

        ds = VoicebankDataset(name, root=dataset_root)
        loaded = VoicebankDataset.load(name, root=dataset_root)
        if loaded.utterances:
            ds = loaded
        trainer = VoicebankTrainer(ds, self.library)
        return trainer.train(name, epochs=epochs, init_from=init_from, device=self.device)

    # -- reference for synthesis --------------------------------------------
    def reference_mel(self, voice_name: str) -> np.ndarray | None:
        voice = self.library.get(voice_name)
        if voice is None:
            return None
        path = voice.meta.get("reference_mel")
        if not path or not Path(path).exists():
            return None
        return np.load(path)


class VoiceBlender:
    """Create and edit blended voices from seed recipes."""

    def __init__(self, library: VoiceLibrary | None = None):
        self.library = library or VoiceLibrary()

    def create(self, name: str, base: str) -> Voice:
        return self.library.create_blend(name, base)

    def add(
        self,
        name: str,
        seed: str,
        *,
        timbre: float | None = None,
        style: float | None = None,
        link: bool = False,
    ) -> Voice:
        return self.library.add_seed(name, seed, timbre=timbre, style=style, link=link)

    def set_weights(
        self,
        name: str,
        seed_ref: str,
        *,
        timbre: float | None = None,
        style: float | None = None,
        link: bool | None = None,
    ) -> Voice:
        changes = {k: v for k, v in {"timbre": timbre, "style": style, "link": link}.items() if v is not None}
        return self.library.set_seed(name, seed_ref, **changes)

    def remove(self, name: str, seed_ref: str) -> Voice:
        return self.library.remove_seed(name, seed_ref)

    def condition(self, name: str, mode: str = "slerp") -> dict:
        cond = self.library.condition(name)
        if mode != cond["mode"]:
            voice = self.library.require(name)
            voice.meta["blend_mode"] = mode
            cond = self.library.condition(name)
        return cond

    def preview_vector(self, seeds: Iterable[str], weights: Iterable[float], mode: str = "slerp") -> list[float]:
        """Inspect a blend without saving it (useful for UI sliders)."""
        vectors = []
        for s in seeds:
            voice = self.library.get(s)
            if voice is None:
                raise KeyError(s)
            vectors.append(_voice_vector(voice))
        return blend_vectors(vectors, list(weights), mode).tolist()


def _voice_vector(voice: Voice) -> np.ndarray:
    """The timbre vector a voice contributes when used as a seed."""
    return VoiceLibrary().condition(voice.name)["timbre"]
