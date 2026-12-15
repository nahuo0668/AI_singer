"""Singing voice conversion (SVC): replace a vocal's timbre while keeping its performance.

The released ``model-svc.pt`` is a *conversion* model, not a synthesis model:
it drops the phoneme/note encoders and keeps only

    F0 encoder  ->  flow-matching decoder  ->  Vocos vocoder

with the mel prompt supplying timbre in-context and a frozen Whisper encoder
supplying content.  That is exactly what vocal replacement needs: the target
song keeps its timing, phrasing and pitch, and only the voice changes.

Reference: SoulX-Singer (Soul-AILab), Apache-2.0.  The Whisper content encoder
is a frozen pretrained component and is therefore *not* part of the released
checkpoint -- it is loaded from ``openai/whisper-base`` on first use.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..audio.processing import (
    estimate_f0,
    f0_to_coarse,
    load_audio,
    mel_spectrogram,
    save_audio,
)
from ..config import AUDIO, MODELS_DIR, PITCH
from ..models.modules.flow_matching import CFMDecoder
from ..models.modules.vocoder import MelModule, Vocoder

log = logging.getLogger(__name__)


class WhisperContentEncoder(nn.Module):
    """Frozen Whisper encoder: waveform -> frame-wise content features.

    Only the encoder is used; the decoder and the LM head are discarded.  The
    features are consumed at 50 Hz, i.e. one vector per mel frame, so they are
    resampled to the project's frame rate by the caller.
    """

    def __init__(self, model_name: str = "openai/whisper-base", device: str = "cpu"):
        super().__init__()
        import os

        from transformers import WhisperFeatureExtractor, WhisperModel

        # the weights are already cached locally: never reach for the network,
        # or a slow/blocked hub stalls the whole conversion
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.fe = WhisperFeatureExtractor.from_pretrained(model_name, local_files_only=True)
        self.model = WhisperModel.from_pretrained(model_name, local_files_only=True).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.sr = self.fe.sampling_rate
        self.device = device

    @property
    def input_sr(self) -> int:
        return self.sr

    @torch.no_grad()
    def forward(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        """``wav`` is ``(B, N)`` at ``sr``; returns ``(B, T_enc, D)``."""
        if sr != self.sr:
            import torchaudio

            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=self.sr)
        wav_np = wav.detach().cpu().numpy().astype("float32", copy=False)
        inputs = self.fe(
            wav_np, sampling_rate=self.sr, return_tensors="pt", padding=False, truncation=False,
            return_attention_mask=True,
        )
        feats = inputs.input_features
        max_frames = 3000  # whisper-base window
        if feats.shape[-1] < max_frames:
            feats = F.pad(feats, (0, max_frames - feats.shape[-1]))
        else:
            feats = feats[..., :max_frames]
        feats = feats.to(wav.device)
        out = self.model.encoder(feats).last_hidden_state
        mask = inputs.attention_mask
        if mask is not None:
            valid_mel = mask.sum(dim=1)
            valid_enc = (valid_mel + 1) // 2
            n = min(int(valid_enc.max().item()), out.shape[1])
            out = out[:, :n, :]
        return out


class SVCModel(nn.Module):
    """F0-conditioned conversion model, loading ``model-svc.pt`` exactly."""

    def __init__(self, config=None):
        super().__init__()
        from ..config import MODEL

        cfg = config or MODEL
        get = lambda k, d: getattr(cfg, k, d)
        self.config = cfg
        self.f0_encoder = nn.Embedding(get("f0_bin", 361), get("f0_dim", 512))
        self.cfm_decoder = CFMDecoder(cfg)
        self.vocoder = Vocoder(backend="soulx")
        self.mel = MelModule()

    @classmethod
    def from_pretrained(cls, path: str | Path | None = None, device: str = "auto") -> "SVCModel":
        path = Path(path) if path else MODELS_DIR / "SoulX-Singer" / "model-svc.pt"
        if not path.exists():
            raise FileNotFoundError(f"SVC checkpoint not found: {path}")
        model = cls()
        state = torch.load(path, map_location="cpu", weights_only=True)
        for wrapper in ("state_dict", "model", "generator"):
            if isinstance(state, dict) and wrapper in state and isinstance(state[wrapper], dict):
                state = state[wrapper]
                break
        model.load_state_dict(state, strict=True)
        model.eval()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return model.to(device)


@dataclass
class SVCRequest:
    """One conversion request."""

    source: str | Path  # the vocal to be replaced
    reference: str | Path  # the voice that should sing it
    output_path: str | Path | None = None
    pitch_shift: int = 0  # semitones; 0 with auto_shift picks by median F0
    auto_shift: bool = True
    n_steps: int = 32
    cfg: float = 3.0
    max_prompt_seconds: float = 10.0
    segment_seconds: float = 20.0  # long inputs are processed in windows


class SVCEngine:
    """Facade for vocal replacement, mirroring :class:`SynthEngine`."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        device: str = "auto",
        lazy: bool = True,
        whisper_name: str = "openai/whisper-base",
    ):
        self.device = device
        self._model_path = model_path
        self._model: SVCModel | None = None
        self._whisper: WhisperContentEncoder | None = None
        self._whisper_name = whisper_name

    # -- components ---------------------------------------------------------
    @property
    def model(self) -> SVCModel:
        if self._model is None:
            log.info("loading SVC model on %s", self.device)
            self._model = SVCModel.from_pretrained(self._model_path, device=self.device)
        return self._model

    @property
    def whisper(self) -> WhisperContentEncoder:
        if self._whisper is None:
            log.info("loading Whisper content encoder (%s)", self._whisper_name)
            dev = self.device
            if dev == "auto":
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            self._whisper = WhisperContentEncoder(self._whisper_name, device=dev)
        return self._whisper

    def is_model_available(self) -> bool:
        p = Path(self._model_path) if self._model_path else MODELS_DIR / "SoulX-Singer" / "model-svc.pt"
        return p.exists()

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _resample_features(feat: torch.Tensor, length: int) -> torch.Tensor:
        """Resample ``(B, T, D)`` content features to exactly ``length`` frames."""
        if feat.shape[1] == length:
            return feat
        f = feat.transpose(1, 2)
        f = F.interpolate(f, size=length, mode="linear", align_corners=False)
        return f.transpose(1, 2)

    def _voice_reference(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Reference mel and F0 for a library voice, blends included.

        A cloned voice keeps the mel of its source clip.  A blend has no clip
        of its own, so its reference is the timbre-weighted mix of its seeds'
        references -- the same recipe idea the synthesis path uses.
        """
        from ..voices import VoiceLibrary

        library = VoiceLibrary()
        voice = library.get(name)
        if voice is None:
            raise ValueError(
                f"参考音频不存在: {name}（请填写音频文件路径，或已注册的声线名称）"
            )

        def own_mel(v) -> np.ndarray | None:
            p = (v.meta or {}).get("reference_mel")
            if p and Path(p).exists():
                return np.load(p)
            return None

        mel = own_mel(voice)
        if mel is None:
            parts: list[tuple[float, np.ndarray]] = []
            for s in voice.seeds:
                src = library.get(s.name)
                if src is None:
                    continue
                m = own_mel(src)
                if m is not None and s.timbre > 0:
                    parts.append((s.timbre, m))
            if not parts:
                raise ValueError(
                    f"声线 {voice.name} 没有可用的参考 mel（请改用音频文件，或先克隆该声线）"
                )
            n = min(m.shape[1] for _, m in parts)
            total = sum(w for w, _ in parts)
            mel = sum(w * m[:, :n] for w, m in parts) / total

        f0 = np.asarray((voice.meta or {}).get("reference_f0") or [], dtype=np.float32)
        return mel, f0

    def _prompt_mel(self, reference: str | Path, max_seconds: float) -> np.ndarray:
        p = Path(reference)
        if p.exists():
            ref = load_audio(p)
            ref = ref[: int(max_seconds * AUDIO.sample_rate)]
            return mel_spectrogram(ref)
        mel, _ = self._voice_reference(str(reference))
        return mel[:, : int(max_seconds * AUDIO.frame_rate)]

    def _shift_for(self, src_f0: np.ndarray, ref_f0: np.ndarray, requested: int, auto: bool) -> int:
        if requested or not auto:
            return requested
        s, r = src_f0[src_f0 > 0], ref_f0[ref_f0 > 0]
        if s.size == 0 or r.size == 0:
            return 0
        # 5 bins per semitone: 20-cent bins, 100 cents per semitone
        return int(round(float(np.log2(np.median(r) / np.median(s)) * 1200 / 100)))

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def convert_segment(
        self,
        src_wav: np.ndarray,
        ref_mel: np.ndarray,
        *,
        pitch_shift: int = 0,
        n_steps: int = 32,
        cfg: float = 3.0,
    ) -> np.ndarray:
        """Convert one segment and return the waveform."""
        dev = next(self.model.parameters()).device
        m = self.model

        src = torch.as_tensor(src_wav, device=dev, dtype=torch.float32)[None, :]
        src_mel = m.mel(src)  # (1, M, T)
        n_frames = src_mel.shape[-1]

        pt_mel = torch.as_tensor(ref_mel, device=dev, dtype=torch.float32).T[None, :, :]
        pt_len = pt_mel.shape[1]

        f0 = estimate_f0(src_wav, method="autocorr").f0[:n_frames]
        coarse_gt = torch.as_tensor(
            f0_to_coarse(f0, shift=pitch_shift * 5), device=dev, dtype=torch.long
        )[None, :]

        content = self.whisper(src, AUDIO.sample_rate)
        content = self._resample_features(content, n_frames)

        cond = content + m.f0_encoder(coarse_gt)
        prompt_cond = cond[:, :1, :].expand(-1, pt_len, -1)
        full_cond = torch.cat([prompt_cond, cond], dim=1)

        generated = m.cfm_decoder.reverse_diffusion(
            prompt_mel=pt_mel, condition=full_cond, n_timesteps=n_steps, cfg=cfg
        )
        wav = m.vocoder(generated.transpose(1, 2))
        out = wav.reshape(-1).float().cpu().numpy()
        target = len(src_wav)
        if out.shape[-1] < target:
            out = np.pad(out, (0, target - out.shape[-1]))
        return out[:target]

    def convert(self, req: SVCRequest, progress=None) -> dict:
        """Run a full vocal replacement, segmenting long inputs."""
        src = load_audio(req.source)
        ref_mel = self._prompt_mel(req.reference, req.max_prompt_seconds)

        p = Path(req.reference)
        if p.exists():
            ref_f0 = estimate_f0(load_audio(p), method="autocorr").f0
        else:
            _, ref_f0 = self._voice_reference(str(req.reference))
        src_f0 = estimate_f0(src, method="autocorr").f0
        shift = self._shift_for(src_f0, ref_f0, req.pitch_shift, req.auto_shift)

        seg = int(req.segment_seconds * AUDIO.sample_rate)
        pieces: list[np.ndarray] = []
        total = max(1, (len(src) + seg - 1) // seg)
        for i in range(total):
            chunk = src[i * seg : (i + 1) * seg]
            if len(chunk) < AUDIO.hop_size * 4:
                break
            pieces.append(
                self.convert_segment(chunk, ref_mel, pitch_shift=shift, n_steps=req.n_steps, cfg=req.cfg)
            )
            if progress:
                progress((i + 1) / total, f"segment {i + 1}/{total}")
        out = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)

        if req.output_path:
            save_audio(req.output_path, out)
        return {
            "audio": out,
            "sample_rate": AUDIO.sample_rate,
            "duration": len(out) / AUDIO.sample_rate,
            "pitch_shift": shift,
            "segments": len(pieces),
            "output_path": str(req.output_path) if req.output_path else None,
        }
