"""Top-level singing synthesis model.

Combines the symbolic score encoder, the conditional flow-matching decoder and
the Vocos vocoder into one ``torch.nn.Module`` whose ``state_dict`` layout
matches the SoulX-Singer release exactly, so the published weights load with
``strict=True``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from ..config import AUDIO, MODEL, MODELS_DIR, PITCH
from ..phoneme.phone_set import PhoneSet
from .modules.content_encoder import ConvNeXtV2Block, f0_to_coarse
from .modules.flow_matching import CFMDecoder
from .modules.vocoder import MelModule, Vocoder

log = logging.getLogger(__name__)


@dataclass
class ScoreInput:
    """Symbolic inputs for one synthesis call.

    ``phonemes``, ``note_pitch``, ``note_type`` and ``mel2note`` share one note
    index space: ``mel2note[t]`` indexes the first three for mel frame ``t``.
    """

    phonemes: list[int]
    note_pitch: list[int]
    note_type: list[int]
    mel2note: list[int]
    f0: Optional[list[float]] = None
    prompt_mel: Optional[np.ndarray] = None
    prompt_len: int = 0


class SoulXSingerModel(nn.Module):
    """Non-autoregressive flow-matching singer.

    Control modes:

    * ``score`` - pitch comes from MIDI notes (stable pronunciation)
    * ``melody`` - pitch comes from the continuous F0 curve (expressive)
    """

    def __init__(self, config=None, phoneset: PhoneSet | None = None):
        super().__init__()
        cfg = config or MODEL
        get = lambda k, d: getattr(cfg, k, d)
        self.config = cfg
        self.phoneset = phoneset or PhoneSet.build()

        # --- symbolic score encoder (note level) ---------------------------
        self.note_text_encoder = nn.Embedding(get("vocab_size", 3000), get("text_dim", 512))
        self.note_pitch_encoder = nn.Embedding(256, get("pitch_dim", 512))
        self.note_type_encoder = nn.Embedding(256, get("type_dim", 512))
        self.f0_encoder = nn.Embedding(get("f0_bin", 361), get("f0_dim", 512))
        self.preflow = nn.Sequential(
            *[
                ConvNeXtV2Block(get("text_dim", 512), get("text_dim", 512) * 2)
                for _ in range(get("encoder_layers", 4))
            ]
        )

        # --- acoustic decoder + vocoder -----------------------------------
        self.cfm_decoder = CFMDecoder(cfg)
        self.vocoder = Vocoder(backend="soulx")
        self.mel = MelModule()

    # -- F0 -----------------------------------------------------------------
    @staticmethod
    def f0_to_coarse(f0: torch.Tensor, shift: int = 0) -> torch.Tensor:
        return f0_to_coarse(f0, shift)

    @staticmethod
    def _auto_pitch_shift(pt: torch.Tensor, gt: torch.Tensor, control: str) -> int:
        """Shift the target pitch into the reference singer's register."""
        pv, gv = pt[pt > 0], gt[gt > 0]
        if len(pv) == 0 or len(gv) == 0:
            return 0
        if control == "score":
            return int(round((torch.median(pv) - torch.median(gv)).item()))
        return int(round((torch.log2(pv.median() / gv.median()) * 1200 / 100).item()))

    # -- condition ----------------------------------------------------------
    def build_condition(
        self,
        phonemes: torch.Tensor,
        note_pitch: torch.Tensor,
        note_type: torch.Tensor,
        mel2note: torch.Tensor,
        f0: torch.Tensor | None = None,
        f0_shift: int = 0,
        voice_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build the frame-aligned 512-d condition and inject voice identity."""
        h = (
            self.note_text_encoder(phonemes)
            + self.note_pitch_encoder(note_pitch)
            + self.note_type_encoder(note_type)
        )
        h = self.preflow(h)
        if mel2note.max() >= h.shape[1]:
            mel2note = torch.clamp(mel2note, 0, h.shape[1] - 1)
        h = torch.gather(h, 1, mel2note.unsqueeze(-1).expand(-1, -1, h.shape[-1]))

        if f0 is not None:
            if f0.shape[1] < h.shape[1]:
                f0 = _pad_1d(f0, h.shape[1])
            h = h + self.f0_encoder(self.f0_to_coarse(f0[:, : h.shape[1]], f0_shift))

        if voice_condition is not None:
            if voice_condition.dim() == 1:
                voice_condition = voice_condition[None, None, :].expand(h.shape[0], h.shape[1], -1)
            elif voice_condition.dim() == 2:
                voice_condition = voice_condition.unsqueeze(1).expand(-1, h.shape[1], -1)
            if voice_condition.shape[1] < h.shape[1]:
                voice_condition = _pad_1d(voice_condition, h.shape[1])
            h = h + voice_condition[:, : h.shape[1], :]
        return h

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def infer(
        self,
        score: ScoreInput,
        control: str = "melody",
        n_steps: int | None = None,
        cfg: float | None = None,
        pitch_shift: int = 0,
        auto_shift: bool = False,
        device: str = "cpu",
        voice_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Synthesize a waveform.

        ``prompt_mel`` in ``score`` supplies the reference timbre: it is used as
        the unnoised prefix in in-context learning.  A 3-10 second clean vocal
        is enough for zero-shot cloning.
        """
        dev = torch.device(device)
        ph = torch.as_tensor(score.phonemes, device=dev, dtype=torch.long)[None, :]
        np_ = torch.as_tensor(score.note_pitch, device=dev, dtype=torch.long)[None, :]
        nt = torch.as_tensor(score.note_type, device=dev, dtype=torch.long)[None, :]
        m2n = torch.as_tensor(score.mel2note, device=dev, dtype=torch.long)[None, :]

        if score.f0 is not None:
            gt_f0 = torch.as_tensor(score.f0, device=dev, dtype=torch.float32)[None, :]
        else:
            gt_f0 = torch.zeros_like(m2n, dtype=torch.float32)

        if score.prompt_mel is not None:
            pt_mel = torch.as_tensor(score.prompt_mel, device=dev, dtype=torch.float32)
            if pt_mel.dim() == 2:
                pt_mel = pt_mel.unsqueeze(0)
        else:
            pt_mel = torch.zeros(1, AUDIO.num_mels, 0, device=dev)

        pt_len = pt_mel.shape[-1]
        gt_len = m2n.shape[-1]
        if gt_len <= 0:
            raise ValueError("empty score: mel2note has no frames")
        if control not in ("melody", "score"):
            raise ValueError(f"unknown control mode: {control}")

        if pt_len and auto_shift and pitch_shift == 0:
            pitch_shift = self._auto_pitch_shift(gt_f0[:, :pt_len], gt_f0, control)

        if gt_f0.shape[1] < gt_len:
            gt_f0 = _pad_1d(gt_f0, gt_len)
        gt_f0 = gt_f0[:, :gt_len]

        cond = self.build_condition(
            ph, np_, nt, m2n, f0=gt_f0, f0_shift=pitch_shift * 5, voice_condition=voice_condition
        )

        # in-context prompt: the reference mel is prefixed to the target frames
        if pt_len:
            prompt_cond = cond[:, :1, :].expand(-1, pt_len, -1)
            full_cond = torch.cat([prompt_cond, cond], dim=1)
        else:
            full_cond = cond

        generated = self.cfm_decoder.reverse_diffusion(
            prompt_mel=pt_mel.transpose(1, 2),
            condition=full_cond,
            n_timesteps=n_steps or self.config.n_steps,
            cfg=cfg if cfg is not None else self.config.cfg,
        )
        audio = self.vocoder(generated.transpose(1, 2))
        # (B, 1, N) -> (N,): callers consume a mono waveform
        return audio.squeeze(0).squeeze(0)

    # -- checkpoint ---------------------------------------------------------
    @classmethod
    def from_pretrained(
        cls,
        path: str | Path | None = None,
        device: str = "auto",
        phoneset: PhoneSet | None = None,
    ) -> "SoulXSingerModel":
        """Load the SoulX-Singer release checkpoint.

        The released checkpoint uses 3000 phoneme ids and a 22-layer /
        1024-unit DiT.  The config is read from the same directory so shapes
        are correct before ``load_state_dict``.
        """
        path = Path(path) if path else MODELS_DIR / "SoulX-Singer" / "model.pt"
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")

        cfg = _config_from_yaml(path.parent / "config.yaml")
        model_cfg = _model_config_from(cfg)
        model = cls(config=model_cfg, phoneset=phoneset)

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


def _pad_1d(x: torch.Tensor, length: int) -> torch.Tensor:
    """Pad a ``(B, T, D)`` or ``(B, T)`` tensor to ``length`` frames."""
    if x.shape[1] >= length:
        return x[:, :length]
    pad = length - x.shape[1]
    if x.dim() == 3:
        return torch.nn.functional.pad(x, (0, 0, 0, pad), mode="replicate")
    return torch.nn.functional.pad(x, (0, pad))


def _config_from_yaml(path: Path):
    if not path.exists():
        return None
    try:
        import yaml

        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@dataclass
class _ModelConfigLike:
    """Config object with attributes, built from the release YAML."""

    vocab_size: int = 3000
    text_dim: int = 512
    pitch_dim: int = 512
    type_dim: int = 512
    f0_dim: int = 512
    f0_bin: int = 361
    encoder_layers: int = 4
    mel_dim: int = 128
    hidden_size: int = 1024
    num_layers: int = 22
    num_heads: int = 16
    cfg_drop_prob: float = 0.2
    cond_codebook_size: int = 512
    sigma: float = 1e-5
    time_scheduler: str = "cos"
    n_steps: int = 32
    cfg: float = 3.0


def _model_config_from(cfg: dict | None):
    if not cfg:
        return _ModelConfigLike()
    model = cfg.get("model", {}) or {}
    encoder = model.get("encoder", {}) or {}
    fm = model.get("flow_matching", {}) or {}
    infer = cfg.get("infer", {}) or {}
    get = lambda section, key, default: section.get(key, default)
    return _ModelConfigLike(
        vocab_size=get(encoder, "vocab_size", 3000),
        text_dim=get(encoder, "text_dim", 512),
        pitch_dim=get(encoder, "pitch_dim", 512),
        type_dim=get(encoder, "type_dim", 512),
        f0_dim=get(encoder, "f0_dim", 512),
        f0_bin=get(encoder, "f0_bin", 361),
        encoder_layers=get(encoder, "num_layers", 4),
        mel_dim=get(fm, "mel_dim", 128),
        hidden_size=get(fm, "hidden_size", 1024),
        num_layers=get(fm, "num_layers", 22),
        num_heads=get(fm, "num_heads", 16),
        cfg_drop_prob=get(fm, "cfg_drop_prob", 0.2),
        cond_codebook_size=get(fm, "cond_codebook_size", 512),
        sigma=get(fm, "sigma", 1e-5),
        time_scheduler=get(fm, "time_scheduler", "cos"),
        n_steps=get(infer, "n_steps", 32),
        cfg=float(get(infer, "cfg", 3)),
    )
