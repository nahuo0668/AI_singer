"""Central configuration: paths, audio constants and runtime settings.

Every path is derived from ``ROOT`` so the project is relocatable: move the
folder and everything still resolves.  Override with ``AI_SINGER_HOME``.

The model defaults below mirror the released SoulX-Singer checkpoint, because
that is the architecture the pretrained weights load into.  A smaller
configuration is still available for from-scratch training (see
``docs/ARCHITECTURE.md``).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _project_root() -> Path:
    env = os.environ.get("AI_SINGER_HOME")
    if env:
        return Path(env).expanduser().resolve()
    # ai_singer/config.py -> ai_singer -> project root
    return Path(__file__).resolve().parent.parent


ROOT: Path = _project_root()

# --- directory layout -------------------------------------------------------
DATA_DIR: Path = ROOT / "data"
VOICES_DIR: Path = DATA_DIR / "voices"
PROJECTS_DIR: Path = DATA_DIR / "projects"
DATASETS_DIR: Path = DATA_DIR / "datasets"
CHECKPOINTS_DIR: Path = DATA_DIR / "checkpoints"
CACHE_DIR: Path = DATA_DIR / "cache"
MODELS_DIR: Path = ROOT / "pretrained_models"
WEB_DIR: Path = ROOT / "web"
DOCS_DIR: Path = ROOT / "docs"
LOGS_DIR: Path = DATA_DIR / "logs"

ALL_DIRS = (
    DATA_DIR,
    VOICES_DIR,
    PROJECTS_DIR,
    DATASETS_DIR,
    CHECKPOINTS_DIR,
    CACHE_DIR,
    MODELS_DIR,
    LOGS_DIR,
)


def ensure_dirs() -> None:
    """Create every runtime directory if it does not exist yet."""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


# --- audio constants --------------------------------------------------------
@dataclass(frozen=True)
class AudioConfig:
    """Mel front-end shared by the acoustic model and the vocoder.

    24 kHz, 1920-point FFT, 480-sample hop: a 50 Hz frame rate, i.e. 20 ms per
    frame.  These values must match the checkpoint exactly.
    """

    sample_rate: int = 24000
    hop_size: int = 480
    n_fft: int = 1920
    win_size: int = 1920
    num_mels: int = 128
    fmin: float = 0.0
    fmax: float = 12000.0
    mel_mean: float = -4.92
    mel_var: float = 8.14

    @property
    def frame_rate(self) -> float:
        """Frames per second (50 Hz for the defaults)."""
        return self.sample_rate / self.hop_size

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


AUDIO = AudioConfig()


# --- pitch ------------------------------------------------------------------
@dataclass(frozen=True)
class PitchConfig:
    """Log-spaced F0 quantisation.

    Bins are 20 cents wide starting at C1 (~32.7 Hz); bin 0 means unvoiced.
    """

    f0_min: float = 32.7031956625  # C1
    cents_per_bin: float = 20.0
    f0_bin: int = 361

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PITCH = PitchConfig()


# --- model ------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    """Sizes of the singing backbone (released SoulX-Singer configuration)."""

    # symbolic score encoder
    vocab_size: int = 3000
    text_dim: int = 512
    pitch_dim: int = 512
    type_dim: int = 512
    f0_dim: int = 512
    f0_bin: int = 361
    encoder_layers: int = 4

    # conditional flow-matching decoder
    mel_dim: int = 128
    hidden_size: int = 1024
    num_layers: int = 22
    num_heads: int = 16
    mlp_ratio: int = 4
    cfg_drop_prob: float = 0.2
    cond_codebook_size: int = 512
    sigma: float = 1e-5
    time_scheduler: str = "cos"

    # inference
    n_steps: int = 32
    cfg: float = 3.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL = ModelConfig()


# --- voice library ----------------------------------------------------------
@dataclass
class LibraryConfig:
    """Defaults for the voice library."""

    #: Weight a freshly added seed gets on each axis.  A seed is an
    #: *alteration* of the base voice, not an equal partner.
    default_seed_timbre: float = 0.2
    default_seed_style: float = 0.2
    #: Seeds whose weight is below this are pruned when a recipe is normalised.
    min_seed_weight: float = 0.01
    #: How a multi-seed recipe is collapsed into one timbre vector.
    blend_mode: str = "slerp"  # one of: slerp, lerp, attention


LIBRARY = LibraryConfig()


# --- runtime ----------------------------------------------------------------
@dataclass
class RuntimeConfig:
    device: str = field(default_factory=lambda: os.environ.get("AI_SINGER_DEVICE", "auto"))
    dtype: str = "float32"
    num_threads: int = 0
    api_host: str = "127.0.0.1"
    api_port: int = 8765

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except Exception:  # pragma: no cover - torch always present in prod
            pass
        return "cpu"


RUNTIME = RuntimeConfig()


def settings() -> dict[str, Any]:
    """Snapshot of the whole configuration, for /api/settings and logs."""
    return {
        "root": str(ROOT),
        "audio": AUDIO.to_dict(),
        "pitch": PITCH.to_dict(),
        "model": MODEL.to_dict(),
        "library": asdict(LIBRARY),
        "runtime": {
            "device": RUNTIME.resolved_device(),
            "dtype": RUNTIME.dtype,
            "api": f"{RUNTIME.api_host}:{RUNTIME.api_port}",
        },
        "paths": {
            "voices": str(VOICES_DIR),
            "projects": str(PROJECTS_DIR),
            "datasets": str(DATASETS_DIR),
            "checkpoints": str(CHECKPOINTS_DIR),
            "models": str(MODELS_DIR),
        },
    }
