"""Shared test fixtures.

Tests run against the *small* model configuration by default so they stay fast
on CPU; the released-size configuration is only exercised where a test
explicitly asks for it.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass(frozen=True)
class TinyModelConfig:
    """A miniature copy of the model config, for CPU tests."""

    vocab_size: int = 64
    text_dim: int = 32
    pitch_dim: int = 32
    type_dim: int = 32
    f0_dim: int = 32
    f0_bin: int = 361
    encoder_layers: int = 1

    mel_dim: int = 128
    hidden_size: int = 32
    num_layers: int = 1
    num_heads: int = 4
    mlp_ratio: int = 2
    cfg_drop_prob: float = 0.2
    cond_codebook_size: int = 32
    sigma: float = 1e-5
    time_scheduler: str = "cos"

    n_steps: int = 2
    cfg: float = 3.0


@pytest.fixture
def tiny_config() -> TinyModelConfig:
    return TinyModelConfig()


@pytest.fixture
def phoneset():
    from ai_singer.phoneme import PhoneSet

    return PhoneSet.build()


@pytest.fixture
def library(tmp_path):
    from ai_singer.voices import VoiceLibrary

    return VoiceLibrary(root=tmp_path / "voices")
