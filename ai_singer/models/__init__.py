"""Singing synthesis models."""

from .modules import (
    CFMDecoder,
    ConvNeXtV2Block,
    FlowMatchingTransformer,
    MelModule,
    Vocoder,
    VocosVocoder,
    build_pitch_template,
    f0_to_coarse,
)
from .soulx_singer import ScoreInput, SoulXSingerModel

__all__ = [
    "SoulXSingerModel",
    "ScoreInput",
    "CFMDecoder",
    "FlowMatchingTransformer",
    "ConvNeXtV2Block",
    "f0_to_coarse",
    "build_pitch_template",
    "Vocoder",
    "VocosVocoder",
    "MelModule",
]
