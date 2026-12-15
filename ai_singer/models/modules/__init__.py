"""Neural modules for the singing backbone.

Structure follows the reference SoulX-Singer design (Apache-2.0, see
``docs/ATTRIBUTION.md``):

    score + text + f0  ->  embedding sum  ->  ConvNeXtV2 stack
                       ->  mel2note expansion  ->  frame-wise condition
                       ->  conditional flow-matching DiT  ->  mel
                       ->  Vocos vocoder  ->  waveform

The modules here are a clean-room reimplementation of that architecture.  All
tensor shapes and the flow-matching formulation are kept compatible with the
released checkpoint so the pretrained weights load directly.
"""

from .content_encoder import ConvNeXtV2Block, GlobalResponseNorm, build_pitch_template, f0_to_coarse
from .flow_matching import CFMDecoder, DiffLlama, FlowMatchingTransformer, LlamaBlock
from .vocoder import ISTFTHead, MelModule, Vocoder, VocosBackbone, VocosVocoder

__all__ = [
    "CFMDecoder",
    "FlowMatchingTransformer",
    "DiffLlama",
    "LlamaBlock",
    "ConvNeXtV2Block",
    "GlobalResponseNorm",
    "f0_to_coarse",
    "build_pitch_template",
    "Vocoder",
    "VocosVocoder",
    "VocosBackbone",
    "ISTFTHead",
    "MelModule",
]
