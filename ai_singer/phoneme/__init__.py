"""Phoneme subsystem: inventory, front-end and alignment."""

from .g2p import PhonemeFrontend, PhonemeResult
from .phone_set import (
    DEFAULT_LANGUAGES,
    HEAD,
    LANGUAGES,
    MISC,
    TAIL,
    VOWEL,
    PhoneSet,
    Phoneme,
    parse_syllable,
)

__all__ = [
    "PhoneSet",
    "Phoneme",
    "PhonemeFrontend",
    "PhonemeResult",
    "parse_syllable",
    "LANGUAGES",
    "DEFAULT_LANGUAGES",
    "HEAD",
    "VOWEL",
    "TAIL",
    "MISC",
]
