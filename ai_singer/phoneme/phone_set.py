"""Unified phoneme inventory.

Design
------
A phoneme is identified by ``<lang>_<symbol>``.  The language prefix is not
cosmetic: the same IPA symbol is realised differently in different languages,
so the model must be able to tell them apart.  This mirrors the convention seen
in production systems (and in the ACE Studio phoneme vocabulary installed
locally, which prefixes every symbol with ``zh_``/``ja_``/``en_``/...).

Each phoneme carries a *kind*:

* ``head``  - an onset consonant (belongs to the syllable's left edge)
* ``vowel`` - the nucleus; a syllable has exactly one contiguous vowel span
* ``tail``  - a coda consonant
* ``misc``  - pauses, breaths, padding

The syllable grammar is therefore ``head* vowel+ tail*``, which is language
independent and is the same grammar used by production singing editors.

Special symbols
---------------
``sil``  silence / rest
``pau``  phrase pause
``br``   breath
``sp``   short pause
``pad``  padding (never fed to the model as content)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

#: Languages in priority order.  The first two are enabled by default; the rest
#: are declared so the inventory stays extensible without a schema change.
LANGUAGES: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "es": "Spanish",
    "ko": "Korean",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
}

DEFAULT_LANGUAGES = ("zh", "en")

HEAD, VOWEL, TAIL, MISC = "head", "vowel", "tail", "misc"


@dataclass(frozen=True)
class Phoneme:
    symbol: str  # full symbol, e.g. "zh_a"
    base: str  # bare symbol, e.g. "a"
    lang: str  # "zh"
    kind: str  # head | vowel | tail | misc
    hint: str = ""  # prose hint of what it sounds like

    @property
    def is_misc(self) -> bool:
        return self.kind == MISC

    @property
    def is_voiced_candidate(self) -> bool:
        """Whether this phoneme can carry pitch (vowels and sonorants)."""
        return self.kind == VOWEL or self.base in _SONORANTS


#: Consonants that can carry F0 in singing (nasals, liquids, glides).
_SONORANTS = frozenset(
    {
        "m", "n", "ng", "l", "r", "w", "y", "j", "v",
        "ny", "ng", "rr", "ll", "w", "y",
    }
)

# ---------------------------------------------------------------------------
# Chinese (Mandarin) - pinyin initials and finals, toneless.
# Tones are intentionally dropped: in singing the pitch comes from the score,
# not from the lexical tone, so tone is not a phoneme feature here.
# ---------------------------------------------------------------------------
_ZH_HEADS = [
    ("b", "b in 'book'"), ("p", "p in 'pool'"), ("m", "m in 'moon'"),
    ("f", "f in 'food'"), ("d", "d in 'door'"), ("t", "t in 'tool'"),
    ("n", "n in 'noon'"), ("l", "l in 'look'"), ("g", "g in 'go'"),
    ("k", "k in 'cool'"), ("h", "h in 'hello'"), ("j", "j in 'jeep'"),
    ("q", "ch-ish, aspirated j"), ("x", "sh-ish, palatal s"),
    ("zh", "zh in 'judge'"), ("ch", "ch in 'church'"), ("sh", "sh in 'shoe'"),
    ("r", "r in 'run' (retroflex)"), ("z", "z in 'zoom'"), ("c", "ts in 'cats'"),
    ("s", "s in 'sun'"), ("y", "y in 'yes'"), ("w", "w in 'we'"),
]

_ZH_VOWELS = [
    ("a", "a in 'father'"), ("o", "o in 'more'"), ("e", "e in 'her' (schwa-ish)"),
    ("eh", "e in 'bed'"), ("i", "i in 'see'"), ("ii", "z in 'zoom' (apical)"),
    ("iii", "zh in 'judge' (apical)"), ("u", "u in 'boot'"),
    ("v", "ü, u in French 'tu'"), ("er", "er in 'her' (rhotic)"),
    ("ai", "ai in 'eye'"), ("ei", "ei in 'eight'"), ("ao", "ou in 'out'"),
    ("ou", "o in 'go'"), ("an", "an in 'sun'"), ("en", "en in 'taken'"),
    ("ang", "ang in 'song'"), ("eng", "eng in 'sung'"), ("ong", "ong in 'song'"),
    ("ia", "ya in 'yard'"), ("ie", "ye in 'yes'"), ("iao", "iao in 'meow'"),
    ("iu", "iu in 'yo'"), ("ian", "ian in 'yen'"), ("in", "in in 'seen'"),
    ("iang", "iang in 'young'"), ("ing", "ing in 'sing'"), ("iong", "iong in 'yong'"),
    ("ua", "wa in 'wand'"), ("uo", "uo in 'war'"), ("uai", "uai in 'why'"),
    ("ui", "uei in 'way'"), ("uan", "uan in 'wander'"), ("un", "uen in 'wonder'"),
    ("uang", "uang in 'wang'"), ("ueng", "weng in 'went'"), ("ve", "üe, ue in French"),
    ("van", "üan"), ("vn", "ün"),
    ("mm", "syllabic m"), ("nn", "syllabic n"), ("ng", "syllabic ng"),
]

#: Erhua (rhotacised) finals: a vowel followed by a retroflex r.
_ZH_ERHUA = [
    (base + "r", hint + " + r")
    for base, hint in [
        ("a", "a"), ("o", "o"), ("e", "e"), ("ai", "ai"), ("ei", "ei"),
        ("ao", "ao"), ("ou", "ou"), ("an", "an"), ("en", "en"), ("ang", "ang"),
        ("eng", "eng"), ("ia", "ia"), ("ie", "ie"), ("u", "u"), ("uo", "uo"),
        ("ua", "ua"), ("ian", "ian"), ("in", "in"), ("iang", "iang"),
        ("ing", "ing"), ("iong", "iong"), ("uan", "uan"), ("un", "un"),
        ("uang", "uang"),
    ]
]

# ---------------------------------------------------------------------------
# English - ARPAbet-inspired IPA-leaning symbols.
# ---------------------------------------------------------------------------
_EN_VOWELS = [
    ("aa", "a in 'father'"), ("ae", "a in 'cat'"), ("ah", "u in 'cup'"),
    ("ao", "aw in 'saw'"), ("aw", "ow in 'cow'"), ("ay", "i in 'bite'"),
    ("eh", "e in 'bed'"), ("er", "er in 'bird'"), ("ey", "ay in 'day'"),
    ("ih", "i in 'bit'"), ("iy", "ee in 'see'"), ("ow", "o in 'go'"),
    ("oy", "oy in 'boy'"), ("uh", "u in 'book'"), ("uw", "oo in 'boot'"),
    ("ax", "schwa"),
]
_EN_HEADS = [
    ("b", "b in 'book'"), ("ch", "ch in 'cheese'"), ("d", "d in 'dog'"),
    ("dh", "th in 'this'"), ("f", "f in 'fish'"), ("g", "g in 'go'"),
    ("hh", "h in 'hat'"), ("jh", "j in 'jump'"), ("k", "k in 'cat'"),
    ("l", "l in 'lip'"), ("m", "m in 'man'"), ("n", "n in 'no'"),
    ("ng", "ng in 'sing'"), ("p", "p in 'pen'"), ("r", "r in 'red'"),
    ("s", "s in 'see'"), ("sh", "sh in 'she'"), ("t", "t in 'top'"),
    ("th", "th in 'think'"), ("v", "v in 'van'"), ("w", "w in 'we'"),
    ("y", "y in 'yes'"), ("z", "z in 'zoo'"), ("zh", "s in 'measure'"),
]
_EN_TAILS = [
    ("s", "plural / 3rd person -s"), ("d", "past -ed"), ("t", "past -ed (voiceless)"),
    ("z", "plural -s (voiced)"), ("m", "syllabic m"), ("n", "syllabic n"),
]

_MISC = [
    ("sil", "silence / rest"),
    ("pau", "phrase pause"),
    ("br", "breath"),
    ("sp", "short pause"),
    ("pad", "padding"),
]


def _dedupe(items: list[Phoneme]) -> list[Phoneme]:
    """Drop repeated symbols, keeping the first occurrence.

    The inventory is assembled from several tables (plain finals, erhua
    finals, ...) that can legitimately overlap; a duplicate symbol would
    otherwise break the symbol -> id mapping.
    """
    seen: dict[str, Phoneme] = {}
    for p in items:
        seen.setdefault(p.symbol, p)
    return list(seen.values())


@dataclass
class PhoneSet:
    """An ordered, index-addressable phoneme inventory.

    The index of a phoneme is its embedding id, so the mapping must be stable:
    it is written to disk alongside a trained checkpoint and reloaded with it.
    """

    phonemes: list[Phoneme] = field(default_factory=list)
    _index: dict[str, int] = field(default_factory=dict, repr=False)

    # -- construction -------------------------------------------------------
    @classmethod
    def build(cls, languages: Iterable[str] = DEFAULT_LANGUAGES) -> "PhoneSet":
        langs = tuple(dict.fromkeys(languages))
        items: list[Phoneme] = []

        for sym, hint in _MISC:
            items.append(Phoneme(sym, sym, "misc", MISC, hint))

        for lang in langs:
            if lang == "zh":
                for base, hint in _ZH_HEADS:
                    items.append(Phoneme(f"zh_{base}", base, "zh", HEAD, hint))
                for base, hint in _ZH_VOWELS:
                    items.append(Phoneme(f"zh_{base}", base, "zh", VOWEL, hint))
                for base, hint in _ZH_ERHUA:
                    items.append(Phoneme(f"zh_{base}", base, "zh", VOWEL, hint))
            elif lang == "en":
                for base, hint in _EN_HEADS:
                    items.append(Phoneme(f"en_{base}", base, "en", HEAD, hint))
                for base, hint in _EN_VOWELS:
                    items.append(Phoneme(f"en_{base}", base, "en", VOWEL, hint))
                for base, hint in _EN_TAILS:
                    items.append(Phoneme(f"en_{base}", base, "en", TAIL, hint))
            else:
                # Other languages are declared but not yet populated: the
                # inventory stays valid and the front-end reports them as
                # unsupported rather than silently mispronouncing.
                continue

        ps = cls(phonemes=_dedupe(items))
        ps._reindex()
        return ps

    def _reindex(self) -> None:
        self._index = {p.symbol: i for i, p in enumerate(self.phonemes)}

    # -- access -------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.phonemes)

    def __iter__(self) -> Iterator[Phoneme]:
        return iter(self.phonemes)

    def __contains__(self, symbol: object) -> bool:
        return symbol in self._index

    def id_of(self, symbol: str) -> int:
        return self._index[symbol]

    def get(self, symbol: str) -> Phoneme | None:
        i = self._index.get(symbol)
        return self.phonemes[i] if i is not None else None

    def ids_of(self, symbols: Iterable[str]) -> list[int]:
        return [self.id_of(s) for s in symbols]

    def symbols_of(self, ids: Iterable[int]) -> list[str]:
        return [self.phonemes[i].symbol for i in ids]

    def for_language(self, lang: str) -> list[Phoneme]:
        return [p for p in self.phonemes if p.lang == lang]

    def languages(self) -> list[str]:
        seen: list[str] = []
        for p in self.phonemes:
            if p.lang not in seen:
                seen.append(p.lang)
        return seen

    def heads(self, lang: str | None = None) -> list[str]:
        return [p.symbol for p in self.phonemes if p.kind == HEAD and (lang is None or p.lang == lang)]

    def vowels(self, lang: str | None = None) -> list[str]:
        return [p.symbol for p in self.phonemes if p.kind == VOWEL and (lang is None or p.lang == lang)]

    def tails(self, lang: str | None = None) -> list[str]:
        return [p.symbol for p in self.phonemes if p.kind == TAIL and (lang is None or p.lang == lang)]

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": 1,
            "languages": self.languages(),
            "phonemes": [
                {"symbol": p.symbol, "base": p.base, "lang": p.lang, "kind": p.kind, "hint": p.hint}
                for p in self.phonemes
            ],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PhoneSet":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        ps = cls(
            phonemes=[
                Phoneme(d["symbol"], d["base"], d["lang"], d["kind"], d.get("hint", ""))
                for d in data["phonemes"]
            ]
        )
        ps._reindex()
        return ps


def parse_syllable(symbols: list[str], phoneset: PhoneSet) -> tuple[list[str], list[str], list[str]]:
    """Split a phoneme sequence into ``(head, vowels, tail)``.

    Raises ``ValueError`` when the sequence is not a legal syllable, which is
    what the grammar ``head* vowel+ tail*`` enforces.  A consonant's role is
    decided by its *position*, not by its stored kind: many symbols (English
    ``s``, ``n``, ``m``) are valid both as an onset and as a coda.
    """
    head: list[str] = []
    vowels: list[str] = []
    tail: list[str] = []
    state = "head"
    for s in symbols:
        p = phoneset.get(s)
        if p is None:
            raise ValueError(f"unknown phoneme: {s}")
        if p.is_misc:
            raise ValueError(f"misc phoneme {s} inside a syllable")
        if p.kind == VOWEL:
            state = "vowel"
            vowels.append(s)
        elif state == "vowel":
            state = "tail"
            tail.append(s)
        elif state == "tail":
            tail.append(s)
        else:
            head.append(s)
    if not vowels:
        raise ValueError(f"syllable has no vowel: {symbols}")
    return head, vowels, tail
