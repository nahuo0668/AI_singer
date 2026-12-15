"""Phoneme front-end: text (lyrics) -> phoneme sequences.

The front-end is deliberately rule based and deterministic:

* Chinese goes through ``pypinyin`` (toneless, since the score supplies pitch)
  and is then split into initial + final, where a compound final is exploded
  into its canonical phoneme components.
* English goes through ``g2p_en`` and is mapped onto the English inventory.
* Mixed lyrics are handled per character/word, so one note can hold Chinese
  while the next holds English, which is the code-switching case a singing
  editor must support.

The output is always a list of *full* symbols (``zh_a``, ``en_iy``, ...), so
downstream code never needs to know which language produced them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .phone_set import PhoneSet

_ZH_CHAR = re.compile(r"[\u4e00-\u9fff]")
_EN_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
_LATIN_OR_CJK = re.compile(r"[\u4e00-\u9fff]|[A-Za-z]+(?:'[A-Za-z]+)*")

#: Pinyin initial -> inventory symbol (identity for most initials).
_ZH_INITIALS = {
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w",
}

#: Compound finals exploded into atoms.  Looked up as a dict, so order is
#: irrelevant; every key is a complete final spelling.
_ZH_FINAL_ATOMS: dict[str, list[str]] = {
    "iang": ["i", "ang"],
    "iong": ["i", "ong"],
    "uang": ["u", "ang"],
    "ueng": ["u", "eng"],
    "uai": ["u", "ai"],
    "uan": ["u", "an"],
    "ian": ["i", "an"],
    "iao": ["i", "ao"],
    "ing": ["i", "ng"],
    "van": ["v", "an"],
    "ve": ["v", "e"],
    "vn": ["v", "n"],
    "un": ["u", "en"],
    "ui": ["u", "ei"],
    "iu": ["i", "ou"],
    "ie": ["i", "eh"],
    "ia": ["i", "a"],
    "ua": ["u", "a"],
    "uo": ["u", "o"],
    "ar": ["a", "r"],
}

#: Finals kept as a single atom because the inventory models them as one.
_ZH_SIMPLE_FINALS = {
    "a", "o", "e", "eh", "i", "ii", "iii", "u", "v", "er",
    "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "ong",
    "mm", "nn", "ng",
}

# g2p_en emits ARPAbet; map to the inventory.
_EN_ARPA_TO_SYMBOL = {
    "AA": "aa", "AE": "ae", "AH": "ah", "AO": "ao", "AW": "aw", "AY": "ay",
    "EH": "eh", "ER": "er", "EY": "ey", "IH": "ih", "IY": "iy", "OW": "ow",
    "OY": "oy", "UH": "uh", "UW": "uw", "AX": "ax",
    "B": "b", "CH": "ch", "D": "d", "DH": "dh", "F": "f", "G": "g",
    "HH": "hh", "JH": "jh", "K": "k", "L": "l", "M": "m", "N": "n",
    "NG": "ng", "P": "p", "R": "r", "S": "s", "SH": "sh", "T": "t",
    "TH": "th", "V": "v", "W": "w", "Y": "y", "Z": "z", "ZH": "zh",
}

_EN_ARPA_VOWELS = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY",
    "OW", "OY", "UH", "UW", "AX",
}


@dataclass
class PhonemeResult:
    """Output of the front-end for one note/lyric chunk."""

    symbols: list[str] = field(default_factory=list)
    #: Per-symbol language id, parallel to ``symbols``.
    languages: list[str] = field(default_factory=list)
    #: OOV words the front-end could not pronounce.
    unknown: list[str] = field(default_factory=list)

    def extend(self, other: "PhonemeResult") -> None:
        self.symbols.extend(other.symbols)
        self.languages.extend(other.languages)
        self.unknown.extend(other.unknown)

    def __len__(self) -> int:
        return len(self.symbols)


class PhonemeFrontend:
    def __init__(self, phoneset: PhoneSet):
        self.phoneset = phoneset
        self._zh_available = any(p.lang == "zh" for p in phoneset)
        self._en_available = any(p.lang == "en" for p in phoneset)
        self._g2p_en = None
        self._pinyin = None

    # -- lazy backends ------------------------------------------------------
    def _pypinyin(self):
        if self._pinyin is None:
            from pypinyin import lazy_pinyin, Style

            self._pinyin = (lazy_pinyin, Style)
        return self._pinyin

    def _english_g2p(self):
        if self._g2p_en is None:
            from g2p_en import G2p

            self._g2p_en = G2p()
        return self._g2p_en

    # -- public API ---------------------------------------------------------
    def convert(self, lyric: str) -> PhonemeResult:
        """Convert a lyric string to phonemes, handling code-switching."""
        out = PhonemeResult()
        text = (lyric or "").strip()
        if not text:
            return out

        pos = 0
        for m in _LATIN_OR_CJK.finditer(text):
            gap = text[pos : m.start()]
            if gap.strip() and out.symbols:
                # punctuation/space between chunks: a short pause
                if "pau" in self.phoneset:
                    out.symbols.append("pau")
                    out.languages.append("misc")
            token = m.group(0)
            pos = m.end()
            if _ZH_CHAR.fullmatch(token):
                out.extend(self._zh_char(token))
            else:
                out.extend(self._en_word(token))
        return out

    def convert_sequence(self, lyrics: list[str]) -> list[PhonemeResult]:
        return [self.convert(x) for x in lyrics]

    # -- Chinese ------------------------------------------------------------
    def _zh_char(self, ch: str) -> PhonemeResult:
        res = PhonemeResult()
        if not self._zh_available:
            res.unknown.append(ch)
            return res

        lazy_pinyin, Style = self._pypinyin()
        # toneless: in singing the lexical tone is replaced by the melody
        py = lazy_pinyin(ch, style=Style.NORMAL, errors=lambda x: [""])[0]
        if not py:
            res.unknown.append(ch)
            return res

        # split initial / final
        initial = ""
        for cand in sorted(_ZH_INITIALS, key=len, reverse=True):
            if py.startswith(cand) and len(py) > len(cand):
                initial = cand
                break
        final = py[len(initial) :] if initial else py

        # y/w are orthographic; the underlying final starts with i/u
        if initial == "y":
            final = final if final.startswith("i") else "i" + final
        elif initial == "w":
            final = final if final.startswith("u") else "u" + final

        symbols: list[str] = []
        if initial:
            sym = f"zh_{initial}"
            if sym in self.phoneset:
                symbols.append(sym)
        symbols.extend(self._zh_final_atoms(final))

        for s in symbols:
            if s in self.phoneset:
                res.symbols.append(s)
                res.languages.append("zh")
            else:
                res.unknown.append(s)
        return res

    def _zh_final_atoms(self, final: str) -> list[str]:
        """Explode a pinyin final into full inventory symbols (``zh_`` prefixed)."""
        base = final
        erhua = False
        if base.endswith("r") and base not in ("er", "ar") and (base[:-1] + "r") not in _ZH_SIMPLE_FINALS:
            # keep explicit r-final forms that exist in the inventory
            if f"zh_{base}" in self.phoneset:
                return [f"zh_{base}"]
            erhua = True
            base = base[:-1]

        atoms: list[str]
        if base in _ZH_SIMPLE_FINALS:
            atoms = [base]
        else:
            atoms = _ZH_FINAL_ATOMS.get(base, [base])

        if erhua:
            # rhotacised: append the retroflex vowel tail
            atoms = atoms + ["er"]
        return [f"zh_{a}" for a in atoms]

    # -- English ------------------------------------------------------------
    def _en_word(self, word: str) -> PhonemeResult:
        res = PhonemeResult()
        if not self._en_available:
            res.unknown.append(word)
            return res
        g2p = self._english_g2p()
        for tok in g2p(word):
            tok = tok.strip()
            if not tok:
                continue
            key = tok.rstrip("012")
            if key in (" ",):
                if "pau" in self.phoneset:
                    res.symbols.append("pau")
                    res.languages.append("misc")
                continue
            sym_base = _EN_ARPA_TO_SYMBOL.get(key)
            if sym_base is None:
                res.unknown.append(tok)
                continue
            sym = f"en_{sym_base}"
            if sym in self.phoneset:
                res.symbols.append(sym)
                res.languages.append("en")
            else:
                res.unknown.append(sym)
        return res
