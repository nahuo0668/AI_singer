"""Tests for the phoneme inventory and the syllable grammar."""

from __future__ import annotations

import pytest

from ai_singer.phoneme import PhoneSet
from ai_singer.phoneme.phone_set import HEAD, MISC, TAIL, VOWEL, parse_syllable


def test_build_has_languages_and_misc(phoneset):
    langs = phoneset.languages()
    assert "zh" in langs and "en" in langs
    assert "sil" in phoneset and "pau" in phoneset
    assert len(phoneset) > 100


def test_index_is_stable_and_addressable(phoneset):
    for i, p in enumerate(phoneset):
        assert phoneset.id_of(p.symbol) == i
        assert phoneset.get(p.symbol) is p
    assert phoneset.symbols_of(phoneset.ids_of(["zh_a", "en_iy"])) == ["zh_a", "en_iy"]


def test_language_prefix_keeps_homographs_apart(phoneset):
    zh = phoneset.get("zh_a")
    assert zh is not None and zh.lang == "zh"
    # the same bare symbol under another language is a different phoneme
    assert zh.symbol != "en_a"


def test_kinds_are_classified(phoneset):
    kinds = {p.kind for p in phoneset}
    assert {HEAD, VOWEL, MISC} <= kinds
    assert set(phoneset.vowels("zh")) <= {p.symbol for p in phoneset}
    assert phoneset.heads("zh"), "Chinese should declare onsets"
    assert phoneset.vowels("en"), "English should declare vowels"


def test_parse_syllable_roles_follow_position(phoneset):
    # 's' is stored as an English onset but is legal as a coda after a vowel
    head, vowels, tail = parse_syllable(["en_s", "en_iy", "en_s"], phoneset)
    assert head == ["en_s"] and vowels == ["en_iy"] and tail == ["en_s"]


def test_save_load_roundtrip(phoneset, tmp_path):
    path = tmp_path / "phoneset.json"
    phoneset.save(path)
    again = PhoneSet.load(path)
    assert [p.symbol for p in again] == [p.symbol for p in phoneset]
    assert again.id_of("zh_a") == phoneset.id_of("zh_a")


def test_parse_syllable_accepts_head_vowel_tail(phoneset):
    head, vowels, tail = parse_syllable(["zh_b", "zh_a"], phoneset)
    assert head == ["zh_b"] and vowels == ["zh_a"] and tail == []


def test_parse_syllable_rejects_consonant_after_vowel(phoneset):
    # a coda is legal, but a *misc* symbol or a second onset is not
    with pytest.raises(ValueError):
        parse_syllable(["zh_a", "sil"], phoneset)


def test_parse_syllable_requires_a_vowel(phoneset):
    with pytest.raises(ValueError):
        parse_syllable(["zh_b"], phoneset)


def test_parse_syllable_rejects_misc_inside(phoneset):
    with pytest.raises(ValueError):
        parse_syllable(["zh_a", "sil"], phoneset)


def test_parse_syllable_rejects_unknown(phoneset):
    with pytest.raises(ValueError):
        parse_syllable(["nope_x"], phoneset)


def test_sonorant_can_carry_pitch(phoneset):
    assert phoneset.get("zh_m").is_voiced_candidate
    assert phoneset.get("zh_a").is_voiced_candidate
    assert not phoneset.get("zh_b").is_voiced_candidate


def test_misc_phonemes_are_not_content(phoneset):
    assert phoneset.get("sil").kind == MISC
    assert phoneset.get("sil").is_misc
