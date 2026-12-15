"""Tests for the lyric -> phoneme front-end."""

from __future__ import annotations

from ai_singer.phoneme import PhonemeFrontend


def test_chinese_symbols_are_in_inventory(phoneset):
    fe = PhonemeFrontend(phoneset)
    res = fe.convert("好")
    assert res.symbols, "a common Chinese character should produce phonemes"
    assert all(s in phoneset for s in res.symbols)
    assert set(res.languages) == {"zh"}
    assert not res.unknown


def test_english_symbols_are_in_inventory(phoneset):
    fe = PhonemeFrontend(phoneset)
    res = fe.convert("hello")
    assert res.symbols
    assert all(s in phoneset for s in res.symbols)
    assert "en" in res.languages


def test_code_switching_keeps_both_languages(phoneset):
    fe = PhonemeFrontend(phoneset)
    res = fe.convert("你好 hello")
    assert "zh" in res.languages and "en" in res.languages
    assert all(s in phoneset for s in res.symbols)


def test_empty_input_is_empty_output(phoneset):
    fe = PhonemeFrontend(phoneset)
    assert fe.convert("").symbols == []
    assert fe.convert("   ").symbols == []


def test_convert_sequence_is_per_item(phoneset):
    fe = PhonemeFrontend(phoneset)
    out = fe.convert_sequence(["好", "hello"])
    assert len(out) == 2
    assert out[0].symbols and out[1].symbols


def test_missing_language_reports_unknown(phoneset):
    # a phoneset with only Chinese cannot pronounce English
    from ai_singer.phoneme import PhoneSet

    zh_only = PhoneSet.build(["zh"])
    fe = PhonemeFrontend(zh_only)
    res = fe.convert("hello")
    assert res.unknown
