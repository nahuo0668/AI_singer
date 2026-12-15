"""Tests for score planning: lyrics -> phonemes -> mel2note alignment."""

from __future__ import annotations

import pytest

from ai_singer.config import AUDIO
from ai_singer.engine import Note, Score, SynthEngine
from ai_singer.phoneme import PhoneSet


@pytest.fixture
def engine(tmp_path):
    from ai_singer.voices import VoiceLibrary

    return SynthEngine(
        phoneset=PhoneSet.build(),
        library=VoiceLibrary(root=tmp_path / "voices"),
        device="cpu",
        lazy=True,
    )


def test_total_duration_sums_notes():
    s = Score(notes=[Note(60, 0.5), Note(62, 1.0)])
    assert s.total_duration == pytest.approx(1.5)


def test_score_from_dict():
    s = Score.from_dict({"notes": [{"pitch": 60, "duration": 0.5, "lyric": "la"}], "language": "en"})
    assert s.notes[0].pitch == 60 and s.language == "en"


def test_mel2note_covers_every_frame():
    s = Score(notes=[Note(60, 0.5, "好"), Note(62, 0.5, "hello")])
    flat, mel2note = s.to_mel2note([["zh_h", "zh_a"], ["en_hh", "en_ax"]])
    assert flat == ["zh_h", "zh_a", "en_hh", "en_ax"]
    expected = int(round(0.5 * AUDIO.frame_rate)) * 2
    assert len(mel2note) == expected
    assert all(0 <= i < len(flat) for i in mel2note)


def test_mel2note_indices_stay_inside_their_note():
    s = Score(notes=[Note(60, 0.4), Note(62, 0.4)])
    per_note = [["zh_a", "zh_o", "zh_e"], ["en_iy", "en_uw"]]
    _, mel2note = s.to_mel2note(per_note)
    n0 = int(round(0.4 * AUDIO.frame_rate))
    assert set(mel2note[:n0]) <= {0, 1, 2}
    assert set(mel2note[n0:]) <= {3, 4}


def test_plan_produces_phonemes_and_frames(engine):
    score = Score(notes=[Note(60, 0.5, "好"), Note(64, 0.5, "星")])
    plan = engine.plan(score)
    assert plan["phonemes"]
    assert plan["frames"] == len(plan["mel2note"])
    assert plan["duration"] == pytest.approx(plan["frames"] / AUDIO.frame_rate)
    assert all(p in engine.phoneset for p in plan["phonemes"])


def test_plan_inserts_silence_for_empty_lyric(engine):
    plan = engine.plan(Score(notes=[Note(60, 0.2, "")]))
    assert plan["per_note"][0] == ["sil"]


def test_plan_reports_unknown_symbols(engine):
    plan = engine.plan(Score(notes=[Note(60, 0.2, "hello")]))
    assert isinstance(plan["unknown"], list)


def test_f0_curve_follows_note_pitch(engine):
    import numpy as np

    score = Score(notes=[Note(69, 0.5), Note(81, 0.5)])  # A4 = 440, A5 = 880
    f0 = engine._f0_curve(score, int(round(1.0 * AUDIO.frame_rate)))
    first = f0[:20]
    second = f0[len(f0) // 2 : len(f0) // 2 + 20]
    assert np.median(first) == pytest.approx(440, rel=0.05)
    assert np.median(second) == pytest.approx(880, rel=0.05)


def test_f0_curve_has_vibrato(engine):
    import numpy as np

    score = Score(notes=[Note(69, 1.0)])
    f0 = engine._f0_curve(score, int(round(1.0 * AUDIO.frame_rate)))
    voiced = f0[f0 > 0]
    assert voiced.std() > 0, "a sustained note should not be perfectly flat"


def test_note_type_marks_rests(engine):
    assert engine._note_type_sequence([["sil"], ["zh_a"]]) == [0, 1]


def test_info_reports_configuration(engine):
    info = engine.info()
    assert info["sample_rate"] == AUDIO.sample_rate
    assert info["frame_rate"] == AUDIO.frame_rate
    assert info["phonemes"] > 0
