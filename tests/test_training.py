"""Tests for the dataset layer and the training loop."""

from __future__ import annotations

import numpy as np
import pytest

from ai_singer.audio.processing import save_audio
from ai_singer.config import AUDIO
from ai_singer.phoneme import PhoneSet, PhonemeFrontend
from ai_singer.training import VoicebankDataset, Utterance


@pytest.fixture
def wav(tmp_path):
    """A short synthetic sung tone on disk."""
    sr = AUDIO.sample_rate
    t = np.arange(sr, dtype=np.float32) / sr
    sig = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    path = tmp_path / "take1.wav"
    save_audio(path, sig)
    return path


def test_add_file_runs_g2p_and_f0(wav, tmp_path):
    ds = VoicebankDataset("v", root=tmp_path / "ds")
    fe = PhonemeFrontend(PhoneSet.build())
    utt = ds.add_file(wav, "好", frontend=fe)
    assert utt.phonemes
    assert len(utt.durations) == len(utt.phonemes)
    assert utt.f0 and any(x > 0 for x in utt.f0)
    assert (tmp_path / "ds" / "wavs" / "take1.wav").exists()


def test_add_file_handles_empty_lyric(wav, tmp_path):
    ds = VoicebankDataset("v", root=tmp_path / "ds")
    utt = ds.add_file(wav, "", frontend=PhonemeFrontend(PhoneSet.build()))
    assert utt.durations == []


def test_save_and_load_roundtrip(wav, tmp_path):
    root = tmp_path / "ds"
    ds = VoicebankDataset("v", root=root)
    ds.add_file(wav, "好", frontend=PhonemeFrontend(PhoneSet.build()))
    ds.phoneset = PhoneSet.build()
    ds.save()

    again = VoicebankDataset.load("v", root=root)
    assert len(again.utterances) == 1
    assert again.utterances[0].phonemes == ds.utterances[0].phonemes
    assert again.phoneset is not None
    assert len(again.phoneset) == len(ds.phoneset)


def test_load_of_missing_dataset_is_empty(tmp_path):
    ds = VoicebankDataset.load("nope", root=tmp_path / "none")
    assert ds.utterances == []


def test_coarse_align_fills_durations(wav, tmp_path):
    ds = VoicebankDataset("v", root=tmp_path / "ds")
    ds.add_file(wav, "你好", frontend=PhonemeFrontend(PhoneSet.build()))
    changed = ds.coarse_align()
    assert changed == 1
    assert all(d > 0 for d in ds.utterances[0].durations)


def test_build_mel2note_length_matches_durations():
    ds = VoicebankDataset("v")
    utt = Utterance(
        name="u", audio_path="x", phonemes=["zh_a", "zh_o"],
        durations=[0.1, 0.1], note_pitch=[60, 62], note_type=[1, 1],
    )
    m2n = ds.build_mel2note(utt)
    assert len(m2n) == int(round(0.1 * AUDIO.frame_rate)) * 2
    assert set(m2n) == {0, 1}


def test_utterance_row_roundtrip():
    u = Utterance(
        name="u", audio_path="x", phonemes=["zh_a"], durations=[0.2],
        note_pitch=[60], note_type=[1], f0=[220.0], language="zh", speaker="s",
    )
    row = u.to_row() | {"audio_path": u.audio_path}
    back = Utterance.from_row(row)
    assert back.phonemes == u.phonemes
    assert back.durations == pytest.approx(u.durations)
    assert back.f0 == pytest.approx(u.f0)


def test_stats_reports_counts(wav, tmp_path):
    ds = VoicebankDataset("v", root=tmp_path / "ds")
    ds.add_file(wav, "好", frontend=PhonemeFrontend(PhoneSet.build()))
    stats = ds.stats()
    assert stats["utterances"] == 1
    assert stats["phonemes"] > 0
    assert stats["languages"] == ["zh"]


def test_trainer_rejects_empty_dataset(tmp_path, library):
    from ai_singer.training import VoicebankTrainer

    ds = VoicebankDataset("empty", root=tmp_path / "empty")
    with pytest.raises(ValueError):
        VoicebankTrainer(ds, library).train("v", epochs=1, device="cpu")
