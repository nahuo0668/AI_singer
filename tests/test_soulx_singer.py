"""Tests for the top-level model: condition building, inference and checkpointing."""

from __future__ import annotations

import pytest
import torch

from ai_singer.config import PITCH
from ai_singer.models import ScoreInput, SoulXSingerModel


def _tiny_model(tiny_config) -> SoulXSingerModel:
    return SoulXSingerModel(config=tiny_config)


def _score(n_notes: int = 4, frames_per_note: int = 5) -> ScoreInput:
    pitch = [60, 62, 64, 65][:n_notes]
    mel2note = [i for i in range(n_notes) for _ in range(frames_per_note)]
    f0 = []
    for p in pitch:
        f0.extend([440.0 * 2 ** ((p - 69) / 12)] * frames_per_note)
    return ScoreInput(
        phonemes=list(range(n_notes)),
        note_pitch=pitch,
        note_type=[1] * n_notes,
        mel2note=mel2note,
        f0=f0,
    )


def test_condition_is_frame_aligned(tiny_config):
    m = _tiny_model(tiny_config)
    score = _score()
    m2n = torch.tensor(score.mel2note)[None, :]
    cond = m.build_condition(
        torch.tensor(score.phonemes)[None, :],
        torch.tensor(score.note_pitch)[None, :],
        torch.tensor(score.note_type)[None, :],
        m2n,
        f0=torch.tensor(score.f0)[None, :],
    )
    assert cond.shape == (1, len(score.mel2note), tiny_config.text_dim)


def test_condition_clamps_out_of_range_mel2note(tiny_config):
    m = _tiny_model(tiny_config)
    bad = torch.tensor([[0, 1, 99]])
    cond = m.build_condition(
        torch.zeros(1, 2, dtype=torch.long),
        torch.zeros(1, 2, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.long),
        bad,
    )
    assert torch.isfinite(cond).all()


def test_condition_without_f0(tiny_config):
    m = _tiny_model(tiny_config)
    score = _score()
    cond = m.build_condition(
        torch.tensor(score.phonemes)[None, :],
        torch.tensor(score.note_pitch)[None, :],
        torch.tensor(score.note_type)[None, :],
        torch.tensor(score.mel2note)[None, :],
    )
    assert cond.shape[1] == len(score.mel2note)


def test_voice_condition_broadcasts(tiny_config):
    m = _tiny_model(tiny_config)
    score = _score()
    vc = torch.randn(tiny_config.text_dim)
    cond_a = m.build_condition(
        torch.tensor(score.phonemes)[None, :], torch.tensor(score.note_pitch)[None, :],
        torch.tensor(score.note_type)[None, :], torch.tensor(score.mel2note)[None, :],
        voice_condition=vc,
    )
    cond_b = m.build_condition(
        torch.tensor(score.phonemes)[None, :], torch.tensor(score.note_pitch)[None, :],
        torch.tensor(score.note_type)[None, :], torch.tensor(score.mel2note)[None, :],
    )
    assert not torch.allclose(cond_a, cond_b)


def test_infer_returns_finite_waveform(tiny_config):
    m = _tiny_model(tiny_config)
    score = _score()
    audio = m.infer(score, n_steps=2, cfg=0.0, device="cpu")
    assert audio.dim() == 1, "infer returns a mono waveform"
    assert torch.isfinite(audio).all()


def test_infer_with_prompt_mel(tiny_config):
    import numpy as np

    m = _tiny_model(tiny_config)
    score = _score()
    score.prompt_mel = np.zeros((tiny_config.mel_dim, 3), dtype=np.float32)
    score.prompt_len = 3
    audio = m.infer(score, n_steps=2, cfg=0.0, device="cpu")
    assert torch.isfinite(audio).all()


def test_infer_rejects_unknown_control(tiny_config):
    m = _tiny_model(tiny_config)
    with pytest.raises(ValueError):
        m.infer(_score(), control="nope", n_steps=1, device="cpu")


def test_infer_rejects_empty_score(tiny_config):
    m = _tiny_model(tiny_config)
    empty = ScoreInput(phonemes=[], note_pitch=[], note_type=[], mel2note=[])
    with pytest.raises(ValueError):
        m.infer(empty, n_steps=1, device="cpu")


def test_auto_pitch_shift_score_mode():
    pt = torch.tensor([[40.0, 42.0, 0.0]])
    gt = torch.tensor([[30.0, 32.0]])
    assert SoulXSingerModel._auto_pitch_shift(pt, gt, "score") == 10


def test_auto_pitch_shift_is_zero_without_voiced_frames():
    assert SoulXSingerModel._auto_pitch_shift(torch.zeros(1, 3), torch.zeros(1, 3), "melody") == 0


def test_f0_to_coarse_is_static_and_handles_unvoiced(tiny_config):
    out = SoulXSingerModel.f0_to_coarse(torch.tensor([[0.0, 220.0]]))
    assert out[0, 0] == 0
    assert 0 < out[0, 1] < PITCH.f0_bin


def test_state_dict_uses_release_parameter_names(tiny_config):
    """The checkpoint layout is a contract: these names must not drift."""
    keys = set(_tiny_model(tiny_config).state_dict())
    for expected in [
        "note_text_encoder.weight",
        "note_pitch_encoder.weight",
        "note_type_encoder.weight",
        "f0_encoder.weight",
        "preflow.0.dwconv.weight",
        "preflow.0.grn.gamma",
        "cfm_decoder.model.cond_emb.weight",
        "cfm_decoder.model.diff_estimator.layers.0.self_attn.q_proj.weight",
        "cfm_decoder.model.diff_estimator.layers.0.mlp.gate_proj.weight",
        "cfm_decoder.model.diff_estimator.layers.0.input_layernorm.to_weight.weight",
        "cfm_decoder.model.diff_estimator.norm.to_weight.weight",
        "cfm_decoder.model.diff_estimator.mel_mlp.0.weight",
        "cfm_decoder.model.diff_estimator.diff_step_mlp.2.weight",
        "cfm_decoder.model.diff_estimator.mel_out_mlp.2.weight",
        "vocoder.model.backbone.embed.weight",
        "vocoder.model.backbone.convnext.0.gamma",
        "vocoder.model.head.out.weight",
        "vocoder.model.head.istft.window",
        "mel.model.mel_basis",
        "mel.model.hann_window",
    ]:
        assert expected in keys, expected


def test_mel_module_matches_numpy_frontend(tiny_config):
    import numpy as np

    from ai_singer.audio.processing import mel_spectrogram

    m = _tiny_model(tiny_config)
    rng = np.random.default_rng(0)
    audio = rng.normal(scale=0.1, size=24000).astype(np.float32)
    torch_mel = m.mel(torch.from_numpy(audio)[None, :])[0].numpy()
    np_mel = mel_spectrogram(audio)
    n = min(torch_mel.shape[1], np_mel.shape[1])
    # same filterbank, different FFT/float paths: agree to well within one dB
    assert np.allclose(torch_mel[:, :n], np_mel[:, :n], atol=2e-2)
