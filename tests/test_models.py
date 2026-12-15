"""Tests for the model modules: shapes, flow matching and checkpoint layout."""

from __future__ import annotations

import math

import pytest
import torch

from ai_singer.models.modules.content_encoder import (
    ConvNeXtV2Block,
    build_pitch_template,
    f0_to_coarse,
)
from ai_singer.models.modules.flow_matching import (
    AdaptiveRMSNorm,
    FlowMatchingTransformer,
    LlamaBlock,
    RotaryEmbedding,
    _sinusoidal,
)
from ai_singer.models.modules.vocoder import ISTFTHead, VocosVocoder

MEL, T = 128, 16


# ------------------------------------------------------------------ building blocks
def test_convnext_block_preserves_shape():
    block = ConvNeXtV2Block(32, 64)
    x = torch.randn(2, 10, 32)
    assert block(x).shape == x.shape


def test_adaptive_norm_scales_by_step_embedding():
    nl = AdaptiveRMSNorm(8)
    x = torch.randn(2, 5, 8) * 10
    step = torch.randn(2, 8)
    out = nl(x, step)
    assert out.shape == x.shape
    # the normalisation stage is scale invariant for a fixed step embedding
    assert torch.allclose(nl(x, step), nl(x * 3, step), atol=1e-4)

def test_rope_rotates_without_changing_norm():
    rope = RotaryEmbedding(head_dim=8)
    x = torch.randn(2, 2, 6, 8)
    out = rope(x)
    assert out.shape == x.shape
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    # different positions must rotate differently
    assert not torch.allclose(out[:, :, 0], out[:, :, 1])


def test_sinusoidal_embedding_is_bounded_and_distinct():
    emb = _sinusoidal(torch.tensor([0.0, 0.5, 1.0]), 16)
    assert emb.shape == (3, 16)
    assert emb.abs().max() <= 1.0
    assert not torch.allclose(emb[0], emb[1])


def test_llama_block_shapes_and_no_bias():
    block = LlamaBlock(32, 4, mlp_ratio=2)
    x = torch.randn(2, 7, 32)
    step = torch.randn(2, 32)
    assert block(x, step).shape == x.shape
    names = dict(block.named_parameters())
    assert not any(n.endswith("_proj.bias") for n in names), "attention must be bias-free"
    assert names["mlp.gate_proj.weight"].shape == (64, 32)


def test_f0_to_coarse_matches_numpy_path():
    from ai_singer.audio.processing import f0_to_coarse as np_version

    f0 = torch.tensor([[0.0, 220.0, 440.0, 880.0]])
    torch_out = f0_to_coarse(f0)[0].numpy()
    np_out = np_version(f0[0].numpy())
    assert (torch_out == np_out).all()


def test_pitch_template_is_sparse_and_aligned():
    f0 = torch.full((1, 50), 100.0)  # 100 Hz -> a pulse every 240 samples
    pulse = build_pitch_template(f0)
    n = 50 * 480
    assert pulse.shape == (1, n)
    # every impulse is a rising edge of the accumulated phase, so the number of
    # non-zero samples must match the expected number of periods
    # the 3-tap average spreads each impulse over 3 samples
    expected = 3 * n / 240
    assert abs(int((pulse[0] > 0).sum()) - expected) < 5


def test_pitch_template_of_unvoiced_is_silent():
    pulse = build_pitch_template(torch.zeros(1, 10))
    assert pulse.abs().max() == 0


# ------------------------------------------------------------------ flow matching
def _small_fmt() -> FlowMatchingTransformer:
    return FlowMatchingTransformer(
        mel_dim=MEL, hidden_size=32, num_layers=1, num_heads=4,
        mlp_ratio=2, cond_codebook_size=16,
    )


def test_compute_loss_is_finite_and_differentiable():
    fmt = _small_fmt()
    mel = torch.randn(2, T, MEL)
    cond = torch.randn(2, T, 16)
    out = fmt.compute_loss(mel, cond)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    grads = [p.grad for p in fmt.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_forward_diffusion_leaves_prompt_unnoised():
    fmt = _small_fmt()
    x = torch.randn(2, T, MEL)
    t = torch.full((2,), 0.7)
    prompt_len = torch.tensor([4, 6])
    xt, z, mask, pl = fmt.forward_diffusion(x, t, prompt_len)
    for b in range(2):
        assert torch.allclose(xt[b, : pl[b]], x[b, : pl[b]]), "prompt frames must stay clean"
        assert not torch.allclose(xt[b, pl[b]:], x[b, pl[b]:])
    assert mask.shape == (2, T, 1)


def test_forward_diffusion_fully_noised_at_t1():
    fmt = _small_fmt()
    x = torch.randn(1, T, MEL)
    t = torch.ones(1)
    xt, z, mask, _ = fmt.forward_diffusion(x, t, torch.tensor([0]))
    # at t=1 the flow lands on z, not on x: x_t = (1-(1-sigma))z + x -> sigma*z + x
    assert torch.allclose(xt, fmt.sigma * z + x, atol=1e-5)


def test_reverse_diffusion_shape_and_finite():
    fmt = _small_fmt()
    prompt = torch.randn(1, 5, MEL)
    cond = torch.randn(1, T, 16)
    out = fmt.reverse_diffusion(cond, prompt, n_timesteps=2, cfg=0.0)
    assert out.shape == (1, T - 5, MEL)
    assert torch.isfinite(out).all()


def test_reverse_diffusion_with_cfg():
    fmt = _small_fmt()
    prompt = torch.randn(1, 5, MEL)
    cond = torch.randn(1, T, 16)
    out = fmt.reverse_diffusion(cond, prompt, n_timesteps=2, cfg=3.0)
    assert out.shape == (1, T - 5, MEL)
    assert torch.isfinite(out).all()


def test_reverse_diffusion_rejects_short_condition():
    fmt = _small_fmt()
    with pytest.raises(ValueError):
        fmt.reverse_diffusion(torch.randn(1, 4, 16), torch.randn(1, 5, MEL), n_timesteps=1)


# ------------------------------------------------------------------ vocoder
def test_vocos_vocoder_output_length():
    voc = VocosVocoder(input_dim=MEL, dim=32, num_layers=2, hidden_dim=64)
    mel = torch.randn(1, MEL, 10)
    wav = voc(mel)
    assert wav.shape[0] == 1 and wav.shape[1] == 1
    assert wav.shape[-1] == pytest.approx(10 * 480, rel=0.05)
    assert torch.isfinite(wav).all()


def test_istft_head_has_expected_projection():
    head = ISTFTHead(32)
    assert head.out.out_features == head.n_fft + 2
    assert head.out.in_features == 32


def test_vocoder_null_backend_is_silent():
    from ai_singer.models.modules.vocoder import Vocoder

    voc = Vocoder(backend="null")
    wav = voc(torch.randn(1, MEL, 5))
    assert wav.shape == (1, 1, 5 * 480)
    assert wav.abs().max() == 0
