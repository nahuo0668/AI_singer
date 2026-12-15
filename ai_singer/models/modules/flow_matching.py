"""Conditional flow-matching decoder (DiT).

Flow formulation:

    x_t = (1 - (1 - sigma) * t) * z + t * x0     for target frames
    x_t = x0                                    for prompt frames

where ``x0`` is the ground-truth mel, ``z ~ N(0, I)`` and ``t`` is sampled from a
cosine-warped uniform distribution.  The network predicts the *velocity*; the
loss is therefore ``|v_pred - z|`` on the noised frames only.  Inference
integrates from t=0 to t=1 with Euler steps, applying classifier-free guidance
at every step.

Prompt frames are passed unnoised: this is in-context timbre conditioning, and
it is what makes zero-shot cloning possible without an extra speaker encoder.

Parameter layout notes (they matter for loading the released weights):

* attention and the in-block MLP are bias-free,
* normalisation is a non-affine LayerNorm followed by a learned linear map
  stored as ``to_weight``,
* the diffusion step and the condition enter through their own MLPs.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import MODEL


class AdaptiveRMSNorm(nn.Module):
    """RMS-normalise, then scale by a vector predicted from the diffusion step.

    Stored as ``<name>.to_weight.{weight,bias}`` in the released checkpoint: the
    normalisation itself has no affine parameters, and the expressive part is a
    linear map from the step embedding to a per-channel scale.  This is the
    adaptive normalisation the decoder weights were trained with -- feeding the
    hidden state through it instead silently loses the step conditioning.
    """

    def __init__(self, dim: int, dim_cond: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.to_weight = nn.Linear(dim_cond or dim, dim)
        nn.init.zeros_(self.to_weight.weight)
        nn.init.ones_(self.to_weight.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        var = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        weight = self.to_weight(cond)
        if weight.dim() == 2:
            weight = weight.unsqueeze(1)
        return (weight * x).to(dtype)


class LlamaBlock(nn.Module):
    """Pre-norm transformer block with a SwiGLU MLP (LLaMA style)."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: int = 4, rope: "RotaryEmbedding | None" = None):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        if self.head_dim * num_heads != hidden_size:
            raise ValueError("hidden_size must be divisible by num_heads")

        self.input_layernorm = AdaptiveRMSNorm(hidden_size)
        self.self_attn = _Attention(hidden_size, num_heads, self.head_dim, rope=rope)

        self.post_attention_layernorm = AdaptiveRMSNorm(hidden_size)
        self.mlp = _SwiGLU(hidden_size, hidden_size * mlp_ratio)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.input_layernorm(x, cond)
        x = x + self.self_attn(h, mask, position_ids)
        h = self.post_attention_layernorm(x, cond)
        return x + self.mlp(h)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding (RoPE), as inherited from the LLaMA decoder."""

    def __init__(self, head_dim: int, max_len: int = 4096, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)
        self.max_len = max_len

    def forward(self, x: torch.Tensor, position_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Rotate ``x`` of shape ``(B, H, T, D)`` in place-free fashion."""
        t = x.shape[-2]
        pos = (
            position_ids.reshape(-1, t)
            if position_ids is not None
            else torch.arange(t, device=x.device, dtype=torch.float32)[None, :]
        )
        freqs = pos.float()[:, :, None] * self.inv_freq[None, None, :].to(x.device)
        emb = torch.cat([freqs, freqs], dim=-1)  # (B, T, D)
        cos, sin = emb.cos()[:, None, :, :], emb.sin()[:, None, :, :]
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        rotated = torch.cat([-x2, x1], dim=-1)
        return x * cos + rotated * sin


class _Attention(nn.Module):
    """Multi-head self-attention without bias terms."""

    def __init__(self, hidden_size: int, num_heads: int, head_dim: int, rope: "RotaryEmbedding | None" = None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rope = rope
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, n, _ = x.shape
        shape = (b, n, self.num_heads, self.head_dim)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        if self.rope is not None:
            q = self.rope(q, position_ids)
            k = self.rope(k, position_ids)
        attn_mask = None
        if mask is not None:
            keep = mask[:, None, None, :].bool()
            attn_mask = keep & keep.transpose(-1, -2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, n, -1)
        return self.o_proj(out)


class _SwiGLU(nn.Module):
    """Gated linear unit: ``down(silu(gate(x)) * up(x))``, bias-free."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _mlp(dim_in: int, dim_hidden: int, dim_out: int) -> nn.Sequential:
    """Two-layer SiLU MLP (with biases), as used for the entry/exit projections."""
    return nn.Sequential(
        nn.Linear(dim_in, dim_hidden),
        nn.SiLU(),
        nn.Linear(dim_hidden, dim_out),
    )


class DiffLlama(nn.Module):
    """DiT stack with separate entry paths for mel, condition and diffusion step."""

    def __init__(
        self,
        mel_dim: int = 128,
        hidden_size: int = 1024,
        num_layers: int = 22,
        num_heads: int = 16,
        mlp_ratio: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        hidden = hidden_size * mlp_ratio

        self.mel_mlp = _mlp(mel_dim, hidden, hidden_size)
        self.cond_mlp = _mlp(hidden_size, hidden, hidden_size)
        self.diff_step_mlp = _mlp(hidden_size, hidden, hidden_size)
        self.rope = RotaryEmbedding(hidden_size // num_heads)

        self.layers = nn.ModuleList(
            [LlamaBlock(hidden_size, num_heads, mlp_ratio, rope=self.rope) for _ in range(num_layers)]
        )
        self.norm = AdaptiveRMSNorm(hidden_size)
        self.mel_out_mlp = _mlp(hidden_size, hidden, mel_dim)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``x`` is ``(B, T, mel_dim)``, ``t`` is ``(B,)``, ``cond`` is ``(B, T, hidden)``."""
        step = self.diff_step_mlp(_sinusoidal(t, self.hidden_size))
        # the step embedding only drives the adaptive normalisation; it is not
        # added to the hidden state (matching the released decoder).
        h = self.mel_mlp(x) + self.cond_mlp(cond)
        for block in self.layers:
            h = block(h, step, mask, position_ids)
        return self.mel_out_mlp(self.norm(h, step))


def _sinusoidal(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Standard transformer time embedding for a batch of scalar steps."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class FlowMatchingTransformer(nn.Module):
    """Training loss and reverse diffusion on top of :class:`DiffLlama`."""

    def __init__(
        self,
        mel_dim: int = 128,
        hidden_size: int = 1024,
        num_layers: int = 22,
        num_heads: int = 16,
        mlp_ratio: int = 4,
        cfg_drop_prob: float = 0.2,
        cond_codebook_size: int = 512,
        sigma: float = 1e-5,
        time_scheduler: str = "cos",
    ):
        super().__init__()
        self.mel_dim = mel_dim
        self.hidden_size = hidden_size
        self.cfg_drop_prob = cfg_drop_prob
        self.sigma = sigma
        self.time_scheduler = time_scheduler
        self.cond_emb = nn.Linear(cond_codebook_size, hidden_size)
        self.diff_estimator = DiffLlama(
            mel_dim=mel_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    # -- condition ----------------------------------------------------------
    def embed_condition(self, condition: torch.Tensor, target_len: int) -> torch.Tensor:
        cond = self.cond_emb(condition)
        if cond.shape[1] < target_len:
            cond = F.pad(cond, (0, 0, 0, target_len - cond.shape[1]), mode="replicate")
        return cond[:, :target_len, :]

    # -- training -----------------------------------------------------------
    def forward_diffusion(
        self, x: torch.Tensor, t: torch.Tensor, prompt_len: Optional[torch.Tensor] = None
    ):
        """Noisify target frames while leaving prompt frames untouched."""
        z = torch.randn_like(x)
        b, n, _ = x.shape
        if prompt_len is None:
            if torch.rand(1).item() < self.cfg_drop_prob:
                prompt_len = torch.zeros(b, device=x.device, dtype=torch.long)
            else:
                lo = min(n // 4, 5)
                hi = max(lo + 1, int(n * 0.4))
                prompt_len = torch.randint(lo, hi, (b,), device=x.device)
        idx = torch.arange(n, device=x.device)[None, :]
        is_prompt = idx < prompt_len[:, None]
        mask = (~is_prompt).float().unsqueeze(-1)

        tt = t.unsqueeze(-1).unsqueeze(-1)
        xt = ((1 - (1 - self.sigma) * tt) * z + tt * x) * mask + x * (1 - mask)
        return xt, z, mask, prompt_len

    def compute_loss(
        self,
        mel: torch.Tensor,
        condition: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        prompt_len: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        b, n, _ = mel.shape
        t = torch.rand(b, device=mel.device)
        t = torch.clamp(t, 1e-5, 1.0)
        if self.time_scheduler == "cos":
            t = 1 - torch.cos(t * math.pi * 0.5)

        xt, z, flow_mask, pl = self.forward_diffusion(mel, t, prompt_len)
        cond = self.embed_condition(condition, n)
        # unconditional dropout for CFG
        drop = (pl <= 0).float().unsqueeze(-1).unsqueeze(-1)
        cond = cond * (1 - drop)

        out = self.diff_estimator(xt, t, cond, mask)
        final_mask = flow_mask
        if mask is not None:
            final_mask = final_mask * mask.unsqueeze(-1)
        loss = F.l1_loss(out, z, reduction="none") * final_mask
        loss = loss.sum() / final_mask.sum().clamp(min=1)
        return {"loss": loss, "flow_pred": out, "flow_gt": z, "mask": final_mask}

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def reverse_diffusion(
        self,
        condition: torch.Tensor,
        prompt: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        n_timesteps: int = 32,
        cfg: float = 3.0,
        rescale_cfg: float = 0.75,
    ) -> torch.Tensor:
        """Generate target mel frames given a mel prompt and a condition."""
        prompt_len = prompt.shape[1]
        target_len = condition.shape[1] - prompt_len
        if target_len <= 0:
            raise ValueError("condition must be longer than the mel prompt")

        device = condition.device
        dtype = condition.dtype
        if mask is None:
            mask = torch.ones(condition.shape[0], target_len, device=device)
        xt_mask = torch.cat(
            [torch.ones(condition.shape[0], prompt_len, device=device), mask], dim=1
        )
        xt = torch.randn(condition.shape[0], target_len, self.mel_dim, device=device, dtype=dtype)
        h = 1.0 / n_timesteps
        cond = self.embed_condition(condition, condition.shape[1])

        for i in range(n_timesteps):
            x_in = torch.cat([prompt, xt], dim=1)
            t = torch.full((xt.shape[0],), (i + 0.5) * h, device=device, dtype=dtype)
            pos = torch.arange(x_in.shape[1], device=device)[None, :]
            pred = self.diff_estimator(x_in, t, cond, xt_mask, position_ids=pos)[:, prompt_len:, :]
            if cfg > 0:
                pos_u = torch.arange(xt.shape[1], device=device)[None, :]
                uncond = self.diff_estimator(
                    xt, t, torch.zeros_like(cond[:, : xt.shape[1], :]), mask, position_ids=pos_u
                )
                guided = pred + cfg * (pred - uncond)
                std = pred.std().clamp(min=1e-6)
                rescaled = guided * (std / guided.std().clamp(min=1e-6))
                pred = rescale_cfg * rescaled + (1 - rescale_cfg) * guided
            xt = xt + pred * h
        return xt


class CFMDecoder(nn.Module):
    """Thin adapter used by the top-level model."""

    def __init__(self, config=None):
        super().__init__()
        cfg = config or MODEL
        get = lambda k, default: getattr(cfg, k, default)
        self.model = FlowMatchingTransformer(
            mel_dim=get("mel_dim", 128),
            hidden_size=get("hidden_size", 1024),
            num_layers=get("num_layers", 22),
            num_heads=get("num_heads", 16),
            mlp_ratio=get("mlp_ratio", 4),
            cfg_drop_prob=get("cfg_drop_prob", 0.2),
            cond_codebook_size=get("cond_codebook_size", 512),
            sigma=get("sigma", 1e-5),
            time_scheduler=get("time_scheduler", "cos"),
        )

    def forward(self, mel, condition, mask=None, prompt_len=None):
        return self.model.compute_loss(mel, condition, mask, prompt_len)

    @torch.no_grad()
    def reverse_diffusion(
        self,
        prompt_mel: torch.Tensor,
        condition: torch.Tensor,
        n_timesteps: int = 32,
        cfg: float = 3.0,
    ) -> torch.Tensor:
        return self.model.reverse_diffusion(condition, prompt_mel, n_timesteps=n_timesteps, cfg=cfg)
