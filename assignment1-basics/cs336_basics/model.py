"""Decoder-only Transformer, using custom layers rather than torch.nn layers."""

import math

import torch
from torch import nn

from .nn_utils import silu


class _Identity(nn.Module):
    def forward(self, x):
        return x


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x):
        return x @ self.weight.T


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, std=1, a=-3, b=3)

    def forward(self, token_ids):
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x):
        original_dtype = x.dtype
        working = x.float()
        normalized = working * torch.rsqrt(working.square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight).to(original_dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)

    def forward(self, x):
        return self.w2(silu(self.w1(x)) * self.w3(x))


class SiLUFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)

    def forward(self, x):
        return self.w2(silu(self.w1(x)))


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None):
        super().__init__()
        if d_k % 2 or theta <= 0:
            raise ValueError("RoPE requires an even head dimension and positive theta")
        frequencies = theta ** (-torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k)
        angles = torch.arange(max_seq_len, device=device)[:, None] * frequencies[None, :]
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, token_positions):
        cos, sin = self.cos[token_positions], self.sin[token_positions]
        while cos.ndim < x.ndim:
            cos, sin = cos.unsqueeze(-3), sin.unsqueeze(-3)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2).to(x.dtype)


def scaled_dot_product_attention(Q, K, V, mask=None):
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(Q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    # An entirely masked row has zero attention, rather than NaN.
    row_max = scores.amax(-1, keepdim=True)
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    weights = (scores - row_max).exp()
    denominator = weights.sum(-1, keepdim=True)
    weights = weights / denominator.clamp_min(torch.finfo(weights.dtype).tiny)
    return weights @ V


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=None, theta=10000.0, use_rope=True, device=None, dtype=None):
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.q_proj = Linear(d_model, d_model, device, dtype)
        self.k_proj = Linear(d_model, d_model, device, dtype)
        self.v_proj = Linear(d_model, d_model, device, dtype)
        self.output_proj = Linear(d_model, d_model, device, dtype)
        self.rope = RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device) if use_rope else None

    def forward(self, x, token_positions=None):
        seq = x.shape[-2]

        def split(projection):
            return projection(x).reshape(*x.shape[:-1], self.num_heads, self.d_k).transpose(-3, -2)

        q, k, v = split(self.q_proj), split(self.k_proj), split(self.v_proj)
        if self.rope is not None:
            positions = torch.arange(seq, device=x.device) if token_positions is None else token_positions
            q, k = self.rope(q, positions), self.rope(k, positions)
        mask = torch.ones(seq, seq, device=x.device, dtype=torch.bool).tril()
        attended = scaled_dot_product_attention(q, k, v, mask)
        return self.output_proj(attended.transpose(-3, -2).contiguous().reshape(*x.shape))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model,
        num_heads,
        d_ff,
        max_seq_len,
        theta,
        norm="pre",
        use_rope=True,
        ffn_type="swiglu",
        device=None,
        dtype=None,
    ):
        super().__init__()
        if norm not in ("pre", "post", "none") or ffn_type not in ("swiglu", "silu"):
            raise ValueError("Unsupported normalization or feed-forward type")
        self.norm = norm
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype) if norm != "none" else _Identity()
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype) if norm != "none" else _Identity()
        self.attn = MultiHeadSelfAttention(d_model, num_heads, max_seq_len, theta, use_rope, device, dtype)
        self.ffn = (SwiGLU if ffn_type == "swiglu" else SiLUFeedForward)(d_model, d_ff, device, dtype)

    def forward(self, x):
        if self.norm == "pre":
            x = x + self.attn(self.ln1(x))
            return x + self.ffn(self.ln2(x))
        if self.norm == "post":
            x = self.ln1(x + self.attn(x))
            return self.ln2(x + self.ffn(x))
        x = x + self.attn(x)
        return x + self.ffn(x)


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_length,
        d_model,
        num_layers,
        num_heads,
        d_ff,
        rope_theta=10000.0,
        norm="pre",
        use_rope=True,
        ffn_type="swiglu",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model, num_heads, d_ff, context_length, rope_theta, norm, use_rope, ffn_type, device, dtype
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype) if norm != "none" else _Identity()
        self.lm_head = Linear(d_model, vocab_size, device, dtype)
        self.norm = norm

    def forward(self, token_ids):
        if not 0 < token_ids.shape[-1] <= self.context_length:
            raise ValueError("Sequence length must be between 1 and context_length")
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.ln_final(x) if self.norm != "none" else x)
