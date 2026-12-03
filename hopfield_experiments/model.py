"""Paper Eq. (10) adapted to the existing pre-RMSNorm causal decoder.

beta is the paper's alpha-prime. The weighted shortcut is INSIDE the attention
module; the original TransformerBlock residual and FFN are retained. H1=S1 is
an explicit project initialization convention, not an additional learned state.
"""

import math

import torch
from cs336_basics.model import TransformerLM


def accumulate_scores(scores, previous, beta):
    if not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError("beta must be between zero and one")
    if previous is None or beta == 0:
        return scores
    if previous.shape != scores.shape:
        raise ValueError("Cross-layer score state must have the same batch/head/token shape")
    return beta * previous + (1 - beta) * scores


def attention_weights(scores, mask):
    # -inf is introduced only for normalization, never stored in the EMA.
    masked = scores.masked_fill(~mask, float("-inf")) if mask is not None else scores
    maximum = masked.amax(-1, keepdim=True)
    maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    weights = (masked - maximum).exp()
    return weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)


def hopfield_attention(module, x, previous=None, alpha=0.5, beta=0.5, causal=True):
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be between zero and one")
    seq = x.shape[-2]

    def split(projection):
        return projection(x).reshape(*x.shape[:-1], module.num_heads, module.d_k).transpose(-3, -2)

    q, k, v = split(module.q_proj), split(module.k_proj), split(module.v_proj)
    if module.rope is not None:
        positions = torch.arange(seq, device=x.device)
        q, k = module.rope(q, positions), module.rope(k, positions)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(module.d_k)
    state = accumulate_scores(scores, previous, beta)
    mask = torch.ones(seq, seq, dtype=torch.bool, device=x.device).tril() if causal else None
    attended = attention_weights(state, mask) @ v
    projected = module.output_proj(attended.transpose(-3, -2).contiguous().reshape(*x.shape))
    output = projected if alpha == 0 else alpha * x + (1 - alpha) * projected
    return output, state


class HopfieldTransformerLM(TransformerLM):
    def __init__(self, *args, attention_type="standard", alpha=0.0, beta=0.0, **kwargs):
        if attention_type not in ("standard", "hopfield"):
            raise ValueError("Unknown attention type")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (alpha, beta)):
            raise ValueError("alpha/beta must be in [0,1]")
        if attention_type == "standard" and (alpha != 0 or beta != 0):
            raise ValueError("Standard attention has alpha=beta=0")
        super().__init__(*args, **kwargs)
        if attention_type == "hopfield" and self.norm != "pre":
            raise ValueError("This course adaptation explicitly supports pre-RMSNorm blocks")
        self.attention_type, self.alpha, self.beta = attention_type, alpha, beta

    def forward(self, token_ids, return_features=False):
        if self.attention_type == "standard" and not return_features:
            return super().forward(token_ids)
        if not 0 < token_ids.shape[-1] <= self.context_length:
            raise ValueError("Sequence length must be between 1 and context_length")
        x = self.token_embeddings(token_ids)
        features = [(0, "embedding", x)] if return_features else None
        state = None  # Per-forward activation; never an attribute, buffer, or batch memory.
        for index, layer in enumerate(self.layers, 1):
            if self.attention_type == "standard":
                x = layer(x)
            else:
                out, state = hopfield_attention(layer.attn, layer.ln1(x), state, self.alpha, self.beta)
                x = x + out
                x = x + layer.ffn(layer.ln2(x))
            if return_features:
                features.append((index, "block_output", x))
        logits = self.lm_head(self.ln_final(x) if self.norm != "none" else x)
        return (logits, features) if return_features else logits
