"""Numerically stable primitives implemented with tensor operations."""

import torch


def silu(x):
    return x * torch.sigmoid(x)


def softmax(x, dim=-1):
    shifted = x - x.amax(dim=dim, keepdim=True)
    weights = shifted.exp()
    return weights / weights.sum(dim=dim, keepdim=True)


def cross_entropy(logits, targets):
    logits = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    selected = shifted.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    return (shifted.exp().sum(dim=-1).log() - selected).mean()


@torch.no_grad()
def gradient_clipping(parameters, max_l2_norm):
    if max_l2_norm < 0:
        raise ValueError("max_l2_norm must be nonnegative")
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        return
    norm = torch.stack([g.float().square().sum().to(gradients[0].device) for g in gradients]).sum().sqrt()
    scale = (max_l2_norm / (norm + 1e-6)).clamp(max=1.0)
    for grad in gradients:
        grad.mul_(scale.to(grad.device))
