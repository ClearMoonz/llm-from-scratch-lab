"""Merge per-sequence diagnostics without mixing independent texts."""

import torch
from torch.nn import functional as F

from ..diagnostics import probe_model

METRICS = ("effective_rank", "stable_rank", "relative_centered_residual", "zero_token_fraction",
           "cosine_mean", "cosine_p99", "cosine_above_099")


def merge_probes(groups):
    result = []
    for layer in range(len(groups[0])):
        first = groups[0][layer]
        records = [record for group in groups for record in group[layer]["per_sequence"]]
        metrics = {}
        for key in METRICS:
            values = [r[key] for r in records if r[key] is not None]
            metrics[key] = sum(values) / len(values) if values else None
        result.append({"layer": first["layer"], "stage": first["stage"], **metrics,
                       "sequences": len(records), "tokens": sum(r["tokens"] for r in records),
                       "cosine_pairs": sum(r["cosine_pairs"] for r in records), "per_sequence": records,
                       "cosine_histogram_counts": [sum(r["cosine_histogram_counts"][i] for r in records) for i in range(40)],
                       "cosine_histogram_range": [-1, 1], "svd_relative_cutoff": 1e-12})
    return result


def batched_probe(model, tokens, eos_id):
    return merge_probes([probe_model(model, chunk, eos_id) for chunk in tokens.split(4)])


@torch.no_grad()
def ai_diagnostics(model, sequences, eos_id):
    previous = model.training
    model.eval()
    try:
        groups, loss, count = [], 0.0, 0
        for sequence in sequences:
            tokens = torch.tensor(sequence, dtype=torch.long).unsqueeze(0)
            groups.append(probe_model(model, tokens[:, :-1], eos_id))
            value = F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten(), reduction="sum")
            loss += float(value)
            count += tokens.numel() - 1
        return {"full_sequence_cross_entropy": loss / count, "predicted_tokens": count,
                "examples": len(sequences), "features": merge_probes(groups)}
    finally:
        model.train(previous)
