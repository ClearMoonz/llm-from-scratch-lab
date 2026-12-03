"""Token-feature diagnostics; do not confuse attention-matrix rank with feature rank."""

import math

import torch


def feature_statistics(features, token_mask=None):
    if features.ndim != 3:
        raise ValueError("Expected [batch, tokens, features]")
    x = features.detach().double().cpu()
    mask = (torch.ones(x.shape[:2], dtype=torch.bool) if token_mask is None
            else token_mask.detach().bool().cpu())
    if mask.shape != x.shape[:2]:
        raise ValueError("Token mask shape differs")
    records = []
    for matrix, keep in zip(x, mask, strict=True):
        matrix = matrix[keep]
        if matrix.shape[0] < 2:
            continue
        if not torch.isfinite(matrix).all():
            raise FloatingPointError("Nonfinite token features")
        feature_scale = float(matrix.abs().max())
        # Metrics are scale invariant. Rescale before SVD/norms so tiny toy
        # activations do not underflow into an apparently benign cosine=0.
        if feature_scale > 0:
            matrix = matrix / feature_scale
        singular = torch.linalg.svdvals(matrix)
        energy, largest = float(matrix.square().sum()), float(singular[0])
        if largest == 0:
            effective_rank = stable_rank = relative_residual = 0.0
        else:
            retained = singular[singular > largest * 1e-12]
            probabilities = retained / retained.sum()
            effective_rank = math.exp(float(-(probabilities * probabilities.log()).sum()))
            stable_rank = energy / largest**2
            relative_residual = float((matrix - matrix.mean(0, keepdim=True)).norm() / matrix.norm())
        norms = matrix.norm(dim=-1)
        nonzero = norms > 0
        normalized = matrix[nonzero] / norms[nonzero, None]
        count = len(normalized)
        cosines = (normalized @ normalized.T).clamp(-1, 1)
        pairs = cosines[~torch.eye(count, dtype=torch.bool)]
        row = {"tokens": len(matrix), "effective_rank": effective_rank, "stable_rank": stable_rank,
               "relative_centered_residual": relative_residual,
               "zero_token_fraction": float((~nonzero).double().mean()),
               "cosine_mean": float(pairs.mean()) if pairs.numel() else None,
               "cosine_p99": float(torch.quantile(pairs, 0.99)) if pairs.numel() else None,
               "cosine_above_099": float((pairs >= 0.99).double().mean()) if pairs.numel() else None,
               "cosine_pairs": int(pairs.numel()), "feature_absmax": feature_scale,
               "singular_values_relative_to_feature_absmax": singular.tolist(),
               "cosine_histogram_counts": torch.histc(pairs, bins=40, min=-1, max=1).long().tolist()}
        records.append(row)
    if not records:
        raise ValueError("Need at least two selected tokens in one sequence")
    keys = ("effective_rank", "stable_rank", "relative_centered_residual", "zero_token_fraction",
            "cosine_mean", "cosine_p99", "cosine_above_099")
    result = {}
    for key in keys:
        values = [r[key] for r in records if r[key] is not None]
        result[key] = sum(values) / len(values) if values else None
    return {**result, "sequences": len(records), "tokens": sum(r["tokens"] for r in records),
            "cosine_pairs": sum(r["cosine_pairs"] for r in records), "per_sequence": records,
            "cosine_histogram_counts": [sum(r["cosine_histogram_counts"][i] for r in records) for i in range(40)],
            "cosine_histogram_range": [-1, 1],
            "svd_relative_cutoff": 1e-12}


@torch.no_grad()
def probe_model(model, tokens, eos_id):
    was_training = model.training
    model.eval()
    try:
        _, features = model(tokens, return_features=True)
        mask = tokens != eos_id
        return [{"layer": layer, "stage": stage, **feature_statistics(x, mask)} for layer, stage, x in features]
    finally:
        model.train(was_training)
