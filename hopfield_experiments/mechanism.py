"""Untrained, attention-only depth diagnostics, separately causal and unmasked."""

import argparse
from pathlib import Path

import torch
from cs336_basics.model import MultiHeadSelfAttention

from .common import digest_file, read_json, write_json
from .diagnostics import feature_statistics
from .model import hopfield_attention

VARIANTS = {"standard": (0.0, 0.0), "ema_only": (0.0, 0.5),
            "skip_only": (0.5, 0.0), "hopfield": (0.5, 0.5)}


@torch.no_grad()
def run_mechanism(output, max_depth=64, seeds=(42, 43, 44), width=32, heads=4, tokens=32, batch=2, resume=False):
    output = Path(output)
    config = {"max_depth": max_depth, "seeds": list(seeds), "width": width, "heads": heads,
              "tokens": tokens, "batch": batch, "dtype": "float64", "rope": False,
              "first_state": "H1=S1", "variants": {n: list(v) for n, v in VARIANTS.items()},
              "outer_residual_ffn_norm": False,
              "scope": "random initialization mechanism probe, not trained LM performance or verification of every theorem assumption"}
    if (output / "mechanism.json").exists():
        if not resume:
            raise FileExistsError("Mechanism records are preserved")
        summary = read_json(output / "mechanism-summary.json")
        saved = read_json(output / "mechanism.json")
        if saved["config"] != config or digest_file(output / "mechanism.json") != summary["sha256"]:
            raise ValueError("Mechanism result changed")
        return saved
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    records = []
    for seed in seeds:
        torch.manual_seed(seed)
        layers = [MultiHeadSelfAttention(width, heads, tokens, use_rope=False, dtype=torch.float64)
                  for _ in range(max_depth)]
        initial = torch.randn(batch, tokens, width, dtype=torch.float64)
        for causal in (False, True):
            for name, (alpha, beta) in VARIANTS.items():
                x, state = initial.clone(), None
                records.append({"seed": seed, "causal": causal, "variant": name, "layer": 0,
                                **feature_statistics(x)})
                for depth, layer in enumerate(layers, 1):
                    x, state = hopfield_attention(layer, x, state, alpha, beta, causal=causal)
                    records.append({"seed": seed, "causal": causal, "variant": name, "layer": depth,
                                    **feature_statistics(x)})
                print({"mechanism_completed": name, "seed": seed, "causal": causal, "depth": max_depth}, flush=True)
    result = {"config": config, "records": records}
    write_json(output / "mechanism.json", result)
    write_json(output / "mechanism-summary.json", {"sha256": digest_file(output / "mechanism.json"), "records": len(records)})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_mechanism(args.output, resume=args.resume)
