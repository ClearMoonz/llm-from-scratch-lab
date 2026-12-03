"""Run learning-rate, batch-size and architectural comparisons on fixed data."""

import argparse
import json
from pathlib import Path

from .training import ModelConfig, TrainConfig, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--variants", nargs="+", default=["baseline", "no_norm", "post_norm", "nope", "silu"])
    args = parser.parse_args()
    base = json.loads(Path(args.config).read_text())
    results = {}
    for variant in args.variants:
        config = json.loads(json.dumps(base))
        model, training = config["model"], config["train"]
        if variant == "no_norm":
            model["norm"] = "none"
        elif variant == "post_norm":
            model["norm"] = "post"
        elif variant == "nope":
            model["use_rope"] = False
        elif variant == "silu":
            model["ffn_type"] = "silu"
            model["d_ff"] = 4 * model["d_model"]
        elif variant in ("lr_low", "lr_high"):
            factor = 0.5 if variant == "lr_low" else 2
            training["learning_rate"] *= factor
            training["min_learning_rate"] *= factor
        elif variant in ("batch_small", "batch_large"):
            old_batch = training["batch_size"]
            new_batch = old_batch // 2 if variant == "batch_small" else old_batch * 2
            if not new_batch:
                raise ValueError("Batch size cannot be smaller than one")
            token_budget = training["steps"] * old_batch
            if token_budget % new_batch:
                raise ValueError("Choose batch sizes that preserve the exact token budget")
            ratio = old_batch / new_batch
            training["batch_size"] = new_batch
            training["steps"] = token_budget // new_batch
            training["warmup_steps"] = int(training["warmup_steps"] * ratio)
        elif variant != "baseline":
            raise ValueError(f"Unknown variant: {variant}")
        results[variant] = train(args.data, Path(args.output) / variant, ModelConfig(**model), TrainConfig(**training))
        Path(args.output, "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
