"""Compare full tuning, LoRA and two RBF budgets on one frozen base and corpus."""

import argparse
import json
from pathlib import Path

from . import WORKSPACE
from .train import load_base, make_parser, run_training, sha256, write_json


def budget_matched_rank(model, targets, lora_rank=8):
    shapes = []
    for layer in model.layers:
        for name in (("q_proj", "k_proj", "v_proj", "output_proj") if targets == "all" else ("q_proj", "k_proj", "v_proj")):
            shapes.append(getattr(layer.attn, name).weight.shape)
        if targets == "all":
            shapes.extend(getattr(layer.ffn, name).weight.shape for name in ("w1", "w2", "w3") if hasattr(layer.ffn, name))
    if targets == "all":
        shapes.append(model.lm_head.weight.shape)
    dimensions = sum(sum(shape) for shape in shapes)
    # Two factor generators per target, two groups, fifteen RBFs plus SiLU.
    parameters_per_rank = len(shapes) * 2 * 2 * 16
    return max(1, round((lora_rank * dimensions - dimensions) / parameters_per_rank))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(WORKSPACE / "fine-tuning-runs/ai-english-v1"))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--targets", choices=("qkv", "all"), default="qkv")
    parser.add_argument("--corpus", default=str(WORKSPACE / "custom-data/ai-english"))
    defaults = make_parser()
    parser.add_argument("--base", type=Path, default=defaults.get_default("base"))
    parser.add_argument("--tokenizer", type=Path, default=defaults.get_default("tokenizer"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--full-lr", type=float)
    parser.add_argument("--adapter-lr", type=float)
    parser.add_argument("--deployment-checkpoint", choices=("checkpoint.pt", "last-merged.pt"), default="checkpoint.pt")
    parser.add_argument("--resume-suite", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.resume_suite:
        parser.error("Use a fresh comparison directory")
    output.mkdir(parents=True, exist_ok=True)
    base, _, _ = load_base(args.base, args.tokenizer)
    matched_rank = budget_matched_rank(base, args.targets)
    del base
    plan = [("full", "full", 8), ("lora-r8", "lora", 8),
            ("genlora-r8", "genlora", 8), (f"genlora-r{matched_rank}", "genlora", matched_rank)]
    suite_plan = {
        "steps": args.steps, "seed": args.seed, "targets": args.targets, "corpus": args.corpus,
        "base": str(args.base.resolve()), "base_sha256": sha256(args.base), "tokenizer": str(args.tokenizer.resolve()),
        "threads": args.threads, "full_lr": args.full_lr, "adapter_lr": args.adapter_lr,
        "data_sha256": {split: sha256(Path(args.corpus) / "exports" / f"{split}.jsonl") for split in ("train", "valid")},
        "deployment_checkpoint": args.deployment_checkpoint,
        "arms": [{"name": name, "method": method, "rank": rank} for name, method, rank in plan],
        "selection": "Validation minimum and fixed-budget final both saved; deployment file fixed before test evaluation",
    }
    if args.resume_suite:
        if json.loads((output / "plan.json").read_text(encoding="utf-8")) != suite_plan:
            parser.error("Resuming the suite requires the original plan")
    else:
        write_json(output / "plan.json", suite_plan)
    results = {}
    for name, method, rank in plan:
        for split, expected_hash in suite_plan["data_sha256"].items():
            if sha256(Path(args.corpus) / "exports" / f"{split}.jsonl") != expected_hash:
                raise ValueError("AI examples changed during the comparison")
        print(f"Starting {name}", flush=True)
        command = [
            "--output", str(output / name), "--method", method, "--rank", str(rank),
            "--steps", str(args.steps), "--seed", str(args.seed),
            "--targets", args.targets, "--corpus", args.corpus,
            "--base", str(args.base), "--tokenizer", str(args.tokenizer), "--threads", str(args.threads),
        ]
        lr = args.full_lr if method == "full" else args.adapter_lr
        if lr is not None:
            command.extend(["--lr", str(lr)])
        summary_file = output / name / "summary.json"
        if args.resume_suite and summary_file.exists():
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            if sha256(output / name / "last-merged.pt") != summary["final_checkpoint_sha256"]:
                raise ValueError("Completed model checkpoint changed")
            results[name] = summary
        else:
            resume_file = output / name / "resume.pt"
            if args.resume_suite and resume_file.exists():
                command.extend(["--resume", str(resume_file)])
            results[name] = run_training(make_parser().parse_args(command))
        write_json(output / "summaries.json", results)


if __name__ == "__main__":
    main()
