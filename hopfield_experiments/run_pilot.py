"""Declare and run four isolated-process, paired arms; preserve existing models."""

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from cs336_basics.tokenizer import Tokenizer

from . import WORKSPACE
from .common import (
    cpu_state,
    digest_file,
    read_json,
    save_torch,
    state_digest,
    verify_files,
    write_json,
)
from .model import HopfieldTransformerLM

CORE_SOURCES = ("__init__.py", "common.py", "model.py", "diagnostics.py", "train.py", "mechanism.py", "run_pilot.py")


def prepare_plan(args):
    torch.set_num_threads(args.threads)
    data = args.data.resolve()
    metadata = read_json(data / "metadata.json")
    for name in ("train.bin", "valid.bin"):
        if digest_file(data / name) != metadata[name.replace(".", "_") + "_sha256"]:
            raise ValueError("Frozen token stream changed")
    for name in ("vocab", "merges"):
        if digest_file(data / f"{name}.json") != metadata[f"{name}_sha256"]:
            raise ValueError("Frozen vocabulary changed")
    if min(args.steps, args.batch_size, args.context, args.eval_batches, args.eval_interval, args.threads) < 1:
        raise ValueError("Pilot budgets must be positive")
    if args.width % 4 or args.width // 4 % 2 or args.lr <= 0:
        raise ValueError("Use an even per-head RoPE dimension and positive LR")
    arrays = {s: np.memmap(data / f"{s}.bin", dtype=metadata["dtype"], mode="r") for s in ("train", "valid")}
    if any(len(v) != metadata[f"{s}_tokens"] or int(v.max()) >= metadata["vocab_size"] for s, v in arrays.items()):
        raise ValueError("Stream length or token range differs")
    count = len(arrays["valid"]) // (args.context + 1)
    required = args.eval_batches * args.batch_size + 4
    if count < required or len(arrays["train"]) <= args.context:
        raise ValueError("Not enough disjoint held-out windows")
    order = torch.randperm(count, generator=torch.Generator().manual_seed(20261027))[:required].tolist()
    starts = [i * (args.context + 1) for i in order]
    tokenizer = Tokenizer.from_files(data / "vocab.json", data / "merges.json", ["<|endoftext|>"])
    sources = {str(Path(__file__).with_name(n).resolve()): digest_file(Path(__file__).with_name(n)) for n in CORE_SOURCES}
    for name in ("model.py", "nn_utils.py"):
        path = WORKSPACE / "assignment1-basics/cs336_basics" / name
        sources[str(path)] = digest_file(path)
    frozen_files = {**sources, **{str(data / name): digest_file(data / name) for name in
                                  ("metadata.json", "train.bin", "valid.bin", "vocab.json", "merges.json")}}
    model = {"vocab_size": metadata["vocab_size"], "context_length": args.context, "d_model": args.width,
             "num_heads": 4, "d_ff": args.width * 3, "rope_theta": 10000.0,
             "norm": "pre", "use_rope": True, "ffn_type": "swiglu"}
    config = {"depths": args.depths, "variants": {"standard": {"attention_type": "standard", "alpha": 0.0, "beta": 0.0},
                                                  "hopfield": {"attention_type": "hopfield", "alpha": 0.5, "beta": 0.5}},
              "model": model, "train": {"steps": args.steps, "batch_size": args.batch_size, "seed": 42,
                                         "data_seed": 314159, "threads": args.threads, "lr": args.lr,
                                         "warmup_steps": min(50, max(1, args.steps // 10)),
                                         "eval_interval": args.eval_interval, "optimizer": "AdamW",
                                         "betas": [0.9, 0.95], "weight_decay": 0.1, "gradient_clip": 1.0},
              "data": {"directory": str(data), "dtype": metadata["dtype"], "train_tokens": len(arrays["train"]),
                       "valid_tokens": len(arrays["valid"]), "vocab_sha256": metadata["vocab_sha256"],
                       "merges_sha256": metadata["merges_sha256"], "eos_id": tokenizer.byte_to_id[b"<|endoftext|>"],
                       "validation_starts": starts[:-4], "probe_starts": starts[-4:],
                       "window_overlap": False, "probe_and_loss_windows_disjoint": True},
              "protocol": {"first_hidden_state": "H1=S1 (project initialization convention)",
                           "weighted_skip": "inside attention after output projection, input is pre-RMSNorm Z; original outer residual/FFN retained",
                           "main_comparison": "fixed-budget last.pt, not minimum-loss checkpoint selection",
                           "independent_test_set": False, "test_set_used": False,
                           "scope": "workflow pilot, one training seed, 500-step target; not formal replication or chat model"},
              "frozen_files": frozen_files,
              "environment": {"python": sys.version, "torch": torch.__version__,
                              "platform": platform.platform(), "device": "cpu"}}
    plan_file = args.output / "plan.json"
    if plan_file.is_file():
        if not args.resume:
            raise FileExistsError("Use a new pilot directory or --resume")
        saved = read_json(plan_file)
        if {k: saved[k] for k in config} != config:
            raise ValueError("Pilot resume requires the identical frozen plan")
        for info in saved["initials"].values():
            if digest_file(args.output / info["file"]) != info["file_sha256"]:
                raise ValueError("Paired initialization changed")
        return saved
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Existing output artifacts are preserved")
    args.output.mkdir(parents=True, exist_ok=True)
    initials = {}
    for depth in args.depths:
        torch.manual_seed(42)
        base = HopfieldTransformerLM(**model, num_layers=depth)
        state = cpu_state(base)
        name = f"initial-depth-{depth}.pt"
        save_torch(args.output / name, {"model": state, "config": {"model": {**model, "num_layers": depth}}, "seed": 42})
        initials[str(depth)] = {"file": name, "file_sha256": digest_file(args.output / name),
                                "tensor_sha256": state_digest(state), "parameters": sum(p.numel() for p in base.parameters())}
    config.update(initials=initials)
    write_json(plan_file, config)
    protected_paths = []
    output_abs = args.output.resolve()
    for directory in (WORKSPACE / "fine-tuning-runs", WORKSPACE / "training-runs", WORKSPACE / "assignment1-basics/runs"):
        for path in directory.rglob("*.pt"):
            if not path.resolve().is_relative_to(output_abs):
                protected_paths.append(path)
    write_json(args.output / "protected-files.json", {str(p.resolve()): digest_file(p) for p in protected_paths})
    return config


def main(args):
    prepare_plan(args)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    def execute(module, *options):
        command = [sys.executable, "-u", "-m", module, *map(str, options)]
        if args.resume:
            command.append("--resume")
        subprocess.run(command, cwd=WORKSPACE, check=True, creationflags=flags)

    execute("hopfield_experiments.mechanism", "--output", args.output / "mechanism")
    for depth in args.depths:
        for variant in ("standard", "hopfield"):
            execute("hopfield_experiments.train", "--plan", args.output / "plan.json", "--depth", depth, "--variant", variant)
    plan = read_json(args.output / "plan.json")
    summaries = [read_json(args.output / f"depth-{d}/{v}/summary.json") for d in args.depths for v in plan["variants"]]
    expected_tokens = args.steps * args.batch_size * args.context
    if any(s["steps"] != args.steps or s["tokens_seen"] != expected_tokens for s in summaries):
        raise AssertionError("Every arm must finish the same fixed token budget")
    if len({s["batch_trace_sha256"] for s in summaries}) != 1:
        raise AssertionError("Arms received different training batches")
    for depth in args.depths:
        pair = [s for s in summaries if s["depth"] == depth]
        if len({s["parameters"] for s in pair}) != 1 or len({s["initial_tensor_sha256"] for s in pair}) != 1:
            raise AssertionError("Paired initialization or parameter counts differ")
    protected = read_json(args.output / "protected-files.json")
    verify_files(protected)
    verify_files(plan["frozen_files"])
    write_json(args.output / "comparison.json", {"completed": True, "arms": summaries,
                "paired_initialization_verified": True, "same_training_batches_verified": True,
                "same_validation_windows_verified": True, "old_weight_files_unchanged": len(protected),
                "sources_and_data_unchanged": True, "independent_test_set": False,
                "scope": plan["protocol"]["scope"]})
    print({"pilot_completed": str(args.output), "old_weight_files_unchanged": len(protected)}, flush=True)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=WORKSPACE / "training-runs/expanded-580k-v1/data")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "training-runs/hopfield-pilot-v1")
    parser.add_argument("--depths", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    main(make_parser().parse_args())
