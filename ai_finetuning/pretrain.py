"""Train a larger hand-written A1 model without overwriting earlier experiments."""

import argparse
import json
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from cs336_basics.model import TransformerLM
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.training import ModelConfig
from torch.nn import functional as F

from . import SPECIAL, WORKSPACE
from .train import atomic_save, cpu_state, sha256, write_json


def prepare_mixture(stories, corpus, output, ai_fraction=0.05):
    """Reuse frozen BPE and only training examples; story validation stays separate."""
    if not 0 <= ai_fraction < 1:
        raise ValueError("AI fraction must be between zero and one")
    source = json.loads((stories / "metadata.json").read_text(encoding="utf-8"))
    exports = corpus / "exports"
    manifest = json.loads((exports / "manifest.json").read_text(encoding="utf-8"))
    for name in ("vocab", "merges"):
        actual = sha256(stories / f"{name}.json")
        if actual != source[f"{name}_sha256"] or actual != manifest["tokenizer"][f"{name}_sha256"]:
            raise ValueError("Story and AI tokenizers do not match")
    for split in ("train", "valid"):
        if sha256(stories / f"{split}.bin") != source[f"{split}_bin_sha256"]:
            raise ValueError("Story data changed")
        if sha256(exports / f"{split}.jsonl") != manifest["files"][f"{split}.jsonl"]["sha256"]:
            raise ValueError("AI exports changed; export them again before training")
    if sha256(exports / "train.txt") != manifest["files"]["train.txt"]["sha256"]:
        raise ValueError("AI training text changed")
    train_rows = [json.loads(line) for line in (exports / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    valid_rows = [json.loads(line) for line in (exports / "valid.jsonl").read_text(encoding="utf-8").splitlines()]
    if {row["group_id"] for row in train_rows} & {row["group_id"] for row in valid_rows}:
        raise ValueError("AI training and validation groups overlap")
    provenance = {
        "story_metadata_sha256": sha256(stories / "metadata.json"),
        "ai_train_sha256": sha256(exports / "train.jsonl"),
        "ai_train_text_sha256": sha256(exports / "train.txt"),
        "ai_valid_sha256": sha256(exports / "valid.jsonl"),
        "requested_ai_fraction": ai_fraction,
        "test_used_for_pretraining": False,
    }
    if (output / "metadata.json").exists():
        metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("provenance") != provenance:
            raise ValueError("Prepared mixture belongs to different sources")
        for name in ("train.bin", "valid.bin", "vocab.json", "merges.json"):
            if sha256(output / name) != metadata[name.replace(".", "_") + "_sha256"]:
                raise ValueError("Prepared mixture changed")
        return metadata
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh data directory")
    tokenizer = Tokenizer.from_files(stories / "vocab.json", stories / "merges.json", [SPECIAL])
    ai_tokens = np.asarray(tokenizer.encode((exports / "train.txt").read_text(encoding="utf-8")), dtype=source["dtype"])
    repeats = round(source["train_tokens"] * ai_fraction / max(1, len(ai_tokens)) / (1 - ai_fraction))
    if ai_fraction and repeats < 1:
        repeats = 1
    output.mkdir(parents=True, exist_ok=True)
    for name in ("vocab.json", "merges.json", "valid.bin"):
        shutil.copyfile(stories / name, output / name)
    shutil.copyfile(stories / "train.bin", output / "train.bin")
    with (output / "train.bin").open("ab") as binary:
        for _ in range(repeats):
            ai_tokens.tofile(binary)
    metadata = {
        **source,
        "train_tokens": source["train_tokens"] + repeats * len(ai_tokens),
        "story_train_tokens": source["train_tokens"],
        "ai_unique_train_examples": len(train_rows),
        "ai_stream_repeats": repeats,
        "ai_tokens_in_mixture": repeats * len(ai_tokens),
        "actual_ai_fraction": repeats * len(ai_tokens) / (source["train_tokens"] + repeats * len(ai_tokens)),
        "provenance": provenance,
    }
    # Keep conventional hash names used by the existing loaders, plus file hashes.
    for name in ("train.bin", "valid.bin", "vocab.json", "merges.json"):
        metadata[name.replace(".", "_") + "_sha256"] = sha256(output / name)
    metadata["train_bin_sha256"] = sha256(output / "train.bin")
    metadata["train_source_sha256"] = sha256(exports / "manifest.json")
    write_json(output / "metadata.json", metadata)
    return metadata


def stream_batch(dataset, batch_size, context_length, generator):
    starts = torch.randint(len(dataset) - context_length, (batch_size,), generator=generator).numpy()
    positions = starts[:, None] + np.arange(context_length + 1)[None, :]
    tokens = torch.from_numpy(np.asarray(dataset[positions], dtype=np.int64))
    return tokens[:, :-1], tokens[:, 1:]


@torch.no_grad()
def stream_loss(model, dataset, batch_size, batches):
    was_training = model.training
    model.eval()
    rng = torch.Generator().manual_seed(12345)
    total = 0.0
    try:
        for _ in range(batches):
            x, y = stream_batch(dataset, batch_size, model.context_length, rng)
            total += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
        return total / batches
    finally:
        model.train(was_training)


def run_pretraining(args):
    if min(args.steps, args.batch_size, args.eval_interval, args.eval_batches, args.patience, args.threads) < 1:
        raise ValueError("Training counts must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if args.resume and args.initialize:
        raise ValueError("Use either exact resume or weight initialization")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError("Select a fresh training directory")
    metadata = prepare_mixture(args.stories, args.corpus, args.data, args.ai_fraction)
    mc = ModelConfig(vocab_size=metadata["vocab_size"], context_length=args.context_length,
                     d_model=args.width, num_layers=args.layers, num_heads=4, d_ff=args.width * 3)
    model = TransformerLM(**asdict(mc))
    if args.initialize:
        initial = torch.load(args.initialize, map_location="cpu", weights_only=False)
        old_config = {**initial["config"]["model"], "context_length": mc.context_length}
        if old_config != asdict(mc):
            raise ValueError("Weight initialization requires matching architecture, apart from context length")
        for name in ("vocab", "merges"):
            if initial["config"]["data"][name + "_sha256"] != metadata[name + "_sha256"]:
                raise ValueError("Initialization tokenizer changed")
        model.load_state_dict(initial["model"], strict=True)
    train_config = {name: getattr(args, name) for name in (
        "steps", "batch_size", "lr", "eval_interval", "eval_batches", "patience", "threads", "seed")}
    train_config.update(warmup_steps=min(200, args.steps // 10), weight_decay=0.1, betas=[0.9, 0.95],
                        optimizer="AdamW", max_grad_norm=1.0)
    config = {"model": asdict(mc), "train": train_config, "data": metadata,
              "pretraining": {"initialization": "checkpoint" if args.initialize else "random",
                              "initial_checkpoint_sha256": sha256(args.initialize) if args.initialize else None,
                              "selection": "minimum_held_out_story_loss", "ai_fraction": args.ai_fraction}}
    datasets = {split: np.memmap(args.data / f"{split}.bin", dtype=metadata["dtype"], mode="r")
                for split in ("train", "valid")}
    if any(len(value) <= mc.context_length for value in datasets.values()):
        raise ValueError("Training and validation streams must exceed the context length")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    data_rng = torch.Generator().manual_seed(args.seed)
    start, best_step, stale, prior_seconds = 0, 0, 0, 0.0
    initial_validation = stream_loss(model, datasets["valid"], args.batch_size, args.eval_batches)
    best_validation = initial_validation
    best_model = cpu_state(model)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise ValueError("Resume requires identical architecture, data and training settings")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        data_rng.set_state(saved["data_rng"])
        torch.set_rng_state(saved["torch_rng"])
        start, best_step, stale = saved["iteration"], saved["best_step"], saved["stale_evaluations"]
        initial_validation, best_validation = saved["initial_validation"], saved["best_validation"]
        best_model, prior_seconds = saved["best_model"], saved["elapsed_seconds"]
    if start > args.steps:
        raise ValueError("Checkpoint exceeds the configured training budget")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "config.json", config)
    started = time.perf_counter()

    def elapsed():
        return prior_seconds + time.perf_counter() - started

    def log(value):
        value.update(elapsed_seconds=round(elapsed(), 3), tokens_seen=value["step"] * args.batch_size * mc.context_length)
        with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value) + "\n")
        print(json.dumps(value), flush=True)

    def save_best():
        atomic_save(args.output / "checkpoint.pt", {"model": best_model, "config": config,
                    "iteration": best_step, "validation_loss": best_validation})

    log({"step": start, "validation_loss": stream_loss(model, datasets["valid"], args.batch_size, args.eval_batches)})
    save_best()
    total_loss, total_batches = 0.0, 0
    step = start
    model.train()
    end = start if stale >= args.patience else args.steps
    for iteration in range(start, end):
        warmup = train_config["warmup_steps"]
        if iteration < warmup:
            lr = args.lr * (iteration + 1) / warmup
        else:
            progress = (iteration - warmup) / max(1, args.steps - warmup - 1)
            lr = args.lr * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = stream_batch(datasets["train"], args.batch_size, mc.context_length, data_rng)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite pretraining loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step = iteration + 1
        total_loss += loss.item()
        total_batches += 1
        if step % args.eval_interval == 0 or step == args.steps:
            validation = stream_loss(model, datasets["valid"], args.batch_size, args.eval_batches)
            if not math.isfinite(validation):
                raise FloatingPointError("Non-finite validation loss")
            if validation < best_validation - 1e-4:
                best_validation, best_step, stale = validation, step, 0
                best_model = cpu_state(model)
                save_best()
            else:
                stale += 1
            log({"step": step, "training_loss": total_loss / total_batches, "validation_loss": validation,
                 "best_step": best_step, "best_validation_loss": best_validation,
                 "learning_rate": lr, "tokens_per_second": (step - start) * args.batch_size * mc.context_length / max(1e-9, time.perf_counter() - started)})
            total_loss, total_batches = 0.0, 0
            atomic_save(args.output / "resume.pt", {
                "model": cpu_state(model), "optimizer": optimizer.state_dict(), "config": config,
                "iteration": step, "best_model": best_model, "best_step": best_step,
                "best_validation": best_validation, "initial_validation": initial_validation,
                "stale_evaluations": stale, "torch_rng": torch.get_rng_state(),
                "data_rng": data_rng.get_state(), "elapsed_seconds": elapsed(),
            })
            if stale >= args.patience:
                break
    atomic_save(args.output / "last.pt", {"model": cpu_state(model), "config": config, "iteration": step})
    summary = {
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "context_length": mc.context_length, "iterations": step, "best_step": best_step,
        "tokens_seen": step * args.batch_size * mc.context_length,
        "initial_validation_loss": initial_validation, "best_validation_loss": best_validation,
        "elapsed_seconds": round(elapsed(), 3), "stopped_early": step < args.steps,
        "selected_checkpoint_sha256": sha256(args.output / "checkpoint.pt"),
        "test_used_for_training_or_selection": False,
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps({"completed": str(args.output), **summary}), flush=True)
    return summary


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stories", type=Path, default=WORKSPACE / "assignment1-basics/runs/som-curation-v1/data/A_baseline")
    parser.add_argument("--corpus", type=Path, default=WORKSPACE / "custom-data/ai-english-variants-v2")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--ai-fraction", type=float, default=0.05)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--resume", type=Path)
    return parser


if __name__ == "__main__":
    run_pretraining(make_parser().parse_args())
