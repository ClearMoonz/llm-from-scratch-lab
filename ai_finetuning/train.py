"""CPU answer-only fine-tuning with full, LoRA, and RBF/GenLoRA controls."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from cs336_basics.model import TransformerLM
from cs336_basics.tokenizer import Tokenizer

from . import PROMPT_FORMAT, SPECIAL, WORKSPACE
from .adapters import AdapterConfig, adapter_state, attach_adapters, merged_model
from .data import answer_loss, evaluate_loss, load_examples, make_batch
from .inference import sample_answer


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def atomic_save(path, value):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def load_base(path, tokenizer_dir):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]["model"]
    for name in ("vocab", "merges"):
        expected = checkpoint["config"]["data"].get(name + "_sha256")
        if not expected or sha256(tokenizer_dir / (name + ".json")) != expected:
            raise ValueError("Frozen tokenizer does not match the base checkpoint")
    tokenizer = Tokenizer.from_files(tokenizer_dir / "vocab.json", tokenizer_dir / "merges.json", [SPECIAL])
    if len(tokenizer.vocab) != config["vocab_size"]:
        raise ValueError("Base vocabulary does not match tokenizer")
    model = TransformerLM(**config)
    model.load_state_dict(checkpoint["model"])
    return model, tokenizer, config


def run_training(args):
    if min(args.steps, args.batch_size, args.eval_interval, args.threads) < 1:
        raise ValueError("Steps, batch size, evaluation interval, and threads must be positive")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        raise ValueError("Learning rate must be positive and finite")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model, tokenizer, model_config = load_base(args.base, args.tokenizer)
    initial_base_sha = sha256(args.base)
    exports = args.corpus / "exports"
    manifest = json.loads((exports / "manifest.json").read_text(encoding="utf-8"))
    for split in ("train", "valid"):
        name = split + ".jsonl"
        if sha256(exports / name) != manifest["files"][name]["sha256"]:
            raise ValueError("SFT exports are stale or have changed; export the editable corpus again")
    for name in ("vocab", "merges"):
        if sha256(args.tokenizer / (name + ".json")) != manifest["tokenizer"][name + "_sha256"]:
            raise ValueError("SFT examples were checked with a different tokenizer")
    train_rows = load_examples(exports / "train.jsonl", tokenizer, model.context_length)
    valid_rows = load_examples(exports / "valid.jsonl", tokenizer, model.context_length)
    if {row["group_id"] for row in train_rows} & {row["group_id"] for row in valid_rows}:
        raise ValueError("Training and validation groups overlap")
    if {row["prompt"].strip().lower() for row in train_rows} & {row["prompt"].strip().lower() for row in valid_rows}:
        raise ValueError("Training and validation prompts overlap")
    adapter_metadata = None
    if args.method != "full":
        alpha = float(args.rank) if args.alpha is None else args.alpha
        adapter_config = AdapterConfig(args.method, args.rank, args.groups, args.centers, alpha, args.targets)
        adapter_metadata = attach_adapters(model, adapter_config)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    frozen = {name: value.detach().clone() for name, value in model.named_parameters() if not value.requires_grad}
    lr = args.lr if args.lr is not None else (0.001 if args.method == "full" else 0.003)
    config = {
        "model": model_config,
        "data": {
            "vocab_sha256": sha256(args.tokenizer / "vocab.json"),
            "merges_sha256": sha256(args.tokenizer / "merges.json"),
            "train_jsonl_sha256": sha256(exports / "train.jsonl"),
            "valid_jsonl_sha256": sha256(exports / "valid.jsonl"),
            "corpus_sha256": manifest["corpus_sha256"],
            "train_examples": len(train_rows), "valid_examples": len(valid_rows),
        },
        "train": {"steps": args.steps, "batch_size": args.batch_size, "lr": lr, "seed": args.seed,
                  "threads": args.threads, "eval_interval": args.eval_interval, "optimizer": "AdamW",
                  "weight_decay": 0.0, "betas": [0.9, 0.95], "warmup_steps": min(30, args.steps // 10),
                  "max_grad_norm": 1.0, "sampling": "examples_with_replacement"},
        "fine_tuning": {"schema_version": 1, "method": args.method, "prompt_format": PROMPT_FORMAT,
                        "loss": "answer_and_eos_only", "base_checkpoint_sha256": initial_base_sha,
                        "adapters": adapter_metadata, "selection": "minimum_validation_answer_loss"},
    }
    optimizer = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    data_rng = torch.Generator().manual_seed(args.seed)
    output = args.output
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Select a new experiment directory; existing results will not be overwritten")
    start = 0
    tokens_seen = 0
    initial_validation = evaluate_loss(model, valid_rows, args.batch_size, tokenizer.byte_to_id[SPECIAL.encode()])
    best_validation = initial_validation
    best_step = 0
    best_state = cpu_state(merged_model(model))
    best_adapter = adapter_state(model) if adapter_metadata else None
    prior_seconds = 0.0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise ValueError("Resume requires identical data, base weights, model, and training settings")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        data_rng.set_state(saved["data_rng"])
        torch.set_rng_state(saved["torch_rng"])
        start = saved["iteration"]
        tokens_seen = saved["tokens_seen"]
        best_validation = saved["best_validation"]
        best_step = saved["best_step"]
        best_state = saved["best_model"]
        best_adapter = saved["best_adapter"]
        initial_validation = saved["initial_validation"]
        prior_seconds = saved["elapsed_seconds"]
    if start > args.steps:
        raise ValueError("Checkpoint exceeds the requested number of steps")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    started = time.perf_counter()
    pad_id = tokenizer.byte_to_id[SPECIAL.encode()]
    model.train()

    def elapsed():
        return prior_seconds + time.perf_counter() - started

    def log(record):
        record.update(elapsed_seconds=round(elapsed(), 3), answer_tokens_seen=tokens_seen)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def save_best():
        atomic_save(output / "checkpoint.pt", {"model": best_state, "config": config, "iteration": best_step,
                                               "validation_loss": best_validation, "merged": True})
        if best_adapter is not None:
            atomic_save(output / "adapter.pt", {"adapter": best_adapter, "config": config,
                                               "iteration": best_step, "base_checkpoint_sha256": initial_base_sha})

    log({"step": start, "validation_loss": evaluate_loss(model, valid_rows, args.batch_size, pad_id)})
    save_best()
    running_loss = 0.0
    running_tokens = 0
    for iteration in range(start, args.steps):
        warmup = config["train"]["warmup_steps"]
        if warmup and iteration < warmup:
            scheduled_lr = lr * (iteration + 1) / warmup
        else:
            progress = (iteration - warmup) / max(1, args.steps - warmup - 1)
            scheduled_lr = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = scheduled_lr
        indices = torch.randint(len(train_rows), (args.batch_size,), generator=data_rng).tolist()
        x, y = make_batch(train_rows, indices, pad_id)
        optimizer.zero_grad(set_to_none=True)
        loss = answer_loss(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {iteration + 1}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        count = int((y != -100).sum())
        tokens_seen += count
        running_loss += loss.item() * count
        running_tokens += count
        step = iteration + 1
        if step % args.eval_interval == 0 or step == args.steps:
            validation = evaluate_loss(model, valid_rows, args.batch_size, pad_id)
            if not math.isfinite(validation):
                raise FloatingPointError("Non-finite validation loss")
            if validation < best_validation:
                best_validation, best_step = validation, step
                best_state = cpu_state(merged_model(model))
                best_adapter = adapter_state(model) if adapter_metadata else None
                save_best()
            log({"step": step, "training_loss": running_loss / running_tokens, "validation_loss": validation,
                 "best_step": best_step, "best_validation_loss": best_validation,
                 "learning_rate": scheduled_lr, "gradient_norm_before_clip": float(norm)})
            running_loss, running_tokens = 0.0, 0
            atomic_save(output / "resume.pt", {
                "model": cpu_state(model), "optimizer": optimizer.state_dict(), "config": config,
                "iteration": step, "tokens_seen": tokens_seen, "data_rng": data_rng.get_state(),
                "torch_rng": torch.get_rng_state(), "initial_validation": initial_validation,
                "best_model": best_state, "best_adapter": best_adapter,
                "best_step": best_step, "best_validation": best_validation,
                "elapsed_seconds": elapsed(),
            })
    if any(not torch.equal(value, dict(model.named_parameters())[name].detach()) for name, value in frozen.items()):
        raise AssertionError("Frozen base parameters changed")
    if sha256(args.base) != initial_base_sha:
        raise AssertionError("Original base checkpoint changed")
    final_model = merged_model(model).eval()
    atomic_save(output / "last-merged.pt", {"model": cpu_state(final_model), "config": config,
                                         "iteration": args.steps, "merged": True})
    if adapter_metadata:
        atomic_save(output / "last-adapter.pt", {"adapter": adapter_state(model), "config": config,
                                           "iteration": args.steps, "base_checkpoint_sha256": initial_base_sha})
    selected = TransformerLM(**model_config).eval()
    selected.load_state_dict(best_state)
    # Numerically validate the exported dense model on a real SFT batch.
    check_x, _ = make_batch(valid_rows, range(min(3, len(valid_rows))), pad_id)
    model.eval()
    with torch.no_grad():
        merge_error = float((model(check_x) - final_model(check_x)).abs().max())
    if merge_error > 5e-4:
        raise AssertionError(f"Merged adapter logits differ: {merge_error}")
    previews = [{"id": row["id"], "split": row["split"], "prompt": row["prompt"],
                 "reference": row["response"], **sample_answer(selected, tokenizer, row["prompt"])}
                for row in [*train_rows[::12], *valid_rows]]
    write_json(output / "validation-preview.json", previews)
    summary = {
        "method": args.method, "rank": args.rank if adapter_metadata else None,
        "steps": args.steps, "best_step": best_step, "seed": args.seed,
        "base_parameters": sum(value.numel() for value in final_model.parameters()),
        "trainable_parameters": sum(value.numel() for value in trainable),
        "frozen_base_unchanged": True if frozen else None,
        "initial_validation_answer_loss": initial_validation,
        "best_validation_answer_loss": best_validation,
        "final_validation_answer_loss": evaluate_loss(model, valid_rows, args.batch_size, pad_id),
        "selected_training_answer_loss": evaluate_loss(selected, train_rows, args.batch_size, pad_id),
        "answer_tokens_seen": tokens_seen, "elapsed_seconds": round(elapsed(), 3),
        "merged_max_logit_error": merge_error,
        "base_checkpoint_sha256": initial_base_sha,
        "selected_checkpoint_sha256": sha256(output / "checkpoint.pt"),
        "final_checkpoint_sha256": sha256(output / "last-merged.pt"),
        "test_used_for_training_or_selection": False,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps({"completed": str(output), **summary}), flush=True)
    return summary


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("full", "lora", "genlora"), default="full")
    parser.add_argument("--base", type=Path, default=WORKSPACE / "assignment1-basics/runs/som-curation-v1/models/A_baseline/seed-42/checkpoint.pt")
    parser.add_argument("--tokenizer", type=Path, default=WORKSPACE / "custom-data/ai-english/prepared")
    parser.add_argument("--corpus", type=Path, default=WORKSPACE / "custom-data/ai-english")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--centers", type=int, default=15)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--targets", choices=("qkv", "all"), default="qkv")
    parser.add_argument("--resume", type=Path)
    return parser


if __name__ == "__main__":
    run_training(make_parser().parse_args())
