"""One fresh-process arm of a fixed-token, matched-initialization workflow pilot."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import (
    batch_digest,
    cpu_state,
    digest_file,
    fixed_batch,
    memory_measurement,
    random_batch,
    read_json,
    save_torch,
    state_digest,
    verify_files,
    write_json,
)
from .diagnostics import probe_model
from .model import HopfieldTransformerLM


@torch.no_grad()
def validation_loss(model, data, starts, batch_size, context):
    was_training = model.training
    model.eval()
    loss, tokens = 0.0, 0
    try:
        for start in range(0, len(starts), batch_size):
            x, y = fixed_batch(data, starts[start:start + batch_size], context)
            value = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum")
            if not torch.isfinite(value):
                raise FloatingPointError("Nonfinite validation loss")
            loss += float(value)
            tokens += y.numel()
        return loss / tokens
    finally:
        model.train(was_training)


def train_arm(plan_file, depth, variant, resume=False):
    plan_file = Path(plan_file)
    plan = read_json(plan_file)
    verify_files(plan["frozen_files"])
    if depth not in plan["depths"] or variant not in plan["variants"]:
        raise ValueError("Arm is not in the declared pilot")
    setting = plan["variants"][variant]
    model_config = {**plan["model"], "num_layers": depth, **setting}
    config = {"model": model_config, "train": plan["train"], "data": plan["data"],
              "initial": plan["initials"][str(depth)], "protocol": plan["protocol"],
              "source_files": {p: h for p, h in plan["frozen_files"].items() if p.endswith(".py")}}
    output = plan_file.parent / f"depth-{depth}" / variant
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError("Existing pilot arm is preserved; use --resume")
    if (output / "config.json").is_file() and read_json(output / "config.json") != config:
        raise ValueError("Resume requires identical model, data, sources and budget")
    if (output / "summary.json").is_file():
        summary = read_json(output / "summary.json")
        if any(digest_file(output / name) != summary[key] for name, key in
               (("last.pt", "final_checkpoint_sha256"), ("checkpoint.pt", "best_checkpoint_sha256"))):
            raise ValueError("Completed checkpoint changed")
        print(f"Verified completed arm: depth={depth} {variant}", flush=True)
        return summary
    torch.set_num_threads(plan["train"]["threads"])
    torch.manual_seed(plan["train"]["seed"])
    model = HopfieldTransformerLM(**model_config)
    initial_file = plan_file.parent / config["initial"]["file"]
    if digest_file(initial_file) != config["initial"]["file_sha256"]:
        raise ValueError("Shared initialization changed")
    initial = torch.load(initial_file, map_location="cpu", weights_only=False)
    model.load_state_dict(initial["model"], strict=True)
    initial_digest = state_digest(cpu_state(model))
    if initial_digest != config["initial"]["tensor_sha256"]:
        raise ValueError("Arm did not receive the exact shared initial weights")
    datasets = {s: np.memmap(Path(plan["data"]["directory"]) / f"{s}.bin", dtype=plan["data"]["dtype"], mode="r")
                for s in ("train", "valid")}
    t = plan["train"]
    context, batch_size = model.context_length, t["batch_size"]
    starts = plan["data"]["validation_starts"]
    probe, _ = fixed_batch(datasets["valid"], plan["data"]["probe_starts"], context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], betas=(0.9, 0.95), weight_decay=0.1)
    data_rng = torch.Generator().manual_seed(t["data_seed"])
    iteration, prior, train_seconds, tokens_seen = 0, 0.0, 0.0, 0
    trace = "00" * 32
    best_step = 0
    started = time.perf_counter()
    if resume and (output / "resume.pt").is_file():
        saved = torch.load(output / "resume.pt", map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise ValueError("Resume configuration changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        data_rng.set_state(saved["data_rng"])
        iteration, prior, train_seconds = saved["iteration"], saved["elapsed_seconds"], saved["train_seconds"]
        tokens_seen, trace = saved["tokens_seen"], saved["batch_trace_sha256"]
        best_step, best_loss, best_state = saved["best_step"], saved["best_loss"], saved["best_model"]
        initial_validation = saved["initial_validation"]
    else:
        initial_validation = validation_loss(model, datasets["valid"], starts, batch_size, context)
        best_loss, best_state = initial_validation, cpu_state(model)
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "config.json", config)
        write_json(output / "initial-features.json", probe_model(model, probe, plan["data"]["eos_id"]))
    if iteration > t["steps"]:
        raise ValueError("Saved state exceeds the declared budget")
    output.mkdir(parents=True, exist_ok=True)

    def elapsed():
        return prior + time.perf_counter() - started

    def log(record):
        record.update(depth=depth, variant=variant, elapsed_seconds=round(elapsed(), 3))
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as f:
            import json
            f.write(json.dumps(record, allow_nan=False) + "\n")
        print(record, flush=True)

    def save_best():
        save_torch(output / "checkpoint.pt", {"model": best_state, "config": config, "iteration": best_step,
                                               "validation_loss": best_loss})

    save_best()
    log({"step": iteration, "resumed": iteration > 0, "initial_validation_loss": initial_validation})
    running_loss, running_count = 0.0, 0
    model.train()
    for step in range(iteration + 1, t["steps"] + 1):
        tick = time.perf_counter()
        if step <= t["warmup_steps"]:
            lr = t["lr"] * step / t["warmup_steps"]
        else:
            progress = (step - t["warmup_steps"]) / max(1, t["steps"] - t["warmup_steps"])
            lr = t["lr"] * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        optimizer.param_groups[0]["lr"] = lr
        x, y = random_batch(datasets["train"], batch_size, context, data_rng)
        trace = batch_digest(trace, x, y)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        train_seconds += time.perf_counter() - tick
        tokens_seen += y.numel()
        running_loss += float(loss.detach()) * y.numel()
        running_count += y.numel()
        iteration = step
        if step % t["eval_interval"] == 0 or step == t["steps"]:
            valid = validation_loss(model, datasets["valid"], starts, batch_size, context)
            if valid < best_loss:
                best_loss, best_step, best_state = valid, step, cpu_state(model)
                save_best()
            log({"step": step, "training_loss": running_loss / running_count, "validation_loss": valid,
                 "validation_ppl": math.exp(valid), "gradient_norm_before_clip": float(norm),
                 "learning_rate": lr, "tokens_seen": tokens_seen,
                 "tokens_per_second_training": round(tokens_seen / train_seconds, 3)})
            save_torch(output / "resume.pt", {"model": cpu_state(model), "optimizer": optimizer.state_dict(),
                       "config": config, "iteration": iteration, "best_model": best_state,
                       "best_step": best_step, "best_loss": best_loss, "initial_validation": initial_validation,
                       "data_rng": data_rng.get_state(), "torch_rng": torch.get_rng_state(),
                       "batch_trace_sha256": trace, "tokens_seen": tokens_seen, "train_seconds": train_seconds,
                       "elapsed_seconds": elapsed()})
            running_loss, running_count = 0.0, 0
    final_validation = validation_loss(model, datasets["valid"], starts, batch_size, context)
    memory = memory_measurement()  # Measured before SVD/probe analysis in this fresh process.
    save_torch(output / "last.pt", {"model": cpu_state(model), "config": config, "iteration": iteration,
                                    "validation_loss": final_validation})
    write_json(output / "final-features.json", probe_model(model, probe, plan["data"]["eos_id"]))
    verify_files(plan["frozen_files"])
    summary = {"completed": True, "depth": depth, "variant": variant, "steps": iteration,
               "parameters": sum(p.numel() for p in model.parameters()), "seed": t["seed"],
               "tokens_seen": tokens_seen, "batch_trace_sha256": trace, "initial_tensor_sha256": initial_digest,
               "initial_validation_loss": initial_validation, "final_validation_loss": final_validation,
               "final_validation_ppl": math.exp(final_validation), "best_validation_loss": best_loss,
               "best_step": best_step, "train_seconds": round(train_seconds, 3), "elapsed_seconds": round(elapsed(), 3),
               "tokens_per_second_training": round(tokens_seen / train_seconds, 3), **memory,
               "final_checkpoint_sha256": digest_file(output / "last.pt"),
               "best_checkpoint_sha256": digest_file(output / "checkpoint.pt"),
               "comparison_checkpoint": "last.pt", "test_set_used": False,
               "scope": "single-seed fixed-budget workflow pilot; validation only, not a formal performance claim"}
    write_json(output / "summary.json", summary)
    print({"arm_completed": f"{depth}/{variant}", **summary}, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--variant", choices=("standard", "hopfield"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train_arm(args.plan, args.depth, args.variant, args.resume)
