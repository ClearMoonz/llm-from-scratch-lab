"""Configurable training with memmaps, JSONL metrics and exact RNG resume."""

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .checkpoint import save_checkpoint
from .data import get_batch
from .model import TransformerLM
from .nn_utils import cross_entropy, gradient_clipping
from .optimizer import AdamW, get_lr_cosine_schedule


@dataclass
class ModelConfig:
    vocab_size: int = 512
    context_length: int = 64
    d_model: int = 64
    num_layers: int = 2
    num_heads: int = 4
    d_ff: int = 192
    rope_theta: float = 10000.0
    norm: str = "pre"
    use_rope: bool = True
    ffn_type: str = "swiglu"


@dataclass
class TrainConfig:
    steps: int = 300
    batch_size: int = 8
    learning_rate: float = 0.002
    min_learning_rate: float = 0.0002
    warmup_steps: int = 20
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    eval_interval: int = 50
    eval_batches: int = 10
    log_interval: int = 10
    checkpoint_interval: int = 100
    seed: int = 42
    device: str = "cpu"
    threads: int = 2


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def evaluate(model, dataset, batch_size, context_length, batches, device):
    was_training = model.training
    random_state = np.random.get_state()
    model.eval()
    try:
        # The same held-out batches are used at every evaluation, without
        # altering the stream of training batches or the checkpoint RNG state.
        np.random.seed(12345)
        losses = []
        for _ in range(batches):
            x, y = get_batch(dataset, batch_size, context_length, device)
            losses.append(cross_entropy(model(x), y).item())
        return sum(losses) / len(losses)
    finally:
        np.random.set_state(random_state)
        model.train(was_training)


def train(data_dir, output_dir, model_config, train_config, resume=None, stop_after=None):
    mc, tc = model_config, train_config
    if (
        tc.steps <= 0
        or tc.batch_size <= 0
        or min(tc.eval_interval, tc.eval_batches, tc.log_interval, tc.checkpoint_interval) <= 0
    ):
        raise ValueError("Training steps, batch size and intervals must be positive")
    if not 0 <= tc.warmup_steps < tc.steps:
        raise ValueError("warmup_steps must be smaller than steps")
    torch.set_num_threads(tc.threads)
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    if tc.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this machine")
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    if (output_dir / "metrics.jsonl").exists() and not resume:
        raise FileExistsError("Output contains metrics; select a fresh run directory or resume its checkpoint")
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((data_dir / "metadata.json").read_text())
    if metadata["vocab_size"] != mc.vocab_size:
        raise ValueError(f"Config vocab_size={mc.vocab_size}, but prepared data uses {metadata['vocab_size']}")
    dtype = np.dtype(metadata["dtype"])
    datasets = {name: np.memmap(data_dir / f"{name}.bin", mode="r", dtype=dtype) for name in ("train", "valid")}
    for name, dataset in datasets.items():
        if len(dataset) != metadata[f"{name}_tokens"] or len(dataset) <= mc.context_length:
            raise ValueError(f"Invalid or too short {name} dataset")
        expected_hash = metadata.get(f"{name}_bin_sha256")
        if expected_hash and file_sha256(data_dir / f"{name}.bin") != expected_hash:
            raise ValueError(f"{name} data does not match its recorded SHA256")
    model = TransformerLM(**asdict(mc)).to(tc.device)
    optimizer = AdamW(
        model.parameters(), lr=tc.learning_rate, betas=(tc.beta1, tc.beta2), eps=tc.eps, weight_decay=tc.weight_decay
    )
    config = {"model": asdict(mc), "train": asdict(tc), "data": metadata}
    start = 0
    if resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        if checkpoint["config"] != config:
            raise ValueError("Resume requires the same model, training config and data manifest")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = checkpoint["iteration"]
        torch.set_rng_state(checkpoint["torch_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        if checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics_path = output_dir / "metrics.jsonl"
    wall_start = time.perf_counter()
    tokens_per_step = tc.batch_size * mc.context_length
    latest_validation = evaluate(model, datasets["valid"], tc.batch_size, mc.context_length, tc.eval_batches, tc.device)
    first_validation = latest_validation

    def log(record):
        record["elapsed_seconds"] = time.perf_counter() - wall_start
        record["tokens_seen"] = record["step"] * tokens_per_step
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    log({"step": start, "validation_loss": latest_validation, "perplexity": math.exp(min(latest_validation, 50))})

    def checkpoint(iteration):
        temporary = output_dir / "checkpoint.pt.tmp"
        save_checkpoint(
            model,
            optimizer,
            iteration,
            temporary,
            config=config,
            torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        )
        temporary.replace(output_dir / "checkpoint.pt")

    end = min(tc.steps, stop_after) if stop_after is not None else tc.steps
    if not start < end:
        raise ValueError("The requested stopping step must be greater than the checkpoint step")
    for iteration in range(start, end):
        lr = get_lr_cosine_schedule(iteration, tc.learning_rate, tc.min_learning_rate, tc.warmup_steps, tc.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(datasets["train"], tc.batch_size, mc.context_length, tc.device)
        optimizer.zero_grad(set_to_none=True)
        loss = cross_entropy(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {iteration}")
        loss.backward()
        gradient_clipping(model.parameters(), tc.max_grad_norm)
        optimizer.step()
        step = iteration + 1
        record = {"step": step, "training_loss": loss.item(), "learning_rate": lr}
        if step % tc.eval_interval == 0 or step == end:
            latest_validation = evaluate(
                model, datasets["valid"], tc.batch_size, mc.context_length, tc.eval_batches, tc.device
            )
            record.update(validation_loss=latest_validation, perplexity=math.exp(min(latest_validation, 50)))
        if step % tc.log_interval == 0 or "validation_loss" in record or step == end:
            record["tokens_per_second"] = (step - start) * tokens_per_step / (time.perf_counter() - wall_start)
            if tc.device.startswith("cuda"):
                record["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
            log(record)
        if step % tc.checkpoint_interval == 0 or step == end:
            checkpoint(step)
    summary = {
        "initial_validation_loss": first_validation,
        "final_validation_loss": latest_validation,
        "iterations": end,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "tokens_seen": end * tokens_per_step,
        "elapsed_seconds": time.perf_counter() - wall_start,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
