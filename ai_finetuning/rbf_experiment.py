"""Three full-data RBF controls: original/OLS initialization, AdamW/steepest descent."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from . import PROMPT_FORMAT, SPECIAL, WORKSPACE
from .adapters import AdapterConfig, adapter_state, attach_adapters, merged_model
from .data import evaluate_loss, load_examples
from .descent import full_batches, full_objective, steepest_step
from .rbf_ols import initialize_from_lora
from .train import atomic_save, cpu_state, load_base, sha256, write_json

ARMS = [("rbf-adamw", "fixed", "adamw"), ("ols-adamw", "ols", "adamw"),
        ("ols-steepest", "ols", "steepest")]

# Written before this experiment; no generation or these responses enters
# initialization, training, hyperparameter search, or checkpoint selection.
PROBES = [
    ("In one sentence, describe LoRA.", "LoRA learns low-rank updates while keeping base weights frozen."),
    ("Expand the abbreviation RBF.", "Radial basis function."),
    ("Give the purpose of a tokenizer.", "It converts text into tokens or token IDs."),
    ("Briefly describe an embedding.", "An embedding is a learned numeric vector representing an item."),
    ("Why does a model use attention?", "It combines relevant information from token representations."),
    ("What happens during backpropagation?", "It computes gradients of the loss with respect to parameters."),
    ("Explain the job of an optimizer.", "It updates model parameters using gradients."),
    ("What is meant by a training epoch?", "One pass through the training dataset."),
    ("What does temperature change when generating text?", "It changes how random token sampling is."),
    ("Why keep a validation split?", "To check generalization and select settings without training on it."),
    ("A model memorizes its examples. Name this problem.", "Overfitting."),
    ("Name the task that predicts a real-valued price.", "Regression."),
]


def state_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def restore_adapter(model, state):
    if set(state) != set(adapter_state(model)):
        raise ValueError("Saved adapter keys differ (including selected centers)")
    complete = model.state_dict()
    complete.update(state)
    model.load_state_dict(complete)


def read_data(args, tokenizer, context_length):
    exports = args.corpus / "exports"
    manifest = json.loads((exports / "manifest.json").read_text(encoding="utf-8"))
    for split in ("train", "valid"):
        if sha256(exports / f"{split}.jsonl") != manifest["files"][f"{split}.jsonl"]["sha256"]:
            raise ValueError("Corpus export differs from its manifest")
    for name in ("vocab", "merges"):
        if sha256(args.tokenizer / f"{name}.json") != manifest["tokenizer"][f"{name}_sha256"]:
            raise ValueError("Corpus was exported with a different tokenizer")
    train = load_examples(exports / "train.jsonl", tokenizer, context_length)
    valid = load_examples(exports / "valid.jsonl", tokenizer, context_length)
    if {row["group_id"] for row in train} & {row["group_id"] for row in valid}:
        raise ValueError("Training and validation groups overlap")
    if {row["prompt"].strip().casefold() for row in train} & {row["prompt"].strip().casefold() for row in valid}:
        raise ValueError("Training and validation questions overlap")
    if {question.strip().casefold() for question, _ in PROBES} & {row["prompt"].strip().casefold() for row in train}:
        raise ValueError("A new development probe occurs in the training split")
    return train, valid, manifest


def run_arm(args, name, basis, optimizer_name, initialization=None, resume=None):
    if min(args.steps, args.micro_batch_size, args.eval_interval, args.threads) < 1:
        raise ValueError("Training budgets must be positive")
    if not math.isfinite(args.adam_lr) or args.adam_lr <= 0:
        raise ValueError("AdamW learning rate must be positive and finite")
    if not math.isfinite(args.sd_initial_step) or args.sd_initial_step <= 0:
        raise ValueError("Initial steepest-descent step must be positive and finite")
    output = args.output / name
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError("Existing arm artifacts will not be overwritten")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model, tokenizer, model_config = load_base(args.base, args.tokenizer)
    train, valid, manifest = read_data(args, tokenizer, model.context_length)
    metadata = attach_adapters(model, AdapterConfig("genlora", args.rank, args.groups, args.centers,
                                                  float(args.rank), args.targets, basis))
    if initialization is not None:
        restore_adapter(model, initialization)
    initial_state_sha = state_digest(cpu_state(model))
    base_sha = sha256(args.base)
    config = {
        "model": model_config,
        "data": {"vocab_sha256": sha256(args.tokenizer / "vocab.json"),
                 "merges_sha256": sha256(args.tokenizer / "merges.json"),
                 "train_jsonl_sha256": sha256(args.corpus / "exports/train.jsonl"),
                 "valid_jsonl_sha256": sha256(args.corpus / "exports/valid.jsonl"),
                 "corpus_sha256": manifest["corpus_sha256"],
                 "train_examples": len(train), "valid_examples": len(valid)},
        "train": {"steps": args.steps, "batch_size": len(train), "micro_batch_size": args.micro_batch_size,
                  "seed": args.seed, "threads": args.threads, "eval_interval": args.eval_interval,
                  "optimizer": optimizer_name, "full_data_token_weighted_gradient": True,
                  "weight_decay": 0.0, "max_grad_norm": None,
                  "lr": args.adam_lr if optimizer_name == "adamw" else None,
                  "betas": [0.9, 0.95] if optimizer_name == "adamw" else None,
                  "warmup_steps": min(5, args.steps // 10) if optimizer_name == "adamw" else 0,
                  "line_search": {"initial_step": args.sd_initial_step, "maximum_step": 1.0,
                                  "armijo": 1e-4, "shrink": 0.5, "max_trials": 30}
                  if optimizer_name == "steepest" else None},
        "fine_tuning": {"schema_version": 1, "method": "genlora", "prompt_format": PROMPT_FORMAT,
                        "loss": "answer_and_eos_only", "base_checkpoint_sha256": base_sha,
                        "adapters": metadata, "selection": "minimum_validation_answer_loss",
                        "initialization": "lora_teacher_ols" if basis == "ols" else "original_zero_B",
                        "initial_model_state_sha256": initial_state_sha,
                        "teacher_adapter_sha256": sha256(args.teacher) if basis == "ols" else None},
    }
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    frozen = {key: value.detach().clone() for key, value in model.named_parameters() if not value.requires_grad}
    optimizer = (torch.optim.AdamW(trainable, lr=args.adam_lr, betas=(0.9, 0.95), weight_decay=0.0)
                 if optimizer_name == "adamw" else None)
    pad_id = tokenizer.byte_to_id[SPECIAL.encode()]
    batches = full_batches(train, args.micro_batch_size, pad_id)
    supervised_tokens = sum(count for _, _, count in batches)
    validation = evaluate_loss(model, valid, args.micro_batch_size, pad_id)
    initial_training = full_objective(model, batches)
    initial_validation = validation
    best_validation, best_step = validation, 0
    best_state, best_adapter = cpu_state(merged_model(model)), adapter_state(model)
    start, prior_seconds, line_passes = 0, 0.0, 0
    next_step_size = args.sd_initial_step
    if resume is not None:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise ValueError("Resume requires identical data, teacher, initialization, and settings")
        model.load_state_dict(saved["model"])
        if optimizer is not None:
            optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        start, prior_seconds = saved["iteration"], saved["elapsed_seconds"]
        best_validation, best_step = saved["best_validation"], saved["best_step"]
        best_state, best_adapter = saved["best_model"], saved["best_adapter"]
        next_step_size, line_passes = saved["next_step_size"], saved["line_search_forward_passes"]
        initial_training, initial_validation = saved["initial_training"], saved["initial_validation"]
    if start > args.steps:
        raise ValueError("Resume checkpoint exceeds the requested budget")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    started = time.perf_counter()

    def elapsed():
        return prior_seconds + time.perf_counter() - started

    def log(record):
        record.update(arm=name, elapsed_seconds=round(elapsed(), 3))
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def save_best():
        atomic_save(output / "checkpoint.pt", {"model": best_state, "config": config, "iteration": best_step,
                                               "validation_loss": best_validation, "merged": True})
        atomic_save(output / "adapter.pt", {"adapter": best_adapter, "config": config,
                                           "iteration": best_step, "base_checkpoint_sha256": base_sha})

    save_best()
    if start == 0:
        log({"step": 0, "training_loss": initial_training, "validation_loss": initial_validation,
             "initial_model_state_sha256": initial_state_sha})
    model.train()
    for iteration in range(start, args.steps):
        loss_before = full_objective(model, batches, backward=True)
        if optimizer is not None:
            norm = math.sqrt(sum(float(parameter.grad.double().square().sum()) for parameter in trainable))
            if not math.isfinite(norm):
                raise FloatingPointError("Non-finite AdamW gradient")
            warmup = config["train"]["warmup_steps"]
            if iteration < warmup:
                lr = args.adam_lr * (iteration + 1) / warmup
            else:
                progress = (iteration - warmup) / max(1, args.steps - warmup - 1)
                lr = args.adam_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            record = {"learning_rate": lr, "gradient_norm": norm}
        else:
            record = steepest_step(trainable, lambda: full_objective(model, batches), loss_before,
                                   initial_step=next_step_size)
            line_passes += record["trials"]
            next_step_size = min(1.0, record["step_size"] * 1.5) if record["accepted"] else args.sd_initial_step
        step = iteration + 1
        # Keep every line-search outcome, so sufficient decrease can be audited.
        log({"step": step, "training_loss_before_update": loss_before,
             "answer_tokens_seen": step * supervised_tokens, **record})
        if step % args.eval_interval == 0 or step == args.steps:
            validation = evaluate_loss(model, valid, args.micro_batch_size, pad_id)
            if not math.isfinite(validation):
                raise FloatingPointError("Non-finite validation loss")
            if validation < best_validation:
                best_validation, best_step = validation, step
                best_state, best_adapter = cpu_state(merged_model(model)), adapter_state(model)
                save_best()
            log({"step": step, "validation_loss": validation,
                 "best_step": best_step, "best_validation_loss": best_validation})
            atomic_save(output / "resume.pt", {
                "model": cpu_state(model), "config": config, "iteration": step,
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "torch_rng": torch.get_rng_state(), "elapsed_seconds": elapsed(),
                "best_validation": best_validation, "best_step": best_step,
                "best_model": best_state, "best_adapter": best_adapter,
                "initial_training": initial_training, "initial_validation": initial_validation,
                "next_step_size": next_step_size, "line_search_forward_passes": line_passes,
            })
    if any(not torch.equal(value, dict(model.named_parameters())[key].detach()) for key, value in frozen.items()):
        raise AssertionError("Frozen foundation weights changed")
    if sha256(args.base) != base_sha:
        raise AssertionError("Base checkpoint was modified")
    final_model = merged_model(model).eval()
    check_x = batches[0][0][:2]
    model.eval()
    with torch.no_grad():
        merge_error = float((model(check_x) - final_model(check_x)).abs().max())
    if merge_error > 5e-4:
        raise AssertionError(f"Dense export differs from adapter inference: {merge_error}")
    atomic_save(output / "last-merged.pt", {"model": cpu_state(final_model), "config": config,
                                           "iteration": args.steps, "merged": True})
    atomic_save(output / "last-adapter.pt", {"adapter": adapter_state(model), "config": config,
                                            "iteration": args.steps, "base_checkpoint_sha256": base_sha})
    summary = {
        "method": "genlora", "arm": name, "rank": args.rank, "steps": args.steps, "seed": args.seed,
        "optimizer": optimizer_name, "initialization": config["fine_tuning"]["initialization"],
        "base_parameters": sum(parameter.numel() for parameter in final_model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "initial_training_answer_loss": initial_training,
        "final_training_answer_loss": full_objective(model, batches),
        "initial_validation_answer_loss": initial_validation,
        "best_validation_answer_loss": best_validation, "best_step": best_step,
        "final_validation_answer_loss": evaluate_loss(model, valid, args.micro_batch_size, pad_id),
        "answer_tokens_seen": args.steps * supervised_tokens,
        "gradient_full_data_passes": args.steps, "line_search_forward_passes": line_passes,
        "elapsed_seconds": round(elapsed(), 3), "frozen_base_unchanged": True,
        "merged_max_logit_error": merge_error, "base_checkpoint_sha256": base_sha,
        "initial_model_state_sha256": initial_state_sha,
        "selected_checkpoint_sha256": sha256(output / "checkpoint.pt"),
        "final_checkpoint_sha256": sha256(output / "last-merged.pt"),
        "final_adapter_sha256": sha256(output / "last-adapter.pt"),
        "test_used_for_training_or_selection": False,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps({"completed": name, **summary}), flush=True)
    return summary


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKSPACE / "fine-tuning-runs/rbf-ols-580k-v1")
    parser.add_argument("--base", type=Path, default=WORKSPACE / "training-runs/expanded-580k-v1/pretrain/checkpoint.pt")
    parser.add_argument("--tokenizer", type=Path, default=WORKSPACE / "training-runs/expanded-580k-v1/data")
    parser.add_argument("--corpus", type=Path, default=WORKSPACE / "custom-data/ai-english-variants-v2")
    parser.add_argument("--teacher", type=Path, default=WORKSPACE / "fine-tuning-runs/ai-english-580k-v1/lora-r8/last-adapter.pt")
    parser.add_argument("--reference-run", type=Path, default=WORKSPACE / "fine-tuning-runs/ai-english-580k-v1")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--centers", type=int, default=15)
    parser.add_argument("--candidates", type=int, default=31)
    parser.add_argument("--rcond", type=float, default=1e-3)
    parser.add_argument("--targets", choices=("qkv", "all"), default="all")
    parser.add_argument("--adam-lr", type=float, default=0.0015)
    parser.add_argument("--sd-initial-step", type=float, default=0.01)
    parser.add_argument("--resume-suite", action="store_true")
    return parser


def run_suite(args):
    torch.set_num_threads(args.threads)
    output = args.output
    if output.exists() and any(output.iterdir()) and not args.resume_suite:
        raise FileExistsError("Choose a fresh experiment directory")
    torch.manual_seed(args.seed)
    model, tokenizer, model_config = load_base(args.base, args.tokenizer)
    train, valid, _ = read_data(args, tokenizer, model_config["context_length"])
    teacher = torch.load(args.teacher, map_location="cpu", weights_only=False)
    teacher_config = teacher["config"]
    teacher_adapter = AdapterConfig(**teacher_config["fine_tuning"]["adapters"]["config"])
    if (teacher_adapter.method != "lora" or teacher_adapter.rank != args.rank
            or teacher_adapter.targets != args.targets or teacher_adapter.alpha != args.rank
            or teacher_config["model"] != model_config
            or teacher["base_checkpoint_sha256"] != sha256(args.base)):
        raise ValueError("Teacher must use the same base, rank, scaling, and target layers")
    for split in ("train", "valid"):
        if teacher_config["data"][f"{split}_jsonl_sha256"] != sha256(args.corpus / f"exports/{split}.jsonl"):
            raise ValueError("Teacher used a different corpus split")
    plan = {
        "base": str(args.base.resolve()), "base_sha256": sha256(args.base),
        "tokenizer": str(args.tokenizer.resolve()), "corpus": str(args.corpus.resolve()),
        "data_sha256": {split: sha256(args.corpus / f"exports/{split}.jsonl") for split in ("train", "valid", "test")},
        "teacher": str(args.teacher.resolve()), "teacher_sha256": sha256(args.teacher),
        "teacher_training_steps": teacher["iteration"],
        "reference_run": str(args.reference_run.resolve()),
        "steps": args.steps, "micro_batch_size": args.micro_batch_size, "eval_interval": args.eval_interval,
        "seed": args.seed, "threads": args.threads, "adam_lr": args.adam_lr,
        "sd_initial_step": args.sd_initial_step,
        "adapter": asdict(AdapterConfig("genlora", args.rank, args.groups, args.centers, float(args.rank), args.targets, "ols")),
        "candidates": args.candidates, "rcond": args.rcond,
        "train_examples": len(train), "valid_examples": len(valid),
        "arms": [{"name": name, "basis": basis, "optimizer": optimizer} for name, basis, optimizer in ARMS],
        "probes": [{"id": f"ols-probe-{index+1:02}", "split": "new_development_probe", "prompt": prompt, "response": response}
                   for index, (prompt, response) in enumerate(PROBES)],
        "sources_sha256": {name: sha256(Path(__file__).with_name(name))
                           for name in ("adapters.py", "rbf_ols.py", "descent.py", "rbf_experiment.py")},
        "selection": "minimum_validation_loss; also retain fixed-budget final, chosen before test generation",
        "fairness_notes": ["All arms use full-data token-weighted gradients and equal update/token budgets.",
                           "OLS arms transfer a previously trained LoRA teacher; its training cost is extra.",
                           "OLS vs original initialization does not isolate least squares from teacher transfer.",
                           "Steepest descent has extra training-data forward passes for Armijo line search.",
                           "Historical references have a different batch regime and training budget.",
                           "One seed only; losses and exact match are not general semantic accuracy."],
    }
    if args.resume_suite:
        if json.loads((output / "plan.json").read_text(encoding="utf-8")) != plan:
            raise ValueError("Resume suite requires its original inputs, code, and plan")
        initialized = torch.load(output / "initial-adapter.pt", map_location="cpu", weights_only=False)
        initialization = initialized["adapter"]
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "plan.json", plan)
        attach_adapters(model, AdapterConfig("genlora", args.rank, args.groups, args.centers,
                                            float(args.rank), args.targets, "ols"))
        before_latents = {name: value.detach().clone() for name, value in model.named_parameters() if name.endswith(".latent")}
        started = time.perf_counter()
        report = initialize_from_lora(model, teacher["adapter"], args.candidates, args.rcond)
        if any(not torch.equal(value, dict(model.named_parameters())[name]) for name, value in before_latents.items()):
            raise AssertionError("OLS initialization modified latent coordinates")
        report["elapsed_seconds"] = time.perf_counter() - started
        initialization = adapter_state(model)
        report["adapter_state_sha256"] = state_digest(initialization)
        write_json(output / "initialization-report.json", report)
        atomic_save(output / "initial-adapter.pt", {"adapter": initialization, "plan": plan})
        print(json.dumps({"OLS_initialized": True, "relative_update_error": report["relative_update_frobenius_error"],
                          "seconds": report["elapsed_seconds"]}), flush=True)
    del model, teacher
    results = {}
    for name, basis, optimizer_name in ARMS:
        if sha256(args.teacher) != plan["teacher_sha256"] or sha256(args.base) != plan["base_sha256"]:
            raise ValueError("Teacher or base checkpoint changed during the experiment")
        for split, expected in plan["data_sha256"].items():
            if sha256(args.corpus / f"exports/{split}.jsonl") != expected:
                raise ValueError("Corpus changed during the experiment")
        summary_path = output / name / "summary.json"
        if args.resume_suite and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            for file, key in (("last-merged.pt", "final_checkpoint_sha256"), ("last-adapter.pt", "final_adapter_sha256"),
                              ("checkpoint.pt", "selected_checkpoint_sha256")):
                if sha256(output / name / file) != summary[key]:
                    raise ValueError("A completed experiment checkpoint changed")
        else:
            resume = output / name / "resume.pt"
            summary = run_arm(args, name, basis, optimizer_name, initialization if basis == "ols" else None,
                              resume if args.resume_suite and resume.is_file() else None)
        results[name] = summary
        write_json(output / "summaries.json", results)
    if results["ols-adamw"]["initial_model_state_sha256"] != results["ols-steepest"]["initial_model_state_sha256"]:
        raise AssertionError("Optimizer comparison did not start from identical OLS weights")
    print(json.dumps({"suite_completed": str(output)}), flush=True)
    return results


if __name__ == "__main__":
    run_suite(make_parser().parse_args())
