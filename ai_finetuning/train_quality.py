"""Train one CPU short-English model; select on held-out generated answers."""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch

from . import PROMPT_FORMAT, SPECIAL, WORKSPACE
from .data import answer_loss, evaluate_loss, load_examples, make_batch
from .inference import sample_answer
from .quality_rules import grade_answer, normalize
from .train import atomic_save, cpu_state, load_base, sha256, write_json


def generate_evaluation(model, tokenizer, rows):
    records = []
    for row in rows:
        sample = sample_answer(model, tokenizer, row["prompt"], max_new_tokens=64, temperature=0.0, seed=43)
        grade = grade_answer(sample["text"], row["rubric"])
        passed = bool(grade["passed"] and sample["reason"] == "eos")
        records.append({"id": row["id"], "intent": row["intent"], "split": row["split"],
                        "prompt": row["prompt"], "reference": row["response"], **sample,
                        "rubric": row["rubric"], "grade": {**grade, "passed": passed}})
    return {"passed": sum(record["grade"]["passed"] for record in records), "total": len(records),
            "empty": sum(not record["text"] for record in records),
            "notes": "Offline phrase rubrics allow some synonyms, but are not a general semantic judge.",
            "records": records}


def balanced_indices(groups, batch_size, rng):
    names = list(groups)
    chosen = torch.randint(len(names), (batch_size,), generator=rng).tolist()
    return [groups[names[index]][int(torch.randint(len(groups[names[index]]), (), generator=rng))] for index in chosen]


def train_quality(args):
    if min(args.steps, args.batch_size, args.eval_interval, args.generation_interval, args.patience, args.threads) < 1:
        raise ValueError("Training budgets must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if args.min_steps < 0:
        raise ValueError("Minimum steps must be nonnegative")
    if args.generation_interval % args.eval_interval:
        raise ValueError("Generation interval must be a multiple of evaluation interval")
    output = args.output
    if output.exists() and any(output.iterdir()) and args.resume is None:
        raise FileExistsError("Choose a fresh run; old checkpoints are preserved")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model, tokenizer, model_config = load_base(args.base, args.tokenizer)
    base_sha = sha256(args.base)
    exports = args.corpus / "exports"
    manifest = json.loads((exports / "manifest.json").read_text(encoding="utf-8"))
    # Test contents are not read by this training module, even for early stopping.
    for split in ("train", "valid"):
        if sha256(exports / f"{split}.jsonl") != manifest["files"][f"{split}.jsonl"]["sha256"]:
            raise ValueError("Corpus snapshot changed")
    if sha256(args.corpus / "catalog.json") != manifest["catalog_sha256"]:
        raise ValueError("Editable catalog changed; export a new snapshot")
    for name in ("vocab", "merges"):
        if sha256(args.tokenizer / f"{name}.json") != manifest["tokenizer"][f"{name}_sha256"]:
            raise ValueError("Tokenizer differs from corpus tokenizer")
    train = load_examples(exports / "train.jsonl", tokenizer, model.context_length)
    valid = load_examples(exports / "valid.jsonl", tokenizer, model.context_length)
    if ({row["group_id"] for row in train} & {row["group_id"] for row in valid}
            or {normalize(row["prompt"]) for row in train} & {normalize(row["prompt"]) for row in valid}):
        raise ValueError("Training and held-out wording families overlap")
    if {row["intent"] for row in train} != {row["intent"] for row in valid}:
        raise ValueError("This evaluation requires the same known intents, with unseen wording")
    groups = defaultdict(list)
    for index, row in enumerate(train):
        groups[row["intent"]].append(index)
    pad_id = tokenizer.byte_to_id[SPECIAL.encode()]
    config = {
        "model": model_config,
        "data": {"vocab_sha256": sha256(args.tokenizer / "vocab.json"),
                 "merges_sha256": sha256(args.tokenizer / "merges.json"),
                 "corpus_sha256": manifest["corpus_sha256"], "catalog_sha256": manifest["catalog_sha256"],
                 "files": manifest["files"], "train_examples": len(train), "valid_examples": len(valid),
                 "intents": len(groups), "evaluation_scope": manifest.get("evaluation_scope", "known_concepts_heldout_wording_families")},
        "train": {"steps": args.steps, "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed,
                  "threads": args.threads, "optimizer": "AdamW", "betas": [0.9, 0.95], "weight_decay": 0.01,
                  "warmup_steps": min(100, args.steps // 10), "max_grad_norm": 1.0,
                  "eval_interval": args.eval_interval, "generation_interval": args.generation_interval,
                  "patience": args.patience, "min_steps": args.min_steps,
                  "sampling": "uniform_intent_then_uniform_surface_form", "early_stop_stable_validation_percent": 95},
        "fine_tuning": {"schema_version": 1, "method": "full", "prompt_format": PROMPT_FORMAT,
                        "loss": "answer_and_eos_only", "base_checkpoint_sha256": base_sha,
                        "selection": "maximum_validation_generated_rubric_passes_then_minimum_validation_loss",
                        "test_used_for_training_or_selection": False},
        "acceptance": manifest.get("acceptance", {"minimum_test_passes": 80, "test_examples": 100,
                       "known_regression_examples": 8, "content_review_required": True,
                       "scope": "27 AI concepts and social greetings; single turn short English"}),
        "sources_sha256": {name: sha256(Path(__file__).with_name(name))
                           for name in ("train_quality.py", "quality_rules.py", "data.py", "inference.py")},
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    data_rng = torch.Generator().manual_seed(args.seed)
    start, tokens_seen, prior_seconds = 0, 0, 0.0
    finished, stop_reason = False, "maximum_steps"
    history, bad_checks = [], 0
    started = time.perf_counter()
    if args.resume is not None:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise ValueError("Resume requires the identical base, corpus, code, and settings")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        data_rng.set_state(saved["data_rng"])
        torch.set_rng_state(saved["torch_rng"])
        start, tokens_seen, prior_seconds = saved["iteration"], saved["tokens_seen"], saved["elapsed_seconds"]
        best_state, best_step = saved["best_model"], saved["best_step"]
        best_passed, best_loss = saved["best_passed"], saved["best_loss"]
        initial_loss, initial_passed = saved["initial_loss"], saved["initial_passed"]
        history, bad_checks = saved["history"], saved["bad_checks"]
        finished, stop_reason = saved["training_finished"], saved["stop_reason"]
        completed = start
    else:
        output.mkdir(parents=True, exist_ok=True)
        (output / "validation").mkdir(exist_ok=True)
        write_json(output / "config.json", config)
        write_json(output / "plan.json", {"config": config, "base": str(args.base.resolve()),
                                         "corpus": str(args.corpus.resolve()), "tokenizer": str(args.tokenizer.resolve()),
                                         "test_labels_opened_during_training": False})
        initial_loss = evaluate_loss(model, valid, args.batch_size, pad_id)
        initial_generation = generate_evaluation(model, tokenizer, valid)
        write_json(output / "validation/step-000000.json", initial_generation)
        initial_passed = initial_generation["passed"]
        best_state, best_step = cpu_state(model), 0
        best_passed, best_loss = initial_passed, initial_loss
        history = [initial_passed]
        completed = 0
    if start > args.steps:
        raise ValueError("Resume exceeds the requested budget")
    output.mkdir(parents=True, exist_ok=True)
    (output / "validation").mkdir(exist_ok=True)

    def elapsed():
        return prior_seconds + time.perf_counter() - started

    def log(record):
        record.update(elapsed_seconds=round(elapsed(), 3), answer_tokens_seen=tokens_seen)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def save_best():
        atomic_save(output / "checkpoint.pt", {"model": best_state, "config": config, "iteration": best_step,
                                               "validation_loss": best_loss, "validation_rubric_passed": best_passed,
                                               "merged": True})

    save_best()
    log({"step": start, "resumed": args.resume is not None,
         "initial_validation_loss": initial_loss, "initial_validation_passed": initial_passed,
         "validation_examples": len(valid)})
    running_loss, running_tokens = 0.0, 0
    model.train()
    for iteration in range(start, args.steps) if not finished else ():
        warmup = config["train"]["warmup_steps"]
        if warmup and iteration < warmup:
            lr = args.lr * (iteration + 1) / warmup
        else:
            progress = (iteration - warmup) / max(1, args.steps - warmup - 1)
            lr = args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        indices = balanced_indices(groups, args.batch_size, data_rng)
        x, y = make_batch(train, indices, pad_id)
        optimizer.zero_grad(set_to_none=True)
        loss = answer_loss(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        count = int((y != -100).sum())
        tokens_seen += count
        running_loss += float(loss.detach()) * count
        running_tokens += count
        completed = iteration + 1
        if completed % args.eval_interval == 0 or completed == args.steps:
            validation_loss = evaluate_loss(model, valid, args.batch_size, pad_id)
            if not math.isfinite(validation_loss):
                raise FloatingPointError("Non-finite validation loss")
            record = {"step": completed, "training_loss": running_loss / running_tokens,
                      "validation_loss": validation_loss, "learning_rate": lr, "gradient_norm": float(norm)}
            if completed % args.generation_interval == 0 or completed == args.steps:
                generated = generate_evaluation(model, tokenizer, valid)
                write_json(output / f"validation/step-{completed:06}.json", generated)
                passed = generated["passed"]
                improved_quality = passed > best_passed
                bad_checks = 0 if improved_quality else bad_checks + 1
                history.append(passed)
                if (passed, -validation_loss) > (best_passed, -best_loss):
                    best_passed, best_loss, best_step = passed, validation_loss, completed
                    best_state = cpu_state(model)
                    save_best()
                record.update(validation_passed=passed, validation_examples=len(valid),
                              best_passed=best_passed, best_step=best_step, bad_generation_checks=bad_checks)
                stable = len(history) >= 3 and min(history[-3:]) / len(valid) >= 0.95
                if completed >= args.min_steps and (stable or bad_checks >= args.patience):
                    finished = True
                    stop_reason = "stable_validation_generation" if stable else "validation_generation_patience"
            if completed == args.steps:
                finished = True
            log(record)
            running_loss, running_tokens = 0.0, 0
            atomic_save(output / "resume.pt", {
                "model": cpu_state(model), "optimizer": optimizer.state_dict(), "config": config,
                "iteration": completed, "tokens_seen": tokens_seen, "data_rng": data_rng.get_state(),
                "torch_rng": torch.get_rng_state(), "elapsed_seconds": elapsed(),
                "best_model": best_state, "best_step": best_step, "best_passed": best_passed, "best_loss": best_loss,
                "initial_loss": initial_loss, "initial_passed": initial_passed,
                "history": history, "bad_checks": bad_checks,
                "training_finished": finished, "stop_reason": stop_reason,
            })
            if finished:
                break
    if sha256(args.base) != base_sha:
        raise AssertionError("Original base checkpoint changed")
    atomic_save(output / "last-merged.pt", {"model": cpu_state(model), "config": config,
                                           "iteration": completed, "merged": True})
    summary = {
        "method": "full", "steps": completed, "max_steps": args.steps, "best_step": best_step,
        "base_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "context_length": model.context_length, "seed": args.seed,
        "initial_validation_answer_loss": initial_loss, "initial_validation_rubric_passed": initial_passed,
        "selected_validation_answer_loss": best_loss, "selected_validation_rubric_passed": best_passed,
        "validation_examples": len(valid), "answer_tokens_seen": tokens_seen,
        "elapsed_seconds": round(elapsed(), 3), "stop_reason": stop_reason, "training_finished": finished,
        "base_checkpoint_sha256": base_sha, "selected_checkpoint_sha256": sha256(output / "checkpoint.pt"),
        "final_checkpoint_sha256": sha256(output / "last-merged.pt"),
        "test_used_for_training_or_selection": False,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps({"completed": str(output), **summary}), flush=True)
    return summary


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKSPACE / "fine-tuning-runs/ai-short-english-v3")
    parser.add_argument("--base", type=Path, default=WORKSPACE / "training-runs/expanded-580k-v1/pretrain/checkpoint.pt")
    parser.add_argument("--tokenizer", type=Path, default=WORKSPACE / "training-runs/expanded-580k-v1/data")
    parser.add_argument("--corpus", type=Path, default=WORKSPACE / "custom-data/ai-short-english-v3")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--generation-interval", type=int, default=200)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-steps", type=int, default=800)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    return parser


if __name__ == "__main__":
    train_quality(make_parser().parse_args())
