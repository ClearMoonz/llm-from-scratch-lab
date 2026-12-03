"""One sequential model: v3 -> trained LoRA -> OLS/RBF -> AdamW -> steepest."""

import argparse
import json
import math
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch

from . import SPECIAL, WORKSPACE
from .adapters import AdapterConfig, adapter_state, attach_adapters, merged_model
from .data import answer_loss, evaluate_loss, load_examples, make_batch
from .descent import full_batches, full_objective, steepest_step
from .quality_rules import normalize
from .rbf_experiment import restore_adapter, state_digest
from .rbf_ols import initialize_from_lora
from .train import atomic_save, cpu_state, load_base, sha256, write_json
from .train_quality import balanced_indices, generate_evaluation


def monitor_rows(valid):
    all_forms = {"lora", "lora_expansion", "rbf_expansion", "greeting", "thanks", "farewell"}
    return [r for r in valid if r["intent"] in all_forms or r["id"].endswith("-000")]


def train_stage(model, tokenizer, train, valid, config, output, stage, steps, interval,
                lr, resume=False, descent=False, guards=None):
    """Only positive-update checkpoints are eligible: every final stage contributes."""
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").is_file():
        if not resume:
            raise FileExistsError("Completed stages are preserved")
        result = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        if json.loads((output / "config.json").read_text(encoding="utf-8")) != config:
            raise ValueError("Stage configuration changed")
        if sha256(output / "checkpoint.pt") != result["selected_checkpoint_sha256"]:
            raise ValueError("Selected stage weights changed")
        if sha256(output / "adapter.pt") != result["selected_adapter_sha256"]:
            raise ValueError("Selected stage adapter changed")
        restore_adapter(model, torch.load(output / "adapter.pt", weights_only=False)["adapter"])
        return result
    parameters = [p for p in model.parameters() if p.requires_grad]
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    optimizer = None if descent else torch.optim.AdamW(parameters, lr=lr, betas=(0.9, 0.95), weight_decay=0)
    groups = defaultdict(list)
    for i, row in enumerate(train):
        groups[row["intent"]].append(i)
    rng = torch.Generator().manual_seed(config["train"]["seed"])
    pad = tokenizer.byte_to_id[SPECIAL.encode()]
    batches = full_batches(train, config["train"]["micro_batch_size"], pad) if descent else None
    monitored = monitor_rows(valid)
    guards = guards or []
    completed, prior, tokens_seen, accepted_steps = 0, 0.0, 0, 0
    best_step, best_passed, best_loss = 0, -1, float("inf")
    best_known = -1
    best_state = best_adapter = None
    history, next_step = [], config["train"]["sd_initial_step"]
    initial_digest = state_digest(adapter_state(model))
    started = time.perf_counter()
    saved_path = output / "resume.pt"
    if resume and saved_path.is_file():
        saved = torch.load(saved_path, weights_only=False)
        if saved["config"] != config:
            raise ValueError("Resume requires identical corpus, sources, base and budgets")
        model.load_state_dict(saved["model"])
        if optimizer is not None:
            optimizer.load_state_dict(saved["optimizer"])
        rng.set_state(saved["data_rng"])
        torch.set_rng_state(saved["torch_rng"])
        completed, prior = saved["iteration"], saved["elapsed_seconds"]
        tokens_seen, accepted_steps = saved["tokens_seen"], saved["accepted_steps"]
        best_step, best_passed, best_loss = saved["best_step"], saved["best_passed"], saved["best_loss"]
        best_known = saved["best_known"]
        best_state, best_adapter = saved["best_model"], saved["best_adapter"]
        history, next_step, initial_digest = saved["history"], saved["next_step"], saved["initial_adapter_digest"]
        initial_loss, initial_passed = saved["initial_loss"], saved["initial_passed"]
    else:
        write_json(output / "config.json", config)
        initial_loss = evaluate_loss(model, valid, 16, pad)
        initial = generate_evaluation(model, tokenizer, monitored)
        initial_passed = initial["passed"]
        write_json(output / "initial-validation.json", initial)
        print(json.dumps({"stage": stage, "step": 0, "validation_loss": initial_loss,
                          "monitor_passed": initial_passed, "monitor_total": len(monitored)}), flush=True)

    def elapsed():
        return prior + time.perf_counter() - started

    def log(row):
        row.update(stage=stage, elapsed_seconds=round(elapsed(), 3))
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    model.train()
    for i in range(completed, steps):
        if descent:
            before = full_objective(model, batches, backward=True)
            update = steepest_step(parameters, lambda: full_objective(model, batches), before,
                                   initial_step=next_step, max_trials=20)
            accepted_steps += int(update["accepted"])
            next_step = min(1.0, update["step_size"] * 1.5) if update["accepted"] else 0.1
            tokens_seen += sum(n for _, _, n in batches)
            log({"step": i + 1, "training_loss_before": before, **update})
        else:
            scheduled = lr * min(1.0, (i + 1) / 30) * (0.2 + 0.4 * (1 + math.cos(math.pi * i / max(1, steps - 1))))
            optimizer.param_groups[0]["lr"] = scheduled
            indices = balanced_indices(groups, config["train"]["batch_size"], rng)
            x, y = make_batch(train, indices, pad)
            optimizer.zero_grad(set_to_none=True)
            loss = answer_loss(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite fusion loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
            optimizer.step()
            tokens_seen += int((y != -100).sum())
        completed = i + 1
        check = completed % interval == 0 or completed == steps or (descent and completed == 1)
        if check:
            validation_loss = evaluate_loss(model, valid, 16, pad)
            generated = generate_evaluation(model, tokenizer, monitored)
            known = generate_evaluation(model, tokenizer, guards)["passed"] if guards else 0
            write_json(output / f"validation-{completed:06}.json", generated)
            passed = generated["passed"]
            eligible = not descent or accepted_steps > 0
            score = (known == len(guards), passed, known, -validation_loss)
            previous = (best_known == len(guards), best_passed, best_known, -best_loss)
            if eligible and score > previous:
                best_step, best_passed, best_loss = completed, passed, validation_loss
                best_known = known
                best_state, best_adapter = cpu_state(merged_model(model)), adapter_state(model)
                atomic_save(output / "checkpoint.pt", {"model": best_state, "config": config, "iteration": best_step,
                                                       "merged": True, "validation_loss": best_loss})
                atomic_save(output / "adapter.pt", {"adapter": best_adapter, "config": config, "iteration": best_step,
                                                    "base_checkpoint_sha256": config["fine_tuning"]["base_checkpoint_sha256"]})
            history.append({"step": completed, "monitor_passed": passed, "validation_loss": validation_loss,
                            "known_repair_passed": known, "accepted_descent_steps": accepted_steps})
            log({"step": completed, "validation_loss": validation_loss, "monitor_passed": passed,
                 "monitor_total": len(monitored), "known_repair_passed": known,
                 "best_step": best_step, "best_passed": best_passed})
            atomic_save(saved_path, {"model": cpu_state(model), "config": config, "iteration": completed,
                                    "optimizer": optimizer.state_dict() if optimizer else None,
                                    "data_rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
                                    "elapsed_seconds": elapsed(), "tokens_seen": tokens_seen, "accepted_steps": accepted_steps,
                                    "best_step": best_step, "best_passed": best_passed, "best_loss": best_loss,
                                    "best_known": best_known,
                                    "best_model": best_state, "best_adapter": best_adapter, "history": history,
                                    "next_step": next_step, "initial_loss": initial_loss, "initial_passed": initial_passed,
                                    "initial_adapter_digest": initial_digest})
    if best_adapter is None:
        raise RuntimeError("No trained checkpoint exists; an unchanged initial model cannot count as fusion")
    if any(not torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen):
        raise AssertionError("Frozen base changed")
    final_dense = merged_model(model).eval()
    model.eval()
    x, _ = make_batch(valid, range(min(3, len(valid))), pad)
    with torch.no_grad():
        merge_error = float((model(x) - final_dense(x)).abs().max())
    if merge_error > 5e-4:
        raise AssertionError("Dense export differs from adapter inference")
    atomic_save(output / "last-merged.pt", {"model": cpu_state(final_dense), "config": config,
                                            "iteration": completed, "merged": True})
    atomic_save(output / "last-adapter.pt", {"adapter": adapter_state(model), "config": config,
                                             "base_checkpoint_sha256": config["fine_tuning"]["base_checkpoint_sha256"]})
    restore_adapter(model, best_adapter)
    selected_digest = state_digest(adapter_state(model))
    if selected_digest == initial_digest:
        raise AssertionError("Selected stage has no parameter contribution")
    result = {"stage": stage, "steps": steps, "best_step": best_step, "trainable_parameters": sum(p.numel() for p in parameters),
              "initial_validation_loss": initial_loss, "initial_monitor_passed": initial_passed,
              "selected_validation_loss": best_loss, "selected_monitor_passed": best_passed, "monitor_examples": len(monitored),
              "selected_known_repair_passed": best_known, "known_repair_examples": len(guards),
              "initial_adapter_digest": initial_digest, "selected_adapter_digest": selected_digest,
              "frozen_base_unchanged": True, "merged_max_logit_error": merge_error,
              "accepted_descent_steps": accepted_steps, "accepted_steps_at_selected": next(h["accepted_descent_steps"] for h in history if h["step"] == best_step),
              "answer_tokens_seen": tokens_seen, "elapsed_seconds": round(elapsed(), 3),
              "selected_checkpoint_sha256": sha256(output / "checkpoint.pt"),
              "selected_adapter_sha256": sha256(output / "adapter.pt"), "history": history}
    write_json(output / "summary.json", result)
    print(json.dumps({"stage_completed": stage, **result}), flush=True)
    return result


def run(args):
    if min(args.teacher_steps, args.rbf_steps, args.descent_steps, args.batch_size, args.micro_batch_size,
           args.interval, args.threads) < 1:
        raise ValueError("All training budgets must be positive")
    if any(not math.isfinite(x) or x <= 0 for x in (args.teacher_lr, args.rbf_lr, args.sd_initial_step)):
        raise ValueError("Learning rates must be positive and finite")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError("Choose a fresh fusion run or explicitly resume")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    model, tokenizer, model_config = load_base(args.base, args.tokenizer)
    base_sha = sha256(args.base)
    manifest = json.loads((args.corpus / "exports/manifest.json").read_text(encoding="utf-8"))
    if sha256(args.corpus / "catalog.json") != manifest["catalog_sha256"]:
        raise ValueError("Fusion catalog changed")
    for split in ("train", "valid"):
        if sha256(args.corpus / f"exports/{split}.jsonl") != manifest["files"][f"{split}.jsonl"]["sha256"]:
            raise ValueError("Fusion corpus changed")
    for name in ("vocab", "merges"):
        if sha256(args.tokenizer / f"{name}.json") != manifest["tokenizer"][f"{name}_sha256"]:
            raise ValueError("Tokenizer changed")
    train, valid = [load_examples(args.corpus / f"exports/{s}.jsonl", tokenizer, model.context_length) for s in ("train", "valid")]
    guards = []
    if "regression.jsonl" in manifest["files"]:
        if sha256(args.corpus / "exports/regression.jsonl") != manifest["files"]["regression.jsonl"]["sha256"]:
            raise ValueError("Known repair cases changed")
        guards = load_examples(args.corpus / "exports/regression.jsonl", tokenizer, model.context_length)
    if {normalize(r["prompt"]) for r in train} & {normalize(r["prompt"]) for r in valid}:
        raise ValueError("Training and validation overlap")
    train_config = {k: getattr(args, k) for k in ("teacher_steps", "rbf_steps", "descent_steps", "batch_size",
                                                "micro_batch_size", "teacher_lr", "rbf_lr", "sd_initial_step", "interval", "threads",
                                                "rank", "groups", "centers", "candidates")}
    config = {"model": model_config,
              "data": {"files": manifest["files"], "manifest_sha256": sha256(args.corpus / "exports/manifest.json"),
                       "vocab_sha256": sha256(args.tokenizer / "vocab.json"), "merges_sha256": sha256(args.tokenizer / "merges.json"),
                       "train_examples": len(train), "valid_examples": len(valid), "monitor_ids": [r["id"] for r in monitor_rows(valid)]},
              "train": {**train_config, "seed": 42, "sampling": "balanced_intent", "descent_gradient": "full_train_token_weighted"},
              "fine_tuning": {"method": "genlora", "prompt_format": "short_qa_v1", "base_checkpoint_sha256": base_sha,
                              "selection": "all_known_repairs_pass_first_then_validation_monitor_then_known_count_then_validation_loss_positive_updates_only",
                              "pipeline": ["trained_lora_teacher", "ols_fitted_rbf_low_rank", "adamw", "full_gradient_armijo_steepest"],
                              "test_used_for_training_or_selection": False},
              "acceptance": {"minimum_reviewed_test_passes": 80, "test_examples": 100, "required_known_regressions": 13,
                             "keep_v3_as_default": True, "content_review_required": True},
              "sources_sha256": {n: sha256(Path(__file__).with_name(n)) for n in
                                  ("train_fusion.py", "adapters.py", "rbf_ols.py", "descent.py", "data.py", "inference.py", "quality_rules.py", "train_quality.py")}}
    if (args.output / "plan.json").is_file():
        saved = json.loads((args.output / "plan.json").read_text(encoding="utf-8"))
        if saved["config"] != config:
            raise ValueError("Resume plan differs")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "plan.json", {"config": config, "base": str(args.base.resolve()),
                                          "corpus": str(args.corpus.resolve()), "tokenizer": str(args.tokenizer.resolve()),
                                          "test_labels_opened_during_training": False})
    write_json(args.output / "config.json", config)
    teacher_meta = attach_adapters(model, AdapterConfig("lora", args.rank, args.groups, args.centers, args.rank, "all"))
    teacher_config = {**config, "fine_tuning": {**config["fine_tuning"], "method": "lora", "adapters": teacher_meta}}
    teacher = train_stage(model, tokenizer, train, valid, teacher_config, args.output / "teacher", "lora-teacher",
                          args.teacher_steps, args.interval, args.teacher_lr, args.resume, guards=guards)
    teacher_state = adapter_state(model)
    torch.manual_seed(43)
    model, _, _ = load_base(args.base, args.tokenizer)
    rbf_meta = attach_adapters(model, AdapterConfig("genlora", args.rank, args.groups, args.centers, args.rank, "all", "ols"))
    initialization = initialize_from_lora(model, teacher_state, candidates=args.candidates, rcond=1e-3)
    initialization.update(teacher_adapter_sha256=teacher["selected_adapter_sha256"],
                          base_checkpoint_sha256=base_sha, initialized_adapter_digest=state_digest(adapter_state(model)))
    if (args.output / "initialization.json").is_file():
        saved = json.loads((args.output / "initialization.json").read_text(encoding="utf-8"))
        if saved != initialization:
            raise ValueError("OLS initialization changed across resume")
    write_json(args.output / "initialization.json", initialization)
    atomic_save(args.output / "initial-adapter.pt", {"adapter": adapter_state(model), "config": config,
                                                    "base_checkpoint_sha256": base_sha})
    rbf_config = {**config, "fine_tuning": {**config["fine_tuning"], "adapters": rbf_meta}}
    rbf = train_stage(model, tokenizer, train, valid, rbf_config, args.output / "rbf", "rbf-adamw",
                      args.rbf_steps, args.interval, args.rbf_lr, args.resume, guards=guards)
    sd = train_stage(model, tokenizer, train, valid, rbf_config, args.output / "descent", "rbf-steepest",
                     args.descent_steps, 3, 0, args.resume, descent=True, guards=guards)
    if not sd["accepted_steps_at_selected"] or any(not s["best_step"] for s in (teacher, rbf, sd)):
        raise AssertionError("Every claimed training stage must contribute to the exported model")
    if sha256(args.base) != base_sha:
        raise AssertionError("V3 base file changed")
    for source, expected in config["sources_sha256"].items():
        if sha256(Path(__file__).with_name(source)) != expected:
            raise AssertionError("Training sources changed during the run")
    for source, target in (("descent/checkpoint.pt", "checkpoint.pt"), ("descent/adapter.pt", "adapter.pt"),
                           ("descent/last-merged.pt", "last-merged.pt")):
        shutil.copyfile(args.output / source, args.output / target)
    full_valid = generate_evaluation(model, tokenizer, valid)
    write_json(args.output / "validation.json", full_valid)
    summary = {"training_finished": True, "method": "genlora", "base_parameters": sum(p.numel() for p in merged_model(model).parameters()),
               "trainable_parameters": rbf["trainable_parameters"], "context_length": model.context_length,
               "best_step": sd["best_step"], "stages": {"teacher": teacher, "rbf": rbf, "descent": sd},
               "components": config["fine_tuning"]["pipeline"], "all_components_contributed": True,
               "selected_validation_rubric_passed": full_valid["passed"], "validation_examples": len(valid),
               "base_checkpoint_sha256": base_sha, "selected_checkpoint_sha256": sha256(args.output / "checkpoint.pt"),
               "selected_adapter_sha256": sha256(args.output / "adapter.pt"), "frozen_base_unchanged": True,
               "test_used_for_training_or_selection": False,
               "elapsed_seconds": round(sum(s["elapsed_seconds"] for s in (teacher, rbf, sd)), 3)}
    write_json(args.output / "summary.json", summary)
    print(json.dumps({"fusion_completed": str(args.output), "validation_passed": full_valid["passed"]}), flush=True)
    return summary


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=WORKSPACE / "fine-tuning-runs/ai-short-english-v3/checkpoint.pt")
    parser.add_argument("--tokenizer", type=Path, default=WORKSPACE / "training-runs/expanded-580k-v1/data")
    parser.add_argument("--corpus", type=Path, default=WORKSPACE / "custom-data/ai-fusion-v1")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "fine-tuning-runs/ai-fusion-v1")
    parser.add_argument("--teacher-steps", type=int, default=600)
    parser.add_argument("--rbf-steps", type=int, default=400)
    parser.add_argument("--descent-steps", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--teacher-lr", type=float, default=0.0003)
    parser.add_argument("--rbf-lr", type=float, default=0.0005)
    parser.add_argument("--sd-initial-step", type=float, default=0.1)
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--centers", type=int, default=15)
    parser.add_argument("--candidates", type=int, default=31)
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    run(make_parser().parse_args())
