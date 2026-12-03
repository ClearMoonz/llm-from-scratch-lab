"""Scan depth, ablate components, and repeat promising settings with fixed rules."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch
from cs336_basics.tokenizer import Tokenizer

from .. import WORKSPACE
from ..common import (
    cpu_state,
    digest_file,
    read_json,
    save_torch,
    state_digest,
    verify_files,
    write_json,
)
from ..model import HopfieldTransformerLM
from ..run_pilot import make_parser, prepare_plan

VARIANTS = {"standard": {"attention_type": "standard", "alpha": 0.0, "beta": 0.0},
            "ema_only": {"attention_type": "hopfield", "alpha": 0.0, "beta": 0.5},
            "skip_only": {"attention_type": "hopfield", "alpha": 0.5, "beta": 0.0},
            "hopfield": {"attention_type": "hopfield", "alpha": 0.5, "beta": 0.5}}
RULES = {"depth_selection": "max baseline-minus-Hopfield near-one cosine fraction when baseline >=0.10; otherwise smallest depth",
         "collapse_screen_fraction": 0.10, "collapse_screen_is_not_formal_definition": True,
         "repeat_minimum_ce_improvement": 0.02, "repeat_maximum_cosine_fraction_worsening": 0.01,
         "repeat_steps": 3000, "repeat_seeds": [42, 43, 44],
         "repeat_candidate": "lowest story validation CE among nonstandard ablations satisfying both screening thresholds",
         "repeat_data_seeds": "314159 + initialization_seed - 42; paired within each seed",
         "independent_test": "not present; all scores remain validation, do not call this final test performance"}


def prepare(output, depths, steps=500, seed=42, variants=None, tiny=False):
    output = Path(output).resolve()
    variants = variants or list(VARIANTS)
    requested = {"depths": depths, "steps": steps, "seed": seed, "variants": variants, "tiny": tiny}
    if (output / "plan.json").is_file():
        saved = read_json(output / "plan.json")
        if saved.get("followup_request") != requested or saved["screening_rules"] != RULES:
            raise ValueError("Existing follow-up belongs to another declared experiment")
        verify_files(saved["frozen_files"])
        for initial in saved["initials"].values():
            if digest_file(output / initial["file"]) != initial["file_sha256"]:
                raise ValueError("Shared initial weights changed")
        return saved
    args = make_parser().parse_args(["--output", str(output), "--depths", *map(str, depths), "--steps", str(steps)])
    if tiny:
        args.width, args.context, args.batch_size, args.eval_batches, args.eval_interval = 8, 8, 2, 1, 1
    plan = prepare_plan(args)
    plan["variants"] = {name: VARIANTS[name] for name in variants}
    plan["followup_request"], plan["screening_rules"] = requested, RULES
    plan["train"].update(seed=seed, data_seed=314159 + seed - 42, warmup_steps=min(300, max(1, steps // 10)))
    plan["protocol"]["scope"] = "depth/component follow-up; fixed-budget, validation-only; independent of frozen v1 artifacts"
    plan["protocol"]["primary_endpoint"] = "story validation CE at fixed last step; no best-step substitution"
    probe_count = 4 if tiny else 32
    available = plan["data"]["valid_tokens"] // (args.context + 1)
    required = len(plan["data"]["validation_starts"]) + probe_count
    order = torch.randperm(available, generator=torch.Generator().manual_seed(20261027))[:required].tolist()
    plan["data"]["probe_starts"] = [i * (args.context + 1) for i in order[-probe_count:]]
    for depth in depths:
        torch.manual_seed(seed)
        model = HopfieldTransformerLM(**plan["model"], num_layers=depth)
        state = cpu_state(model)
        info = plan["initials"][str(depth)]
        save_torch(output / info["file"], {"model": state, "config": {"model": {**plan["model"], "num_layers": depth}}, "seed": seed})
        info.update(file_sha256=digest_file(output / info["file"]), tensor_sha256=state_digest(state))
    metadata = read_json(Path(plan["data"]["directory"]) / "metadata.json")
    provenance = metadata["provenance"]
    exports = next((p for p in (WORKSPACE / "custom-data").glob("*/exports")
                    if digest_file(p / "train.jsonl") == provenance["ai_train_sha256"]
                    and digest_file(p / "valid.jsonl") == provenance["ai_valid_sha256"]), None)
    if exports is None:
        raise ValueError("Cannot find the original held-out AI split")
    train_rows, valid_rows = [read_rows(exports / f"{name}.jsonl") for name in ("train", "valid")]
    if {r["group_id"] for r in train_rows} & {r["group_id"] for r in valid_rows}:
        raise ValueError("AI train/validation group leakage")
    manifest = read_json(exports / "manifest.json")
    tokenizer = Tokenizer.from_files(Path(plan["data"]["directory"]) / "vocab.json",
                                     Path(plan["data"]["directory"]) / "merges.json", ["<|endoftext|>"])
    sequences = [tokenizer.encode(manifest["template"].format(**row)) for row in valid_rows]
    if tiny:
        sequences = [s[:args.context] for s in sequences[:2]]
    if any(not 2 <= len(s) <= args.context + 1 for s in sequences):
        raise ValueError("AI validation sequence exceeds this context")
    plan["ai_validation"] = {"source": str(exports), "examples": len(sequences),
                             "groups": len({r["group_id"] for r in valid_rows}), "sequences": sequences,
                             "training_split_disjoint_by_group": True, "used_for_training": False,
                             "aggregation": "AI and story metrics are reported separately; AI has shorter sequences"}
    training_sources = [Path(__file__).with_name(name) for name in ("__init__.py", "probe.py", "train.py", "run.py")]
    for path in [*training_sources, *(exports / name for name in ("train.jsonl", "valid.jsonl", "manifest.json"))]:
        plan["frozen_files"][str(path.resolve())] = digest_file(path)
    write_json(output / "plan.json", plan)
    return plan


def read_rows(path):
    import json
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def execute(module, *args):
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], cwd=WORKSPACE, check=True, creationflags=flags)


def arm(root, depth, variant):
    return read_json(root / f"depth-{depth}/{variant}/summary.json")


def features(root, depth, variant):
    return read_json(root / f"depth-{depth}/{variant}/final-features.json")[-1]


def select_depth(root, depths):
    eligible = [d for d in depths if features(root, d, "standard")["cosine_above_099"] >= RULES["collapse_screen_fraction"]]
    if not eligible:
        return min(depths), "No baseline passed the exploratory near-one cosine screen; use the cheaper depth"
    selected = max(eligible, key=lambda d: features(root, d, "standard")["cosine_above_099"]
                   - features(root, d, "hopfield")["cosine_above_099"])
    return selected, "Largest reduction of near-one cosine fraction among screened baselines"


def select_candidate(root, depth):
    baseline = arm(root, depth, "standard")["final_validation_loss"]
    baseline_cosine = features(root, depth, "standard")["cosine_above_099"]
    records = []
    for variant in ("ema_only", "skip_only", "hopfield"):
        improvement = baseline - arm(root, depth, variant)["final_validation_loss"]
        worsening = features(root, depth, variant)["cosine_above_099"] - baseline_cosine
        records.append({"variant": variant, "ce_improvement": improvement, "cosine_fraction_worsening": worsening,
                        "eligible": improvement >= RULES["repeat_minimum_ce_improvement"]
                        and worsening <= RULES["repeat_maximum_cosine_fraction_worsening"]})
    eligible = [r for r in records if r["eligible"]]
    return (max(eligible, key=lambda r: r["ce_improvement"])["variant"] if eligible else None), records


def compare(root, pairs):
    plan = read_json(root / "plan.json")
    summaries = [arm(root, d, v) for d, v in pairs]
    if any(s["steps"] != plan["train"]["steps"] or s["tokens_seen"] != plan["train"]["steps"]
           * plan["train"]["batch_size"] * plan["model"]["context_length"] for s in summaries):
        raise AssertionError("Fixed budgets differ")
    if len({s["batch_trace_sha256"] for s in summaries}) != 1:
        raise AssertionError("Training batches differ")
    for depth in {s["depth"] for s in summaries}:
        selected = [s for s in summaries if s["depth"] == depth]
        if len({s["initial_tensor_sha256"] for s in selected}) != 1 or len({s["parameters"] for s in selected}) != 1:
            raise AssertionError("Paired weights or parameter counts differ")
    protected = read_json(root / "protected-files.json")
    verify_files(protected)
    verify_files(plan["frozen_files"])
    write_json(root / "comparison.json", {"completed": True, "arms": summaries,
                "paired_initialization_verified": True, "same_training_batches_verified": True,
                "same_validation_windows_verified": True, "old_weight_files_unchanged": len(protected),
                "sources_and_data_unchanged": True, "independent_test_set": False})


def main(output):
    root = Path(output).resolve()
    plan = prepare(root, [16, 32])
    scan_pairs = [(d, v) for d in plan["depths"] for v in ("standard", "hopfield")]
    for depth, variant in scan_pairs:
        execute("hopfield_experiments.followup.train", "--plan", root / "plan.json", "--depth", depth, "--variant", variant, "--resume")
    selected, reason = select_depth(root, plan["depths"])
    write_json(root / "depth-selection.json", {"selected_depth": selected, "reason": reason, "rules": RULES})
    for variant in ("ema_only", "skip_only"):
        execute("hopfield_experiments.followup.train", "--plan", root / "plan.json", "--depth", selected, "--variant", variant, "--resume")
    compare(root, [*scan_pairs, (selected, "ema_only"), (selected, "skip_only")])
    candidate, candidates = select_candidate(root, selected)
    write_json(root / "repeat-decision.json", {"candidate": candidate, "screen": candidates,
                "repeat_started": candidate is not None, "rules": RULES})
    if candidate is not None:
        for seed in RULES["repeat_seeds"]:
            repeat = root / f"repeats/seed-{seed}"
            prepare(repeat, [selected], steps=RULES["repeat_steps"], seed=seed, variants=["standard", candidate])
            for variant in ("standard", candidate):
                execute("hopfield_experiments.followup.train", "--plan", repeat / "plan.json", "--depth", selected, "--variant", variant, "--resume")
            compare(repeat, [(selected, "standard"), (selected, candidate)])
            execute("hopfield_experiments.verify_results", "--run", repeat)
    execute("hopfield_experiments.verify_results", "--run", root)
    print({"followup_completed": str(root), "selected_depth": selected, "repeat_candidate": candidate}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKSPACE / "training-runs/hopfield-depth-v2")
    main(parser.parse_args().output)
