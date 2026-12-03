"""Open the 100 held-out test questions only after validation selects one model."""

import argparse
import json
from pathlib import Path

import torch

from . import WORKSPACE
from .data import evaluate_loss, load_examples
from .quality_rules import normalize
from .train import load_base, sha256, write_json
from .train_quality import generate_evaluation


def evaluate_quality(run, reference=None):
    review_file = run / "review.json"
    if review_file.is_file() and json.loads(review_file.read_text(encoding="utf-8")).get("review_completed"):
        raise FileExistsError("Completed content reviews are preserved; use a fresh run for a new evaluation")
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    config = plan["config"]
    if not summary["training_finished"]:
        raise ValueError("Training must finish before final evaluation")
    if summary["selected_validation_rubric_passed"] < 80:
        write_json(run / "acceptance.json", {"passed": False, "review_completed": False,
                                             "reason": "validation_did_not_qualify", "test_labels_opened": False})
        print(json.dumps({"test_still_sealed": True, "validation_passed": summary["selected_validation_rubric_passed"]}), flush=True)
        return None
    path = run / "checkpoint.pt"
    if sha256(path) != summary["selected_checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed")
    corpus, tokenizer_dir = Path(plan["corpus"]), Path(plan["tokenizer"])
    for name, expected in config["data"]["files"].items():
        if sha256(corpus / "exports" / name) != expected["sha256"]:
            raise ValueError("A data split changed after preregistration")
    torch.set_num_threads(config["train"]["threads"])
    model, tokenizer, model_config = load_base(path, tokenizer_dir)
    rows = {split: load_examples(corpus / "exports" / f"{split}.jsonl", tokenizer, model_config["context_length"])
            for split in ("train", "valid", "test", "regression")}
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if {normalize(row["prompt"]) for row in rows[left]} & {normalize(row["prompt"]) for row in rows[right]}:
            raise ValueError("Evaluation includes a case/punctuation-normalized duplicate")
    if len(rows["test"]) != 100 or len(rows["regression"]) != 8:
        raise ValueError("The declared acceptance protocol requires 100 test and 8 regression questions")
    test = generate_evaluation(model, tokenizer, rows["test"])
    regression = generate_evaluation(model, tokenizer, rows["regression"])
    pad = tokenizer.byte_to_id[b"<|endoftext|>"]
    evaluation = {
        "selected_checkpoint_sha256": summary["selected_checkpoint_sha256"],
        "selected_step": summary["best_step"], "selection": config["fine_tuning"]["selection"],
        "test_used_for_training_or_selection": False, "single_seed": config["train"]["seed"],
        "scope": "27 known AI concepts plus greetings; held-out wording families, not general chat or unseen knowledge",
        "candidate": {"test": test, "regression": regression,
                      "test_answer_loss": evaluate_loss(model, rows["test"], 16, pad)},
    }
    write_json(run / "evaluation.json", evaluation)
    write_json(run / "review.json", {
        "protocol": "Review every selected-model test response for relevance, factual correctness, and short readable English.",
        "reviewer": None, "review_completed": False,
        "records": [{"id": row["id"], "intent": row["intent"], "prompt": row["prompt"],
                     "reference": row["reference"], "text": row["text"],
                     "rubric_passed": row["grade"]["passed"], "accepted": None, "reason": ""}
                    for row in test["records"]]})
    write_json(run / "acceptance.json", {
        "passed": False, "review_completed": False, "test_labels_opened": True,
        "reason": "awaiting_content_review", "preliminary_test_rubric_passes": test["passed"],
        "test_examples": test["total"], "regression_passes": regression["passed"],
        "selected_checkpoint_sha256": summary["selected_checkpoint_sha256"],
        "minimum_test_passes": 80, "required_regression_passes": 8})
    if reference is not None:
        old, old_tokenizer, _ = load_base(reference, tokenizer_dir)
        evaluation["reference"] = {"checkpoint": str(reference.resolve()), "sha256": sha256(reference),
                                   "test": generate_evaluation(old, old_tokenizer, rows["test"]),
                                   "regression": generate_evaluation(old, old_tokenizer, rows["regression"])}
        write_json(run / "evaluation.json", evaluation)
    print(json.dumps({"evaluation_completed": str(run), "selected_test_passed": test["passed"],
                      "test_examples": test["total"], "regression_passed": regression["passed"],
                      "review_required": True}), flush=True)
    return evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=WORKSPACE / "fine-tuning-runs/ai-short-english-v3")
    parser.add_argument("--reference", type=Path,
                        default=WORKSPACE / "fine-tuning-runs/ai-english-580k-v1/full/last-merged.pt")
    args = parser.parse_args()
    evaluate_quality(args.run, args.reference)
