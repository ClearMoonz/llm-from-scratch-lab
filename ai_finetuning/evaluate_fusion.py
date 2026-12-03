"""Evaluate the finished fusion model and unchanged v3 on fresh wording tests."""

import argparse
import json
from pathlib import Path

import torch

from . import WORKSPACE
from .data import load_examples
from .quality_rules import normalize
from .train import load_base, sha256, write_json
from .train_quality import generate_evaluation


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(run):
    if (run / "review.json").is_file() and read(run / "review.json").get("review_completed"):
        raise FileExistsError("Completed reviews are preserved; create a fresh run")
    plan, summary = read(run / "plan.json"), read(run / "summary.json")
    if not summary["training_finished"] or not summary["all_components_contributed"]:
        raise ValueError("Every declared fusion stage must finish first")
    if summary["selected_validation_rubric_passed"] < 80:
        write_json(run / "acceptance.json", {"passed": False, "review_completed": False,
                                             "reason": "validation_did_not_qualify", "test_labels_opened": False})
        print(json.dumps({"validation_did_not_qualify": summary["selected_validation_rubric_passed"], "test_still_sealed": True}), flush=True)
        return None
    if sha256(run / "checkpoint.pt") != summary["selected_checkpoint_sha256"]:
        raise ValueError("Selected fusion checkpoint changed")
    base, corpus, tokenizer_dir = [Path(plan[n]) for n in ("base", "corpus", "tokenizer")]
    if sha256(base) != summary["base_checkpoint_sha256"]:
        raise ValueError("V3 reference checkpoint changed")
    for name, file in plan["config"]["data"]["files"].items():
        if sha256(corpus / "exports" / name) != file["sha256"]:
            raise ValueError("Fusion split changed after preregistration")
    torch.set_num_threads(plan["config"]["train"]["threads"])
    model, tokenizer, config = load_base(run / "checkpoint.pt", tokenizer_dir)
    rows = {s: load_examples(corpus / f"exports/{s}.jsonl", tokenizer, config["context_length"])
            for s in ("train", "valid", "test", "regression")}
    if len(rows["test"]) != 100 or len(rows["regression"]) != 13:
        raise ValueError("Declared final protocol requires 100 fresh questions and 13 known regressions")
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if {normalize(r["prompt"]) for r in rows[left]} & {normalize(r["prompt"]) for r in rows[right]}:
            raise ValueError("Evaluation overlaps another split")
    candidate = {s: generate_evaluation(model, tokenizer, rows[s]) for s in ("test", "regression")}
    evaluation = {"selected_checkpoint_sha256": summary["selected_checkpoint_sha256"],
                  "base_checkpoint_sha256": summary["base_checkpoint_sha256"], "candidate": candidate,
                  "test_used_for_training_or_selection": False,
                  "scope": "Same 32 known answer intents; newly authored wording families, not unseen knowledge.",
                  "causal_limit": "Additional data and training differ from unchanged v3; no isolated algorithm-superiority claim."}
    write_json(run / "evaluation.json", evaluation)
    write_json(run / "acceptance.json", {"passed": False, "review_completed": False,
                                         "reason": "awaiting_content_review", "test_labels_opened": True,
                                         "test_examples": 100, "regression_passes": candidate["regression"]["passed"],
                                         "preliminary_test_rubric_passes": candidate["test"]["passed"],
                                         "selected_checkpoint_sha256": summary["selected_checkpoint_sha256"],
                                         "minimum_test_passes": 80, "required_regression_passes": 13,
                                         "keep_v3_as_default": True})
    write_json(run / "review.json", {"review_completed": False, "reviewer": None,
                                     "protocol": "Inspect all raw candidate answers for relevance, correctness and short readable English; keyword matches alone are insufficient.",
                                     "records": [{"id": r["id"], "intent": r["intent"], "prompt": r["prompt"],
                                                  "reference": r["reference"], "text": r["text"],
                                                  "rubric_passed": r["grade"]["passed"], "accepted": None, "reason": ""}
                                                 for r in candidate["test"]["records"]],
                                     "regression_records": [{"id": r["id"], "prompt": r["prompt"], "text": r["text"],
                                                             "accepted": None, "reason": ""}
                                                            for r in candidate["regression"]["records"]]})
    original, original_tokenizer, _ = load_base(base, tokenizer_dir)
    evaluation["reference_v3"] = {s: generate_evaluation(original, original_tokenizer, rows[s]) for s in ("test", "regression")}
    write_json(run / "evaluation.json", evaluation)
    print(json.dumps({"fusion_test_rubric_passed": candidate["test"]["passed"],
                      "v3_test_rubric_passed": evaluation["reference_v3"]["test"]["passed"],
                      "fusion_regression_passed": candidate["regression"]["passed"],
                      "content_review_required": True}), flush=True)
    return evaluation


def finalize_review(run):
    review, evaluation, summary = [read(run / name) for name in ("review.json", "evaluation.json", "summary.json")]
    if review.get("review_completed") is not True or not review.get("reviewer"):
        raise ValueError("An attributed completed content review is required")
    for key, source, count in (("records", "test", 100), ("regression_records", "regression", 13)):
        raw = {r["id"]: r for r in evaluation["candidate"][source]["records"]}
        if len(raw) != count or len(review[key]) != count or {r["id"] for r in review[key]} != set(raw):
            raise ValueError("Review must include every unique measured response")
        for r in review[key]:
            measured = raw[r["id"]]
            if type(r["accepted"]) is not bool or not r["reason"] or r["text"] != measured["text"]:
                raise ValueError("Review must explicitly assess the unchanged raw response")
            if r["accepted"] and (not measured["text"].strip() or measured["reason"] != "eos"):
                raise ValueError("Accepted answers must be nonempty and naturally finished")
    digest = sha256(run / "checkpoint.pt")
    if digest != evaluation["selected_checkpoint_sha256"] or digest != summary["selected_checkpoint_sha256"]:
        raise ValueError("Reviewed weights changed")
    count = sum(r["accepted"] for r in review["records"])
    regressions = sum(r["accepted"] for r in review["regression_records"])
    acceptance = {"passed": count >= 80 and regressions == 13 and summary["all_components_contributed"],
                  "review_completed": True, "reviewer": review["reviewer"], "review_sha256": sha256(run / "review.json"),
                  "review_accepted_test_answers": count, "test_examples": 100, "regression_passes": regressions,
                  "preliminary_test_rubric_passes": evaluation["candidate"]["test"]["passed"],
                  "minimum_test_passes": 80, "required_regression_passes": 13,
                  "selected_checkpoint_sha256": digest, "keep_v3_as_default": True,
                  "reason": "scoped_acceptance_met" if count >= 80 and regressions == 13 else "scoped_acceptance_not_met"}
    write_json(run / "acceptance.json", acceptance)
    return acceptance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=WORKSPACE / "fine-tuning-runs/ai-fusion-v1")
    parser.add_argument("--finalize-review", action="store_true")
    args = parser.parse_args()
    if args.finalize_review:
        print(json.dumps(finalize_review(args.run)), flush=True)
    else:
        evaluate(args.run)
