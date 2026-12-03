"""Build editable short-English QA with held-out wording families and sealed tests."""

import argparse
import json
from collections import Counter
from pathlib import Path

from cs336_basics.tokenizer import Tokenizer

from . import SPECIAL, WORKSPACE, question_prompt
from .quality_catalog import (
    SOCIAL,
    SOURCES,
    TEST_DEFINITIONS,
    TEST_EXPANSIONS,
    TOPICS,
    TRAIN_DEFINITIONS,
    TRAIN_EXPANSIONS,
    VALID_DEFINITIONS,
    VALID_EXPANSIONS,
)
from .quality_rules import grade_answer, normalize
from .train import sha256, write_json

EXTRAS = {
    "valid": {"greeting": "hello, good evening to you", "lora": "Summarize what LoRA changes in a model.",
              "lora_expansion": "Please give the unabbreviated name of LoRA.",
              "rbf_expansion": "Give RBF as a full English phrase."},
    "test": {"greeting": "hello, how are things?", "lora": "In plain words, what does LoRA do?",
             "lora_expansion": "Expand the abbreviation LoRA.",
             "rbf_expansion": "Which words form the abbreviation RBF?"},
}
REGRESSIONS = [
    ("hello", "greeting"), ("HELLO", "greeting"), ("hi", "greeting"), ("thanks", "thanks"),
    ("what is lora", "lora"), ("What is LoRA?", "lora"),
    ("what does lora stand for", "lora_expansion"), ("What does RBF stand for?", "rbf_expansion"),
]


def default_catalog():
    return {
        "schema_version": 1, "topics": TOPICS, "social_prompts": SOCIAL, "extra_prompts": EXTRAS,
        "templates": {
            "definition": {"train": TRAIN_DEFINITIONS, "valid": VALID_DEFINITIONS, "test": TEST_DEFINITIONS},
            "expansion": {"train": TRAIN_EXPANSIONS, "valid": VALID_EXPANSIONS, "test": TEST_EXPANSIONS}},
        "sources": SOURCES,
        "notes": ["Newly authored facts, questions and short answers; no benchmark answers copied.",
                  "Known concepts with held-out wording families, not unseen-knowledge evaluation.",
                  "Case/punctuation variants stay in their original training family and are counted separately from semantic diversity.",
                  "Regressions are known repair cases and never included in the 100 test score."],
    }


def make_row(topic, prompt, split, family, index):
    return {"id": f"v3-{split}-{topic['id']}-{index:03}", "split": split,
            "intent": topic["id"], "topic": topic["id"], "group_id": f"{topic['id']}/{split}/{family}",
            "prompt_family": family, "prompt": prompt, "response": topic["answer"],
            "rubric": topic["rubric"], "source_ids": topic["source_ids"]}


def build_rows(catalog, tokenizer, context_length=128, per_intent=60):
    topics = catalog["topics"]
    if len({topic["id"] for topic in topics}) != len(topics):
        raise ValueError("Topic IDs must be unique")
    rows = {split: [] for split in ("train", "valid", "test", "regression")}
    skipped = []
    for topic in topics:
        if not grade_answer(topic["answer"], topic["rubric"])["passed"]:
            raise ValueError(f"Reference does not pass its rubric: {topic['id']}")
        if topic["kind"] == "social":
            cores = catalog["social_prompts"][topic["id"]]["train"]
        else:
            cores = [template.format(term=term) for template in catalog["templates"][topic["kind"]]["train"]
                     for term in topic["terms"]]
        selected, seen = [], set()
        transformations = [lambda value: value,
                           lambda value: value.lower().rstrip("?.!"),
                           lambda value: value.upper(),
                           lambda value: value.rstrip("?.!") + "!",
                           lambda value: value.capitalize() + "."]
        for transform in transformations:
            for core_index, core in enumerate(cores):
                prompt = transform(core)
                if prompt in seen:
                    continue
                seen.add(prompt)
                row = make_row(topic, prompt, "train", f"core-{core_index:03}", len(selected))
                ids = tokenizer.encode(question_prompt(prompt) + " " + row["response"] + SPECIAL)
                if len(ids) > context_length:
                    skipped.append({"intent": topic["id"], "prompt": prompt, "tokens": len(ids)})
                    continue
                selected.append(row)
                if len(selected) == per_intent:
                    break
            if len(selected) == per_intent:
                break
        if len(selected) < per_intent:
            raise ValueError(f"Not enough distinct fitting prompts: {topic['id']}")
        rows["train"].extend(selected)
        for split in ("valid", "test"):
            if topic["kind"] == "social":
                prompts = catalog["social_prompts"][topic["id"]][split]
            else:
                prompts = [template.format(term=topic["terms"][index % len(topic["terms"])])
                           for index, template in enumerate(catalog["templates"][topic["kind"]][split])]
            prompts = list(prompts)
            if topic["id"] in catalog["extra_prompts"][split]:
                prompts.append(catalog["extra_prompts"][split][topic["id"]])
            for index, prompt in enumerate(prompts):
                rows[split].append(make_row(topic, prompt, split, f"heldout-{index:02}", index))
    by_id = {topic["id"]: topic for topic in topics}
    for index, (prompt, intent) in enumerate(REGRESSIONS):
        if intent in by_id:
            rows["regression"].append(make_row(by_id[intent], prompt, "regression", "known-repair", index))
    split_prompts = {split: {normalize(row["prompt"]) for row in rows[split]} for split in ("train", "valid", "test")}
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if split_prompts[left] & split_prompts[right]:
            raise ValueError(f"Case/punctuation-normalized overlap between {left} and {right}")
    for split, examples in rows.items():
        for row in examples:
            prefix = tokenizer.encode(question_prompt(row["prompt"]))
            ids = tokenizer.encode(question_prompt(row["prompt"]) + " " + row["response"] + SPECIAL)
            if ids[:len(prefix)] != prefix or len(ids) > context_length:
                raise ValueError(f"Unstable boundary or over-context {split} example: {row['id']}")
            if SPECIAL in row["prompt"] or SPECIAL in row["response"]:
                raise ValueError("Special tokens are not allowed inside editable text")
    return rows, skipped


def prepare(output, tokenizer_dir, catalog_path=None, context_length=128, per_intent=60):
    if output.exists():
        raise FileExistsError("Use a fresh corpus snapshot directory")
    catalog = (json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path else default_catalog())
    tokenizer = Tokenizer.from_files(tokenizer_dir / "vocab.json", tokenizer_dir / "merges.json", [SPECIAL])
    rows, skipped = build_rows(catalog, tokenizer, context_length, per_intent)
    output.mkdir(parents=True)
    exports = output / "exports"
    exports.mkdir()
    write_json(output / "catalog.json", catalog)
    write_json(output / "sources.json", {"description": "Own-word teaching data; references are factual guides, not quotations.",
                                         "sources": catalog["sources"]})
    for split, examples in rows.items():
        (exports / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples), encoding="utf-8")
    (output / "corpus.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                                for split in ("train", "valid", "test") for row in rows[split]), encoding="utf-8")
    manifest = {
        "schema_version": 1, "context_length": context_length, "per_training_intent": per_intent,
        "topics": len(catalog["topics"]), "ai_concepts": 27,
        "files": {f"{split}.jsonl": {"sha256": sha256(exports / f"{split}.jsonl"), "examples": len(examples)}
                  for split, examples in rows.items()},
        "tokenizer": {f"{name}_sha256": sha256(tokenizer_dir / f"{name}.json") for name in ("vocab", "merges")},
        "corpus_sha256": sha256(output / "corpus.jsonl"), "catalog_sha256": sha256(output / "catalog.json"),
        "sources_sha256": sha256(output / "sources.json"),
        "generator_sha256": sha256(Path(__file__)),
        "splits": {split: {"examples": len(examples),
                           "normalized_unique_questions": len({normalize(row['prompt']) for row in examples}),
                           "counts_by_intent": dict(Counter(row["intent"] for row in examples))}
                   for split, examples in rows.items()},
        "skipped_training_surface_forms": skipped,
        "normalized_split_overlap": 0, "test_is_same_concepts_new_wordings": True,
        "notes": catalog["notes"],
    }
    write_json(exports / "manifest.json", manifest)
    print(json.dumps({"prepared": str(output), "splits": {split: len(examples) for split, examples in rows.items()},
                      "training_normalized_questions": manifest["splits"]["train"]["normalized_unique_questions"]}), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKSPACE / "custom-data/ai-short-english-v3")
    parser.add_argument("--tokenizer", type=Path, default=WORKSPACE / "training-runs/expanded-580k-v1/data")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--per-intent", type=int, default=60)
    args = parser.parse_args()
    prepare(args.output, args.tokenizer, args.catalog, args.context_length, args.per_intent)
