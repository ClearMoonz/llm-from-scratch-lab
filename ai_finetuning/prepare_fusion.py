"""Fresh wording splits for the v3 -> LoRA -> OLS/RBF -> descent pipeline."""

import argparse
import json
from collections import Counter
from pathlib import Path

from cs336_basics.tokenizer import Tokenizer

from . import SPECIAL, WORKSPACE
from .data import load_examples
from .prepare_quality_data import make_row
from .quality_rules import normalize
from .train import sha256, write_json

DEFINITIONS = {
    "train": ["Quick question: what is {term}?", "I am learning AI. Explain {term}.",
              "Please explain the idea of {term}.", "I need a simple explanation of {term}.",
              "What is meant by {term} in AI?", "One sentence about {term}, please.",
              "Teach me the basics of {term}.", "Tell me briefly about {term}.",
              "I don't understand {term}. What is it?", "In plain words, what does {term} mean?",
              "Could you explain {term} to a beginner?", "Help me understand the term {term}.",
              "Someone mentioned {term}. Explain it briefly.", "Describe the idea behind {term}.",
              "Explain {term} in a short sentence.", "What does {term} do, in simple terms?"],
    "valid": ["For a beginner, how would you explain {term}?",
              "Give a concise explanation of the concept {term}.",
              "What is {term} about, in simple English?"],
    "test": ["I'm new to AI; what should I know about {term}?",
             "Please describe {term} to someone who hasn't studied it.",
             "How can I understand {term} in one short sentence?"],
}
EXPANSIONS = {
    "train": ["What is the full form of {term}?", "Please spell out the name {term}.",
              "Tell me the long name of {term}.", "What words does the abbreviation {term} represent?",
              "Write the full name of {term} in English.", "Please expand {term} for me.",
              "What is the expanded name for {term}?", "What is the meaning of the letters in {term}?",
              "Give the complete phrase for {term}.", "I need the full version of the acronym {term}.",
              "What do the letters {term} stand for?", "Spell out {term}, please."],
    "valid": ["Tell me which full name is shortened to {term}.",
              "Can you replace {term} with its full name?", "Write the expanded phrase for {term}."],
    "test": ["I saw the acronym {term}; which words does it shorten?",
             "Without abbreviating it, what is {term} called?",
             "Please write the words represented by the initials {term}."],
}
SOCIAL = {
    "greeting": {
        "train": ["Hi, nice to meet you today.", "Hello, how are you doing?", "Hey, how is your day?",
                  "Hi there, good morning to you!", "Hello friend, good to see you.",
                  "Good afternoon, nice to meet you.", "Hey there, how are things today?",
                  "Hello, are you ready to help?", "Hi, I hope you are doing well.",
                  "Nice to meet you, hello!", "Hi there, how has your day been?", "Hello again, friend!"],
        "valid": ["Hey there, it's great to meet you.", "Hello friend, how are things going today?",
                  "Good afternoon! Just saying hello."],
        "test": ["Hello there, it's lovely to meet you today.", "Hey friend, how has your day been?",
                 "Good morning! I wanted to say hi."],
    },
    "thanks": {
        "train": ["Thanks for helping me understand.", "Thank you for the clear explanation.",
                  "I appreciate your useful answer.", "Many thanks for explaining it.",
                  "That was helpful, thanks!", "Thank you, that makes sense now.",
                  "Thanks a lot for your time.", "I really appreciate your help today.",
                  "Your explanation helped me, thank you.", "Thanks for walking me through it.",
                  "I appreciate that explanation.", "Thank you for taking the time to answer."],
        "valid": ["Thanks, I understand your explanation now.", "I appreciate the help you gave me.",
                  "Many thanks for your patient explanation."],
        "test": ["Thanks a lot for walking me through that.", "Your explanation made it clear, thank you!",
                 "I appreciate you taking time to explain this."],
    },
    "farewell": {
        "train": ["I will speak to you another time.", "That's all for today, goodbye!",
                  "Let's talk another day.", "I am leaving now, bye!", "See you later, have a nice day.",
                  "Bye for now, take care.", "Goodbye, we can continue tomorrow.",
                  "I have to go now, see you soon.", "Talk to you next time.",
                  "I will come back another day. Bye.", "See you another time, friend.", "Time to go, goodbye."],
        "valid": ["I have to leave; let's talk again later.", "That is enough for today. See you soon!",
                  "We can continue next time, goodbye."],
        "test": ["That's all for today; I'll talk to you later.", "I'm leaving now, have a pleasant evening.",
                 "Let's continue another day. Bye for now."],
    },
}
EXTRAS = {
    "valid": {"greeting": "Hello there, how is everything going?", "lora": "What role does LoRA play in fine-tuning?",
              "lora_expansion": "Give the full term abbreviated LoRA.",
              "rbf_expansion": "What full term is represented by RBF?"},
    "test": {"greeting": "Hi there, are you ready for a quick question?", "lora": "What is LoRA used to change in a model?",
             "lora_expansion": "Write out LoRA instead of using the acronym.",
             "rbf_expansion": "Write the full English name hidden in RBF."},
}
REPAIRS = [("In plain words, what does LoRA do?", "lora"),
           ("What is the complete name behind LoRA?", "lora_expansion"),
           ("hello, nice to meet you", "greeting"), ("hello, how are things?", "greeting"),
           ("I will talk to you another day", "farewell")]


def prepare(output, source, tokenizer_dir):
    if output.exists():
        raise FileExistsError("Use a fresh fusion corpus snapshot")
    catalog = json.loads((source / "catalog.json").read_text(encoding="utf-8"))
    topics = {r["id"]: r for r in catalog["topics"]}
    previous = {s: [json.loads(line) for line in (source / f"exports/{s}.jsonl").read_text(encoding="utf-8").splitlines()]
                for s in ("train", "valid", "test", "regression")}
    old_questions = {normalize(r["prompt"]) for rows in previous.values() for r in rows}
    rows = {s: [] for s in ("train", "valid", "test", "regression")}
    seen_train = set()

    def add_train(intent, prompt, family):
        if normalize(prompt) in seen_train:
            return
        seen_train.add(normalize(prompt))
        row = make_row(topics[intent], prompt, "train", family, len(rows["train"]))
        row["id"] = row["id"].replace("v3-", "fusion-")
        rows["train"].append(row)

    for r in previous["train"]:
        add_train(r["intent"], r["prompt"], "inherited-v3-train")
    for intent, topic in topics.items():
        for split in ("train", "valid", "test"):
            if topic["kind"] == "social":
                prompts = SOCIAL[intent][split]
            else:
                templates = EXPANSIONS if topic["kind"] == "expansion" else DEFINITIONS
                prompts = ([t.format(term=term) for t in templates[split] for term in topic["terms"]]
                           if split == "train" else [t.format(term=topic["terms"][i % len(topic["terms"])])
                                                      for i, t in enumerate(templates[split])])
            prompts = list(prompts)
            if split != "train" and intent in EXTRAS[split]:
                prompts.append(EXTRAS[split][intent])
            for index, prompt in enumerate(prompts):
                if split == "train":
                    add_train(intent, prompt, "new-development-wording")
                else:
                    if normalize(prompt) in old_questions:
                        raise ValueError("New evaluation contains a previously exposed question")
                    row = make_row(topic, prompt, split, f"fresh-{index}", index)
                    row["id"] = row["id"].replace("v3-", "fusion-")
                    rows[split].append(row)
    for prompt, intent in REPAIRS:
        add_train(intent, prompt, "known-v3-error-now-training")
    known = [(r["prompt"], r["intent"]) for r in previous["regression"]] + REPAIRS
    for i, (prompt, intent) in enumerate(known):
        row = make_row(topics[intent], prompt, "regression", "known-repair", i)
        row["id"] = row["id"].replace("v3-", "fusion-")
        rows["regression"].append(row)
    sets = {s: {normalize(r["prompt"]) for r in rows[s]} for s in ("train", "valid", "test")}
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if sets[left] & sets[right]:
            raise ValueError("Normalized cross-split prompt overlap")
    assert len(rows["test"]) == len(rows["valid"]) == 100 and len(rows["regression"]) == 13
    output.mkdir(parents=True)
    exports = output / "exports"
    exports.mkdir()
    tokenizer = Tokenizer.from_files(tokenizer_dir / "vocab.json", tokenizer_dir / "merges.json", [SPECIAL])
    for split, values in rows.items():
        path = exports / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in values), encoding="utf-8")
        load_examples(path, tokenizer, 128)
    write_json(output / "catalog.json", {"topics": catalog["topics"], "definition_templates": DEFINITIONS,
                                         "expansion_templates": EXPANSIONS, "social": SOCIAL,
                                         "extras": EXTRAS, "known_repairs": REPAIRS})
    manifest = {"schema_version": 1, "context_length": 128, "source": str(source.resolve()),
                "source_catalog_sha256": sha256(source / "catalog.json"),
                "catalog_sha256": sha256(output / "catalog.json"), "generator_sha256": sha256(Path(__file__)),
                "files": {f"{s}.jsonl": {"examples": len(v), "sha256": sha256(exports / f"{s}.jsonl")}
                          for s, v in rows.items()},
                "counts_by_intent": {s: dict(Counter(r["intent"] for r in v)) for s, v in rows.items()},
                "tokenizer": {f"{n}_sha256": sha256(tokenizer_dir / f"{n}.json") for n in ("vocab", "merges")},
                "normalized_cross_split_overlap": 0, "evaluation_overlap_with_all_v3_splits": 0,
                "known_v3_failures_reused_for_training": 5,
                "notes": "Same 32 reference answers; fresh wording families, not unseen knowledge. V3's exposed test is development data now. New test stays outside selection."}
    write_json(exports / "manifest.json", manifest)
    print(json.dumps({s: len(v) for s, v in rows.items()}), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKSPACE / "custom-data/ai-fusion-v1")
    parser.add_argument("--source", type=Path, default=WORKSPACE / "custom-data/ai-short-english-v3")
    parser.add_argument("--tokenizer", type=Path, default=WORKSPACE / "training-runs/expanded-580k-v1/data")
    args = parser.parse_args()
    prepare(args.output, args.source, args.tokenizer)
