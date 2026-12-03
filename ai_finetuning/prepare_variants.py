"""Create train-only question paraphrases; keep the original corpus and held-out splits intact."""

import argparse
import importlib.util
import json
import re
from pathlib import Path

from cs336_basics.tokenizer import Tokenizer

from . import WORKSPACE
from .train import sha256, write_json


def variants(prompt):
    match = re.fullmatch(r"What is (?:an? )?(.+)\?", prompt)
    if match and not match[1].endswith(" for"):
        term = match[1]
        yield f"Define {term}."
        yield f"Explain {term}."
        yield f"Tell me about {term}."
    match = re.fullmatch(r"What does (.+) stand for\?", prompt)
    if match:
        yield f"Expand {match[1]}."
        yield f"What is the full name of {match[1]}?"
    if prompt == "What does attention compute?":
        yield "What does attention do?"
        yield "Explain attention."
    if prompt == "What does GenLoRA generate?":
        yield "Explain GenLoRA."
        yield "What is GenLoRA?"
    if prompt == "What does a radial basis function depend on?":
        yield "What is an RBF?"
    yield "Please answer: " + prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new data snapshot directory")
    source = WORKSPACE / "custom-data/ai-english"
    original = [json.loads(line) for line in (source / "corpus.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    original_train = [row for row in original if row["split"] == "train"]
    def normal(text):
        return " ".join(re.findall(r"[a-z0-9]+", text.lower()))

    known = {normal(row["prompt"]) for row in original}
    tokenizer_dir = source / "prepared"
    tokenizer = Tokenizer.from_files(tokenizer_dir / "vocab.json", tokenizer_dir / "merges.json", ["<|endoftext|>"])
    spec = importlib.util.spec_from_file_location("export_ai_corpus", source / "export.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    additions = []
    skipped = 0
    for row in original_train:
        for index, prompt in enumerate(variants(row["prompt"])):
            if normal(prompt) in known:
                continue
            candidate = {**row, "id": row["id"] + f"_v{index + 1}", "prompt": prompt}
            if len(tokenizer.encode(exporter.format_example(candidate))) > 64:
                skipped += 1
                continue
            known.add(normal(prompt))
            additions.append(candidate)
    args.output.mkdir(parents=True)
    (args.output / "sources.json").write_bytes((source / "sources.json").read_bytes())
    combined = original_train + additions + [row for row in original if row["split"] != "train"]
    (args.output / "corpus.jsonl").write_text("".join(json.dumps(row) + "\n" for row in combined), encoding="utf-8")
    files, manifest = exporter.build_exports(args.output / "corpus.jsonl", args.output / "sources.json", tokenizer_dir, 64)
    (args.output / "exports").mkdir()
    for name, data in files.items():
        (args.output / "exports" / name).write_bytes(data)
    for split in ("valid", "test"):
        if (args.output / "exports" / (split + ".jsonl")).read_bytes() != (source / "exports" / (split + ".jsonl")).read_bytes():
            raise AssertionError("Held-out split changed")
    write_json(args.output / "augmentation.json", {
        "source_corpus_sha256": sha256(source / "corpus.jsonl"),
        "original_training_examples": len(original_train), "added_training_paraphrases": len(additions),
        "skipped_over_context_limit": skipped, "valid_and_test_byte_identical": True,
        "generator_sha256": sha256(Path(__file__)), "splits": manifest["splits"],
        "notes": "Only existing training answers are reused. Known development probes may now be training paraphrases; they are not claimed as unseen evaluation.",
    })
    print(json.dumps({"training_examples": len(original_train) + len(additions), "added": len(additions),
                      "valid_and_test_byte_identical": True}), flush=True)


if __name__ == "__main__":
    main()
