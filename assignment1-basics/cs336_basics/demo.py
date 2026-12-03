"""Small CPU reproduction with a document-level train/validation split."""

import argparse
import json
from pathlib import Path

import torch

from .cli import prepare
from .generation import generate
from .model import TransformerLM
from .tokenizer import Tokenizer
from .training import ModelConfig, TrainConfig, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/cpu-demo")
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    root = Path(args.output)
    if root.exists():
        raise FileExistsError("Demo output exists; use --output to select a new run")
    root.mkdir(parents=True)
    fixture = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "tinystories_sample_5M.txt"
    documents = list(dict.fromkeys(fixture.read_text(encoding="utf-8").split("<|endoftext|>")))[:256]
    train_docs = [doc for i, doc in enumerate(documents) if i % 10]
    valid_docs = [doc for i, doc in enumerate(documents) if not i % 10]
    assert not set(train_docs) & set(valid_docs)
    training_text, validation_text = root / "train.txt", root / "valid.txt"
    training_text.write_text("<|endoftext|>".join(train_docs) + "<|endoftext|>", encoding="utf-8")
    validation_text.write_text("<|endoftext|>".join(valid_docs) + "<|endoftext|>", encoding="utf-8")
    data = root / "data"
    prepare(argparse.Namespace(train_text=training_text, valid_text=validation_text, output=data, vocab_size=512))
    mc = ModelConfig()
    tc = TrainConfig(steps=args.steps, warmup_steps=min(20, args.steps // 10))
    run = root / "model"
    summary = train(data, run, mc, tc)
    tokenizer = Tokenizer.from_files(data / "vocab.json", data / "merges.json", ["<|endoftext|>"])
    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    model = TransformerLM(**state["config"]["model"])
    model.load_state_dict(state["model"])
    torch.manual_seed(42)
    ids = generate(model, tokenizer.encode("Once upon a time"), 256, 0.8, 0.9, tokenizer.byte_to_id[b"<|endoftext|>"])
    (root / "generated.txt").write_text(tokenizer.decode(ids), encoding="utf-8")
    summary.update(
        train_documents=len(train_docs),
        valid_documents=len(valid_docs),
        scope="CPU workflow validation; not the full official TinyStories or OWT experiment",
    )
    (root / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["final_validation_loss"] >= summary["initial_validation_loss"]:
        raise RuntimeError("Demo did not reduce validation loss")


if __name__ == "__main__":
    main()
