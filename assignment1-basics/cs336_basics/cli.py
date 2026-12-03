"""Run with python -m cs336_basics.cli --help."""

import argparse
import json
from pathlib import Path

import torch

from .generation import generate
from .model import TransformerLM
from .preparation import prepare_data
from .tokenizer import Tokenizer
from .training import ModelConfig, TrainConfig, file_sha256, train


def prepare(args):
    metadata = prepare_data(
        args.train_text, args.valid_text, args.output, args.vocab_size, getattr(args, "tokenizer", None)
    )
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description="CS336 A1: tokenizer, training and generation")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Train BPE on training text and tokenize train/validation separately")
    prep.add_argument("--train-text", required=True)
    prep.add_argument("--valid-text", required=True)
    prep.add_argument("--output", required=True)
    prep.add_argument("--vocab-size", type=int, default=512)
    prep.add_argument("--tokenizer", help="Reuse a frozen vocabulary and merges from this directory")
    training = commands.add_parser("train", help="Train or resume a Transformer")
    training.add_argument("--data", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--config", required=True)
    training.add_argument("--resume")
    training.add_argument("--stop-after", type=int)
    sampling = commands.add_parser("generate", help="Generate from a saved checkpoint")
    sampling.add_argument("--checkpoint", required=True)
    sampling.add_argument("--tokenizer", required=True)
    sampling.add_argument("--prompt", default="Once upon a time")
    sampling.add_argument("--max-new-tokens", type=int, default=256)
    sampling.add_argument("--temperature", type=float, default=0.8)
    sampling.add_argument("--top-p", type=float, default=0.9)
    sampling.add_argument("--device", default="cpu")
    sampling.add_argument("--seed", type=int, default=42)
    sampling.add_argument("--output")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "train":
        config = json.loads(Path(args.config).read_text())
        train(
            args.data,
            args.output,
            ModelConfig(**config["model"]),
            TrainConfig(**config["train"]),
            args.resume,
            args.stop_after,
        )
    else:
        torch.set_num_threads(2)
        torch.manual_seed(args.seed)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model = TransformerLM(**state["config"]["model"]).to(args.device)
        model.load_state_dict(state["model"])
        directory = Path(args.tokenizer)
        for name in ("vocab", "merges"):
            expected_hash = state["config"]["data"].get(f"{name}_sha256")
            if expected_hash and file_sha256(directory / f"{name}.json") != expected_hash:
                raise ValueError("Tokenizer files do not match the checkpoint")
        tokenizer = Tokenizer.from_files(directory / "vocab.json", directory / "merges.json", ["<|endoftext|>"])
        if len(tokenizer.vocab) != state["config"]["model"]["vocab_size"]:
            raise ValueError("Tokenizer vocabulary does not match checkpoint")
        eos = tokenizer.byte_to_id[b"<|endoftext|>"]
        prompt = tokenizer.encode(args.prompt) or [eos]
        ids = generate(model, prompt, args.max_new_tokens, args.temperature, args.top_p, eos)
        text = tokenizer.decode(ids)
        print(text)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
