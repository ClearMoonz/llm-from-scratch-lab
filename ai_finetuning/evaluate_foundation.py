"""Compare old and expanded foundations on identical held-out target positions."""

import argparse
import json

import numpy as np
import torch
from cs336_basics.generation import generate
from torch.nn import functional as F

from . import SPECIAL, WORKSPACE
from .inference import sample_answer
from .train import load_base, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=lambda value: WORKSPACE / value, default=WORKSPACE / "training-runs/expanded-580k-v1")
    args = parser.parse_args()
    torch.set_num_threads(2)
    tokenizer_directory = args.run / "data"
    selected = args.run / "pretrain/checkpoint.pt"
    summary = json.loads((args.run / "pretrain/summary.json").read_text(encoding="utf-8"))
    if sha256(selected) != summary["selected_checkpoint_sha256"]:
        raise ValueError("Selected foundation changed")
    original = WORKSPACE / "assignment1-basics/runs/som-curation-v1/models/A_baseline/seed-42/checkpoint.pt"
    old, tokenizer, old_config = load_base(original, tokenizer_directory)
    new, _, new_config = load_base(selected, tokenizer_directory)
    old.eval()
    new.eval()
    metadata = json.loads((tokenizer_directory / "metadata.json").read_text(encoding="utf-8"))
    validation = np.memmap(tokenizer_directory / "valid.bin", mode="r", dtype=metadata["dtype"])
    if sha256(tokenizer_directory / "valid.bin") != metadata["valid_bin_sha256"]:
        raise ValueError("Story validation changed")
    generator = torch.Generator().manual_seed(12345)
    losses = {"old_172k_context64": 0.0, "new_580k_context64": 0.0, "new_580k_context128": 0.0}
    with torch.inference_mode():
        for _ in range(16):
            starts = torch.randint(len(validation) - 128, (8,), generator=generator).numpy()
            ids = torch.from_numpy(np.asarray(validation[starts[:, None] + np.arange(129)], dtype=np.int64))
            targets = ids[:, 65:129].flatten()
            contexts = [("old_172k_context64", old, ids[:, 64:128]),
                        ("new_580k_context64", new, ids[:, 64:128]),
                        ("new_580k_context128", new, ids[:, :128])]
            for name, model, tokens in contexts:
                logits = model(tokens)[:, -64:]
                losses[name] += F.cross_entropy(logits.flatten(0, 1), targets).item() / 16
    prompts = ["Once upon a time, there was a little girl who", "The little cat opened the box and", "One day, Tom went to the park with his dog."]
    samples = []
    eos = tokenizer.byte_to_id[SPECIAL.encode()]
    for name, model in (("old_172k", old), ("new_580k", new)):
        for prompt in prompts:
            torch.manual_seed(43)
            ids = tokenizer.encode(prompt)
            generated = generate(model, ids, 128, 0.8, 0.9, eos)
            samples.append({"model": name, "task": "story", "prompt": prompt, "text": tokenizer.decode(generated),
                            "temperature": 0.8, "seed": 43})
        for question in ("What is LoRA?", "What is a tokenizer?", "What does RBF stand for?"):
            samples.append({"model": name, "task": "train_seen_ai_question", "prompt": question,
                            **sample_answer(model, tokenizer, question)})
    write_json(args.run / "foundation-evaluation.json", {
        "old_model": old_config, "new_model": new_config,
        "same_8192_target_tokens": True, "losses": losses,
        "validation_used_for_pretraining_selection": True,
        "independent_test_benchmark": False, "ai_test_used": False,
        "notes": "The same last 64 targets in each 128-token window are scored. This is language-model validation, not QA accuracy. Architecture, training budget and AI mixture all change.",
        "samples": samples,
    })
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = [json.loads(line) for line in (args.run / "pretrain/metrics.jsonl").read_text().splitlines()]
        updates = [row for row in rows if "training_loss" in row]
        fig, ax = plt.subplots(figsize=(10, 5.5), dpi=140)
        ax.plot([row["tokens_seen"] / 1e6 for row in updates], [row["training_loss"] for row in updates], label="Training")
        ax.plot([row["tokens_seen"] / 1e6 for row in updates], [row["validation_loss"] for row in updates], label="Held-out stories")
        ax.set(xlabel="Sampled training tokens (millions)", ylabel="Next-token cross entropy", title="578,400 parameters / 128-token context")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.run / "pretraining-curve.png")
        plt.close(fig)
    except ImportError:
        pass
    print(json.dumps({"losses": losses, "output": str(args.run / "foundation-evaluation.json")}), flush=True)


if __name__ == "__main__":
    main()
