"""Full-example, answer-only SFT batches with an unchanged byte BPE vocabulary."""

import json

import torch
from torch.nn import functional as F

from . import SPECIAL, question_prompt


def load_examples(path, tokenizer, context_length):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prefix = tokenizer.encode(question_prompt(row["prompt"]))
        full_text = question_prompt(row["prompt"]) + " " + row["response"] + SPECIAL
        ids = tokenizer.encode(full_text)
        if ids[:len(prefix)] != prefix:
            raise ValueError(f"Unstable BPE prompt boundary: {row['id']}")
        if len(ids) > context_length or len(ids) <= len(prefix):
            raise ValueError(f"Example does not fit context: {row['id']}")
        if ids[-1] != tokenizer.byte_to_id[SPECIAL.encode()]:
            raise ValueError("Each answer must end in the existing EOS token")
        row = {**row, "ids": ids, "prefix_length": len(prefix)}
        rows.append(row)
    if not rows:
        raise ValueError("Empty SFT dataset")
    return rows


def make_batch(rows, indices, pad_id):
    selected = [rows[index] for index in indices]
    length = max(len(row["ids"]) - 1 for row in selected)
    x = torch.full((len(selected), length), pad_id, dtype=torch.long)
    y = torch.full_like(x, -100)
    for index, row in enumerate(selected):
        ids = torch.tensor(row["ids"], dtype=torch.long)
        size = len(ids) - 1
        x[index, :size] = ids[:-1]
        y[index, :size] = ids[1:]
        # y[t] predicts ids[t+1]; the first answer token is at prefix_length.
        y[index, :row["prefix_length"] - 1] = -100
    return x, y


def answer_loss(logits, targets):
    if not (targets != -100).any():
        raise ValueError("Batch has no answer tokens")
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)


@torch.no_grad()
def evaluate_loss(model, rows, batch_size, pad_id):
    was_training = model.training
    model.eval()
    total = 0.0
    tokens = 0
    try:
        for start in range(0, len(rows), batch_size):
            x, y = make_batch(rows, range(start, min(len(rows), start + batch_size)), pad_id)
            count = int((y != -100).sum())
            total += answer_loss(model(x), y).item() * count
            tokens += count
        return total / tokens
    finally:
        model.train(was_training)
