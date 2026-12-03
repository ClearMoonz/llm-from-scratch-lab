"""Small labelled sanity suite and unlabelled real-corpus review exports."""

import json
from pathlib import Path

from .corpus import Document
from .dedup import compatible_facts, facts
from .embedding import encode_documents

# These are authored diagnostic examples, not an annotated sample of TinyStories.
# Positive means the same facts; negatives expose topical and entity similarity.
SANITY_PAIRS = [
    ("Lily found a red ball in the garden.", "In the garden, Lily found a red ball.", True),
    ("Tom gave Lily a toy car.", "Lily received a toy car from Tom.", True),
    ("The cat slept under the table.", "Under the table, the cat was sleeping.", True),
    ("Ben ate an apple before going to school.", "Before going to school, Ben ate an apple.", True),
    ("Mia put three cookies in her bag.", "Three cookies were put in the bag by Mia.", True),
    ("A little dog ran through the park.", "Through the park ran a little dog.", True),
    ("Sam opened the box and found a green frog.", "Sam found a green frog when he opened the box.", True),
    ("The girl helped her mother wash the dishes.", "The girl washed the dishes with her mother.", True),
    ("The bird could not fly because its wing was hurt.", "The bird had a hurt wing and could not fly.", True),
    ("One morning, the little boy went to the zoo.", "The little boy went to the zoo one morning.", True),
    ("Lily found a red ball in the garden.", "Lily lost a red ball in the garden.", False),
    ("Tom gave Lily a toy car.", "Lily gave Tom a toy car.", False),
    ("The cat slept under the table.", "The cat jumped onto the table.", False),
    ("Ben ate an apple before going to school.", "Ben ate an apple after going to school.", False),
    ("Mia put 3 cookies in her bag.", "Mia put 4 cookies in her bag.", False),
    ("A little dog ran through the park.", "A little dog ran through the house.", False),
    ("Sam opened the box and found a green frog.", "Sam opened the box and found a red frog.", False),
    ("The girl helped her mother wash the dishes.", "The girl watched her mother wash the dishes.", False),
    ("The bird could fly.", "The bird could not fly.", False),
    ("Lily found a red ball in the garden.", "Ben found a red ball in the garden.", False),
]


def calibrate(output, floor=0.94, **encoder_kwargs):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    docs = [
        Document(f"sanity-{i}-{j}", text, i * 2 + j, len(text.split()), 1.0)
        for i, pair in enumerate(SANITY_PAIRS)
        for j, text in enumerate(pair[:2])
    ]
    embeddings, _ = encode_documents(docs, output / "embedding", **encoder_kwargs)
    pairs = []
    for i, (left, right, label) in enumerate(SANITY_PAIRS):
        pairs.append(
            {
                "left": left,
                "right": right,
                "duplicate": label,
                "cosine": min(1.0, float(embeddings[2 * i] @ embeddings[2 * i + 1])),
                "fact_guard_pass": compatible_facts(facts(left), facts(right)),
            }
        )
    negatives = [row["cosine"] for row in pairs if not row["duplicate"] and row["fact_guard_pass"]]
    safe_boundary = min(1.0, max(negatives, default=0.0) + 1e-4)
    thresholds = sorted({floor, 0.95, 0.96, 0.97, 0.98, 0.99, safe_boundary, 1.0})
    rows = []
    for threshold in thresholds:
        if threshold < floor:
            continue
        accepted = [p for p in pairs if p["cosine"] >= threshold and p["fact_guard_pass"]]
        tp = sum(p["duplicate"] for p in accepted)
        fp = len(accepted) - tp
        rows.append(
            {
                "threshold": threshold,
                "true_positive": tp,
                "false_positive": fp,
                "precision": tp / len(accepted) if accepted else None,
                "recall": tp / sum(p["duplicate"] for p in pairs),
            }
        )
    eligible = [row for row in rows if row["false_positive"] == 0 and row["true_positive"] > 0]
    chosen = eligible[0]["threshold"] if eligible else 1.0
    result = {
        "selected_threshold": chosen,
        "thresholds": rows,
        "pairs": pairs,
        "diagnostic_only": True,
        "real_corpus_precision": None,
        "note": "20 authored pairs are a sanity check, not a human-labelled corpus benchmark; real deletions need review",
    }
    (output / "calibration.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def write_review(documents, embeddings, candidates, removed, output, limit=200):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "proposed-removals.jsonl").open("w", encoding="utf-8") as stream:
        for row in removed:
            record = dict(
                row,
                removed_text=documents[row["removed_index"]].text,
                representative_text=documents[row["representative_index"]].text,
                human_duplicate_label=None,
                decision="review_required",
            )
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    pairs = {}
    for index, neighbors in enumerate(candidates):
        if len(neighbors):
            neighbor = int(neighbors[0])
            key = tuple(sorted((index, neighbor)))
            pairs[key] = float(embeddings[index] @ embeddings[neighbor])
    # Review high similarities whether or not fact guards permitted deletion.
    selected = sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[:limit]
    with (output / "candidate-review.jsonl").open("w", encoding="utf-8") as stream:
        for (left, right), cosine in selected:
            row = {
                "left_id": documents[left].id,
                "right_id": documents[right].id,
                "cosine": cosine,
                "fact_guard_pass": compatible_facts(facts(documents[left].text), facts(documents[right].text)),
                "left_text": documents[left].text,
                "right_text": documents[right].text,
                "human_duplicate_label": None,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "removed_pairs": len(removed),
        "review_pairs": len(selected),
        "real_precision": None,
        "label_file": "candidate-review.jsonl",
        "precision_status": "pending human labels",
    }
