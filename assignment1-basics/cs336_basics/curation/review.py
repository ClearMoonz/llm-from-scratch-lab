"""Summarize explicit human duplicate labels on proposed removals."""

import argparse
import json
from pathlib import Path


def summarize_labels(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    labelled = []
    for row in rows:
        label = row.get("human_duplicate_label")
        if label is None:
            continue
        if not isinstance(label, bool):
            raise TypeError("human_duplicate_label must be true, false or null")
        if "removed_id" not in row:
            raise ValueError("Precision calculation expects the proposed-removals.jsonl audit file")
        labelled.append(label)
    true = sum(labelled)
    false = len(labelled) - true
    return {
        "total_proposals": len(rows),
        "reviewed": len(labelled),
        "confirmed_duplicate": true,
        "rejected_candidates": false,
        "reviewed_candidate_precision": true / len(labelled) if labelled else None,
        "reviewed_false_candidate_rate": false / len(labelled) if labelled else None,
        "status": "human labels available" if labelled else "pending human labels",
        "note": "Only labelled proposals are measured, before application; this does not estimate recall or unbiased corpus-wide precision",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = summarize_labels(args.labels)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
