import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

EOS = "<|endoftext|>"


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    source_index: int
    words: int
    quality: float


def canonical_text(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def load_corpus(path, min_words=20, max_words=2000):
    text = Path(path).read_text(encoding="utf-8")
    parts = text.split(EOS)
    truncated_tail = bool(parts[-1].strip() and not text.rstrip().endswith(EOS))
    if truncated_tail:
        parts = parts[:-1]
    seen = set()
    documents = []
    stats = {
        "raw_nonempty": sum(bool(p.strip()) for p in text.split(EOS)),
        "truncated_tail": int(truncated_tail),
        "heuristic_removed": 0,
        "exact_duplicates": 0,
    }
    for index, part in enumerate(parts):
        normalized = canonical_text(part)
        if not normalized:
            continue
        words = normalized.split()
        alpha = sum(c.isalpha() for c in normalized) / len(normalized)
        controls = sum(unicodedata.category(c) == "Cc" for c in normalized) / len(normalized)
        if not min_words <= len(words) <= max_words or alpha < 0.5 or controls > 0.01:
            stats["heuristic_removed"] += 1
            continue
        identifier = hashlib.sha256(normalized.encode()).hexdigest()
        if identifier in seen:
            stats["exact_duplicates"] += 1
            continue
        seen.add(identifier)
        diversity = len({word.lower() for word in words}) / len(words)
        quality = alpha + 0.25 * diversity  # A heuristic priority, not a semantic-quality label.
        documents.append(Document(identifier, normalized, index, len(words), quality))
    stats["kept"] = len(documents)
    return documents, stats


def split_documents(documents, valid_fraction=0.1, seed=42):
    if not 0 < valid_fraction < 1 or len(documents) < 10:
        raise ValueError("Need at least ten documents and a validation fraction between 0 and 1")
    order = np.random.default_rng(seed).permutation(len(documents))
    valid_count = max(1, int(len(documents) * valid_fraction))
    valid = [documents[i] for i in sorted(order[:valid_count])]
    train = [documents[i] for i in sorted(order[valid_count:])]
    assert not {d.id for d in train} & {d.id for d in valid}
    return train, valid


def write_documents(documents, text_path, manifest_path=None):
    text_path = Path(text_path)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    with text_path.open("w", encoding="utf-8") as stream:
        for doc in documents:
            stream.write(doc.text + "\n" + EOS + "\n")
    if manifest_path:
        with Path(manifest_path).open("w", encoding="utf-8") as stream:
            for doc in documents:
                stream.write(json.dumps(asdict(doc), ensure_ascii=False) + "\n")


def document_hash(documents):
    digest = hashlib.sha256()
    for doc in documents:
        digest.update(doc.id.encode() + b"\n" + doc.text.encode() + b"\n")
    return digest.hexdigest()
