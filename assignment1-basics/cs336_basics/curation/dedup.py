"""Bounded candidate search, direct representative checks and diversity quotas."""

import re
from collections import defaultdict

import numpy as np

_CAPITAL_STOP = {
    "A",
    "An",
    "The",
    "Once",
    "One",
    "Then",
    "Next",
    "After",
    "Before",
    "Finally",
    "He",
    "She",
    "It",
    "They",
    "His",
    "Her",
    "Their",
    "I",
    "We",
    "You",
    "This",
    "That",
    "There",
    "In",
    "On",
    "At",
    "So",
    "But",
    "And",
    "When",
    "What",
    "Why",
    "How",
    "Every",
    "All",
    "As",
    "Now",
    "Soon",
    "Sometimes",
}


def facts(text):
    numbers = tuple(sorted(re.findall(r"\b\d+(?:\.\d+)?\b", text)))
    names = frozenset(word for word in re.findall(r"\b[A-Z][a-z]+\b", text) if word not in _CAPITAL_STOP)
    negation = bool(re.search(r"\b(?:no|not|never|cannot)\b|\b\w+n['’]t\b", text.lower()))
    name_order = tuple(
        dict.fromkeys(word for word in re.findall(r"\b[A-Z][a-z]+\b", text) if word not in _CAPITAL_STOP)
    )
    temporal = frozenset(re.findall(r"\b(?:before|after|yesterday|today|tomorrow)\b", text.lower()))
    return numbers, names, negation, name_order, temporal


def compatible_facts(left, right):
    # Conservative guards reduce known failure modes of semantic similarity.
    # They are heuristics and are not a proof that two documents mean the same thing.
    if left[0] != right[0] or left[2] != right[2]:
        return False
    if left[1] and right[1] and left[1] != right[1]:
        return False
    if left[3] and right[3] and left[3] != right[3]:
        return False
    return left[4] == right[4]


def node_neighbors(coordinates, radius=1):
    coordinates = np.asarray(coordinates)
    return [np.flatnonzero(np.abs(coordinates - p).max(axis=1) <= radius) for p in coordinates]


def prototype_neighbors(weights, count=9):
    distances = ((weights[:, None] - weights[None, :]) ** 2).sum(-1)
    return [np.argsort(row, kind="stable")[: min(count, len(weights))] for row in distances]


def find_candidates(embeddings, assignments, neighborhoods, top_k=50, pool_limit=1024, seed=42):
    if top_k <= 0 or pool_limit <= 0:
        raise ValueError("Candidate and pool limits must be positive")
    buckets = defaultdict(list)
    for index, node in enumerate(assignments):
        buckets[int(node)].append(index)
    rng = np.random.default_rng(seed)
    candidates = [None] * len(embeddings)
    dot_products = 0
    sampled_queries = 0
    for node, members in sorted(buckets.items()):
        pool = np.array(sorted({index for neighbor in neighborhoods[node] for index in buckets.get(int(neighbor), [])}))
        if len(pool) > pool_limit:
            pool = np.sort(rng.choice(pool, pool_limit, replace=False))
            sampled_queries += len(members)
        for begin in range(0, len(members), 128):
            query_ids = np.asarray(members[begin : begin + 128])
            similarities = embeddings[query_ids] @ embeddings[pool].T
            dot_products += similarities.size
            for row, query in zip(similarities, query_ids):
                row = row.copy()
                row[pool == query] = -np.inf
                limit = min(top_k, np.count_nonzero(np.isfinite(row)))
                if not limit:
                    candidates[query] = np.empty(0, dtype=np.int64)
                    continue
                local = np.argpartition(-row, limit - 1)[:limit]
                local = local[np.lexsort((pool[local], -row[local]))]
                candidates[query] = pool[local]
    return candidates, {
        "candidate_dot_products": int(dot_products),
        "shortlisted_pairs": int(sum(len(row) for row in candidates)),
        "pool_sampled_queries": sampled_queries,
        "pool_limit": pool_limit,
        "top_k": top_k,
        "bounded_approximation": True,
    }


def semantic_dedup(documents, embeddings, candidates, threshold=0.94, use_fact_guards=True):
    """Propose removals; caller must distinguish candidates from reviewed duplicates."""
    if not 0 < threshold <= 1:
        raise ValueError("Cosine threshold must be between 0 and 1")
    order = sorted(range(len(documents)), key=lambda i: (-documents[i].quality, documents[i].id))
    facts_by_doc = [facts(doc.text) for doc in documents]
    kept = set()
    removed = []
    for index in order:
        representative = None
        best_similarity = -1.0
        for neighbor in candidates[index]:
            neighbor = int(neighbor)
            if neighbor not in kept:
                continue
            similarity = float(embeddings[index] @ embeddings[neighbor])
            if similarity < threshold or (
                use_fact_guards and not compatible_facts(facts_by_doc[index], facts_by_doc[neighbor])
            ):
                continue
            if similarity > best_similarity:
                representative, best_similarity = neighbor, similarity
        if representative is None:
            kept.add(index)
        else:
            removed.append(
                {
                    "removed_id": documents[index].id,
                    "representative_id": documents[representative].id,
                    "removed_index": index,
                    "representative_index": representative,
                    "cosine": best_similarity,
                    "reason": "direct cosine match to retained representative; fact guards passed",
                }
            )
    return np.array(sorted(kept), dtype=np.int64), removed


def apply_reviewed_removals(documents, proposals, labels_path=None):
    """Only explicit true review labels can remove training documents."""
    import json
    from pathlib import Path

    known = {(row["removed_id"], row["representative_id"]): row for row in proposals}
    approved = []
    if labels_path:
        for line in Path(labels_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            label = row.get("human_duplicate_label")
            if label is not None and not isinstance(label, bool):
                raise TypeError("Review label must be true, false or null")
            if label is True:
                key = (row["removed_id"], row["representative_id"])
                if key not in known:
                    raise ValueError("Approved pair is not a candidate in this corpus and configuration")
                approved.append(known[key])
    removed_indices = {row["removed_index"] for row in approved}
    if any(row["representative_index"] in removed_indices for row in approved):
        raise ValueError("Every approved removal must refer to a retained representative")
    retained = np.array([i for i in range(len(documents)) if i not in removed_indices], dtype=np.int64)
    return retained, approved


def balanced_subset(indices, assignments, fraction=0.8, seed=42, power=0.5):
    if not 0 < fraction <= 1 or not 0 <= power <= 1:
        raise ValueError("Invalid fraction or bucket power")
    indices = np.asarray(indices, dtype=np.int64)
    groups = defaultdict(list)
    for index in indices:
        groups[int(assignments[index])].append(int(index))
    target = max(len(groups), round(len(indices) * fraction))
    counts = np.array([len(groups[node]) for node in sorted(groups)])
    quota = np.ones(len(counts), dtype=np.int64)
    # Water filling with capacities preserves rare cells and the exact target size.
    while quota.sum() < target:
        available = quota < counts
        score = np.where(available, counts**power / (quota + 1), -np.inf)
        quota[int(np.argmax(score))] += 1
    rng = np.random.default_rng(seed)
    chosen = []
    for node, amount in zip(sorted(groups), quota):
        chosen.extend(rng.choice(groups[node], int(amount), replace=False).tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def coverage(indices, assignments, nodes):
    hits = np.bincount(assignments[indices], minlength=nodes)
    p = hits[hits > 0] / max(1, hits.sum())
    return {
        "documents": len(indices),
        "occupied_nodes": int(np.count_nonzero(hits)),
        "normalized_entropy": float(-(p * np.log(p)).sum() / np.log(nodes)) if nodes > 1 else 1.0,
        "max_cell_fraction": float(hits.max() / max(1, hits.sum())),
        "bucket_counts": hits.tolist(),
    }


def candidate_recall_audit(documents, embeddings, candidates, threshold, queries=128, seed=42):
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(documents), min(queries, len(documents)), replace=False)
    true_pairs = recovered = 0
    metadata = [facts(doc.text) for doc in documents]
    for query in selected:
        similarities = embeddings @ embeddings[query]
        relevant = [
            int(i)
            for i in np.flatnonzero(similarities >= threshold)
            if i != query and compatible_facts(metadata[query], metadata[i])
        ]
        true_pairs += len(relevant)
        recovered += len(set(relevant) & set(candidates[query]))
    return {
        "sampled_queries": len(selected),
        "eligible_full_search_pairs": true_pairs,
        "recovered_candidate_pairs": recovered,
        "candidate_recall": recovered / true_pairs if true_pairs else None,
        "ground_truth": "embedding threshold + heuristic fact guards, not human duplicate labels",
    }
