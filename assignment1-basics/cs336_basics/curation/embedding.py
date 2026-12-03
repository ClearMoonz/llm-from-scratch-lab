"""Pinned BGE embeddings with full-document chunk pooling and resumable cache."""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .corpus import document_hash
from .som import normalize

BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def _write_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def encode_documents(
    documents,
    output,
    model_name=BGE_MODEL,
    revision=BGE_REVISION,
    batch_size=16,
    chunk_tokens=480,
    device="cpu",
    threads=4,
    offline=False,
):
    from sentence_transformers import SentenceTransformer

    if not documents or batch_size <= 0 or chunk_tokens <= 0:
        raise ValueError("Documents, batch size and chunk length must be positive")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(threads)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    vector_path = output / "embeddings.npy"
    identity = {
        "document_hash": document_hash(documents),
        "document_count": len(documents),
        "model": model_name,
        "revision": revision,
        "chunk_tokens": chunk_tokens,
        "pooling": "token-weighted mean of normalized chunk embeddings, then L2",
    }
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if previous and previous["identity"] != identity:
        raise ValueError("Embedding cache belongs to a different corpus or encoder configuration")
    if vector_path.exists() and previous and previous.get("complete"):
        vectors = np.load(vector_path, mmap_mode="r")
        if vectors.shape[0] != len(documents) or not np.isfinite(vectors).all():
            raise ValueError("Invalid cached embeddings")
        return np.asarray(vectors), previous
    cache_folder = str(Path.home() / ".cache" / "cs336-curation" / "models")
    kwargs = {"revision": revision, "device": device, "cache_folder": cache_folder, "trust_remote_code": False}
    try:
        model = SentenceTransformer(model_name, local_files_only=True, **kwargs)
    except OSError:
        if offline:
            raise
        model = SentenceTransformer(model_name, **kwargs)
    model.eval()
    payload_limit = model.max_seq_length - model.tokenizer.num_special_tokens_to_add(pair=False)
    limit = min(chunk_tokens, payload_limit)
    chunks, owners, weights = [], [], []
    for index, doc in enumerate(documents):
        token_ids = model.tokenizer.encode(doc.text, add_special_tokens=False, verbose=False)
        if not token_ids:
            raise ValueError("Cannot embed an empty document")
        for begin in range(0, len(token_ids), limit):
            ids = token_ids[begin : begin + limit]
            chunks.append(doc.text if len(token_ids) <= limit else model.tokenizer.decode(ids))
            owners.append(index)
            weights.append(len(ids))
    dimension_method = getattr(model, "get_embedding_dimension", model.get_sentence_embedding_dimension)
    dimensions = dimension_method()
    chunk_path = output / "partial-chunks.npy"
    start = int(previous.get("completed_chunks", 0)) if previous else 0
    if start:
        chunk_vectors = np.lib.format.open_memmap(chunk_path, mode="r+")
    else:
        chunk_vectors = np.lib.format.open_memmap(
            chunk_path, mode="w+", dtype=np.float32, shape=(len(chunks), dimensions)
        )
    owners, weights = np.asarray(owners), np.asarray(weights, dtype=np.float32)
    # Length bucketing avoids padding every batch to an unrelated long story.
    # Cached rows remain in original chunk order, so the old unsorted prefix
    # can safely be resumed with the new sorted execution suffix.
    order_path = output / "chunk-order.npy"
    if order_path.exists():
        execution_order = np.load(order_path)
    else:
        execution_order = np.concatenate((np.arange(start), np.argsort(weights[start:], kind="stable") + start))
        np.save(order_path, execution_order)
    if len(execution_order) != len(chunks) or len(np.unique(execution_order)) != len(chunks):
        raise ValueError("Invalid cached chunk execution order")
    started = time.perf_counter()
    progress = {
        "identity": identity,
        "complete": False,
        "completed_chunks": start,
        "total_chunks": len(chunks),
        "dimensions": dimensions,
        "batch_size": batch_size,
        "device": device,
        "resolved_chunk_tokens": limit,
        "cached_elapsed_seconds": (previous or {}).get("cached_elapsed_seconds", 0),
    }
    print(
        json.dumps(
            {
                "stage": "embedding",
                "documents": len(documents),
                "chunks": len(chunks),
                "dimensions": dimensions,
                "resumed_chunks": start,
            }
        ),
        flush=True,
    )
    with torch.inference_mode():
        for begin in range(start, len(chunks), batch_size):
            end = min(begin + batch_size, len(chunks))
            chunk_indices = execution_order[begin:end]
            encoded = model.encode(
                [chunks[i] for i in chunk_indices],
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            # Overwrite rows rather than accumulate: replaying a batch after
            # interruption is idempotent even if the ledger write was interrupted.
            chunk_vectors[chunk_indices] = encoded
            chunk_vectors.flush()
            progress["completed_chunks"] = end
            # Persist the ledger after every batch. Cache reuse is explicit and input-checked.
            _write_json(manifest_path, progress)
            if begin == start or end == len(chunks) or end % (batch_size * 20) == 0:
                print(
                    json.dumps(
                        {
                            "stage": "embedding_progress",
                            "completed_chunks": end,
                            "total_chunks": len(chunks),
                            "elapsed_seconds": round(time.perf_counter() - started, 2),
                        }
                    ),
                    flush=True,
                )
    sums = np.zeros((len(documents), dimensions), dtype=np.float32)
    mass = np.zeros(len(documents), dtype=np.float32)
    for begin in range(0, len(chunks), batch_size):
        end = min(begin + batch_size, len(chunks))
        np.add.at(sums, owners[begin:end], np.asarray(chunk_vectors[begin:end]) * weights[begin:end, None])
        np.add.at(mass, owners[begin:end], weights[begin:end])
    vectors = normalize(sums / mass[:, None])
    np.save(vector_path, vectors)
    progress.update(
        complete=True,
        elapsed_seconds=time.perf_counter() - started,
        cached_elapsed_seconds=progress["cached_elapsed_seconds"] + time.perf_counter() - started,
        chunked_documents=int(np.sum(np.bincount(owners) > 1)),
    )
    _write_json(manifest_path, progress)
    del chunk_vectors, model
    chunk_path.unlink()
    return vectors, progress
