"""End-to-end SOM curation and controlled A1 language-model experiments."""

import argparse
import importlib.metadata
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..generation import generate
from ..model import TransformerLM
from ..preparation import prepare_data
from ..tokenizer import Tokenizer
from ..training import ModelConfig, TrainConfig, file_sha256, train
from .audit import calibrate, write_review
from .corpus import load_corpus, split_documents, write_documents
from .dedup import (
    apply_reviewed_removals,
    balanced_subset,
    candidate_recall_audit,
    coverage,
    find_candidates,
    node_neighbors,
    prototype_neighbors,
    semantic_dedup,
)
from .embedding import BGE_MODEL, BGE_REVISION, encode_documents
from .som import BatchSOM, fit_pca


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def run(args):
    started = time.perf_counter()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    identity = {
        "source_sha256": file_sha256(args.source),
        "model": BGE_MODEL,
        "revision": BGE_REVISION,
        "split_seed": 42,
        "valid_fraction": 0.1,
        "pca_dimensions": args.dimensions,
        "grid": args.grid,
        "sample_size": args.sample_size,
        "som_epochs": args.som_epochs,
        "top_k": args.top_k,
        "pool_limit": args.pool_limit,
        "threshold_floor": args.threshold,
        "retain_fraction": args.retain_fraction,
        "seeds": args.seeds,
        "steps": args.steps,
        "device": args.device,
        "embedding_batch": args.embedding_batch,
        "deletion_policy": "reviewed_only",
        "review_labels_sha256": file_sha256(args.review_labels) if args.review_labels else None,
    }
    protocol_path = root / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != identity:
        raise ValueError("Output belongs to a different experiment; choose a new directory")
    _json(protocol_path, identity)
    documents, corpus_stats = load_corpus(args.source)
    training_docs, validation_docs = split_documents(documents)
    if len(training_docs) < max(args.grid**2, args.dimensions + 1):
        raise ValueError("Training corpus is too small for this grid/PCA size; reduce --grid and --dimensions")
    corpus_dir = root / "corpus"
    corpus_dir.mkdir(exist_ok=True)
    write_documents(training_docs, corpus_dir / "baseline-train.txt", corpus_dir / "train-manifest.jsonl")
    write_documents(validation_docs, corpus_dir / "valid.txt", corpus_dir / "valid-manifest.jsonl")
    _json(corpus_dir / "stats.json", dict(corpus_stats, train=len(training_docs), valid=len(validation_docs)))
    print(json.dumps({"stage": "corpus", "train": len(training_docs), "valid": len(validation_docs)}), flush=True)
    encoder_args = {"batch_size": args.embedding_batch, "device": args.device, "threads": 4, "offline": args.offline}
    embeddings, embedding_info = encode_documents(training_docs, root / "embedding", **encoder_args)
    calibration = calibrate(root / "audit" / "calibration", floor=args.threshold, **encoder_args)
    threshold = calibration["selected_threshold"]
    print(
        json.dumps({"stage": "calibration", "selected_threshold": threshold, "real_corpus_precision": "unlabelled"}),
        flush=True,
    )
    rng = np.random.default_rng(42)
    sample_ids = np.sort(rng.choice(len(training_docs), min(args.sample_size, len(training_docs)), replace=False))
    reduced, pca = fit_pca(embeddings, sample_ids, args.dimensions)
    som = BatchSOM(args.grid, args.grid, args.som_epochs, device=args.device).fit(reduced[sample_ids])
    assignments, errors = som.map(reduced)
    np.savez(
        root / "pca.npz",
        mean=pca.mean_,
        components=pca.components_,
        explained_variance=pca.explained_variance_ratio_,
        fit_indices=sample_ids,
    )
    np.savez(
        root / "som.npz",
        weights=som.weights,
        coordinates=som.coordinates,
        assignments=assignments,
        quantization_error=errors,
    )
    diagnostics = som.diagnostics(reduced)
    diagnostics["pca_explained_variance"] = float(pca.explained_variance_ratio_.sum())
    _json(root / "som-diagnostics.json", diagnostics)
    candidates, candidate_stats = find_candidates(
        embeddings, assignments, node_neighbors(som.coordinates), args.top_k, args.pool_limit
    )
    _, removed = semantic_dedup(training_docs, embeddings, candidates, threshold)
    retained, approved = apply_reviewed_removals(training_docs, removed, args.review_labels)
    recall = candidate_recall_audit(training_docs, embeddings, candidates, threshold)
    review = write_review(training_docs, embeddings, candidates, removed, root / "audit")
    if args.review_labels:
        shutil.copyfile(args.review_labels, root / "audit" / "applied-review-labels.jsonl")
    all_ids = np.arange(len(training_docs))
    balanced = balanced_subset(all_ids, assignments, args.retain_fraction)
    combined = balanced_subset(retained, assignments, args.retain_fraction)
    random_matched = np.sort(rng.choice(all_ids, len(balanced), replace=False))
    from sklearn.cluster import KMeans

    kmeans = KMeans(n_clusters=args.grid**2, n_init=5, max_iter=100, random_state=42).fit(reduced[sample_ids])
    kmeans_ids = kmeans.predict(reduced)
    km_candidates, km_stats = find_candidates(
        embeddings, kmeans_ids, prototype_neighbors(kmeans.cluster_centers_), args.top_k, args.pool_limit
    )
    _, km_removed = semantic_dedup(training_docs, embeddings, km_candidates, threshold)
    km_retained, km_approved = apply_reviewed_removals(training_docs, km_removed, args.review_labels)
    variants = {
        "A_baseline": all_ids,
        "B_som_dedup": retained,
        "C_som_balanced": balanced,
        "D_som_combined": combined,
        "R_random_matched": random_matched,
        "K_kmeans_dedup": km_retained,
    }
    data_stats = {}
    data_root = root / "data"
    for name, indices in variants.items():
        variant_text = corpus_dir / f"{name}-train.txt"
        write_documents([training_docs[i] for i in indices], variant_text)
        prepared = data_root / name
        if (prepared / "metadata.json").exists():
            metadata = json.loads((prepared / "metadata.json").read_text())
            if metadata["train_source_sha256"] != file_sha256(variant_text):
                raise ValueError(f"{name} cached token data does not match selection")
        else:
            tokenizer_dir = None if name == "A_baseline" else data_root / "A_baseline"
            metadata = prepare_data(variant_text, corpus_dir / "valid.txt", prepared, 512, tokenizer_dir)
        data_stats[name] = dict(
            coverage(indices, assignments, args.grid**2),
            train_tokens=metadata["train_tokens"],
            removed=len(all_ids) - len(indices),
            kept_doc_ids=[training_docs[i].id for i in indices],
        )
    manifests = [json.loads((data_root / name / "metadata.json").read_text()) for name in variants]
    shared = ["vocab_sha256", "merges_sha256", "valid_bin_sha256"]
    assert all(all(row[key] == manifests[0][key] for key in shared) for row in manifests)
    _json(root / "data-stats.json", data_stats)
    # Quantization error is diagnostic only; no outlier is deleted on this basis.
    variant_sets = {name: set(ids.tolist()) for name, ids in variants.items()}
    with (root / "document-map.jsonl").open("w", encoding="utf-8") as stream:
        for index, doc in enumerate(training_docs):
            stream.write(
                json.dumps(
                    {
                        "id": doc.id,
                        "node": int(assignments[index]),
                        "coordinate": som.coordinates[assignments[index]].tolist(),
                        "quantization_error": float(errors[index]),
                        "in_variants": [name for name, ids in variant_sets.items() if index in ids],
                    }
                )
                + "\n"
            )
    stats = {
        "corpus": corpus_stats,
        "training_documents": len(training_docs),
        "validation_documents": len(validation_docs),
        "embedding": embedding_info,
        "som": diagnostics,
        "candidates": candidate_stats,
        "candidate_recall": recall,
        "calibration": calibration,
        "review": review,
        "semantic_candidates": len(removed),
        "semantic_removed": len(approved),
        "kmeans_candidates_for_review": len(km_removed),
        "kmeans_removed": len(km_approved),
        "deletion_policy": "reviewed_only",
        "kmeans_candidates": km_stats,
        "preprocessing_seconds": time.perf_counter() - started,
        "shared_tokenizer_and_validation_verified": True,
    }
    _json(root / "curation-summary.json", stats)
    print(
        json.dumps(
            {
                "stage": "curation_complete",
                "semantic_removed": len(approved),
                "semantic_candidates": len(removed),
                "kmeans_removed": len(km_approved),
                "retained": {k: len(v) for k, v in variants.items()},
                "candidate_recall": recall["candidate_recall"],
            }
        ),
        flush=True,
    )
    results = {}
    reusable_runs = {}
    if not args.skip_training:
        mc = ModelConfig(vocab_size=manifests[0]["vocab_size"])
        for name in variants:
            results[name] = []
            for seed in args.seeds:
                tc = TrainConfig(
                    steps=args.steps,
                    seed=seed,
                    warmup_steps=min(40, args.steps // 10),
                    eval_interval=max(1, args.steps // 6),
                    eval_batches=20,
                    checkpoint_interval=max(1, args.steps // 3),
                    log_interval=max(1, args.steps // 6),
                    threads=2,
                    device=args.device,
                )
                run_dir = root / "models" / name / f"seed-{seed}"
                expected_config = {
                    "model": asdict(mc),
                    "train": asdict(tc),
                    "data": json.loads((data_root / name / "metadata.json").read_text()),
                }
                config_key = json.dumps(expected_config, sort_keys=True)
                if not run_dir.exists() and config_key in reusable_runs:
                    source_run = reusable_runs[config_key]
                    shutil.copytree(source_run, run_dir)
                    _json(
                        run_dir / "reuse-provenance.json",
                        {
                            "source": str(source_run),
                            "reason": "Identical model, optimizer, seed, tokenizer and token data hashes",
                        },
                    )
                if (run_dir / "summary.json").exists():
                    actual_config = json.loads((run_dir / "config.json").read_text())
                    if actual_config != expected_config:
                        raise ValueError("Existing model run does not match current protocol")
                    summary = json.loads((run_dir / "summary.json").read_text())
                else:
                    checkpoint = run_dir / "checkpoint.pt"
                    summary = train(data_root / name, run_dir, mc, tc, checkpoint if checkpoint.exists() else None)
                summary = dict(summary, seed=seed)
                if (run_dir / "reuse-provenance.json").exists():
                    summary["reused_from"] = json.loads((run_dir / "reuse-provenance.json").read_text())["source"]
                reusable_runs[config_key] = run_dir
                results[name].append(summary)
                _json(root / "training-results.json", results)
                if seed == args.seeds[0] and not (run_dir / "generated.txt").exists():
                    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
                    model = TransformerLM(**state["config"]["model"]).to(args.device)
                    model.load_state_dict(state["model"])
                    tokenizer = Tokenizer.from_files(
                        data_root / name / "vocab.json", data_root / name / "merges.json", ["<|endoftext|>"]
                    )
                    torch.manual_seed(43)
                    generated = generate(
                        model,
                        tokenizer.encode("Once upon a time"),
                        128,
                        0.8,
                        0.9,
                        tokenizer.byte_to_id[b"<|endoftext|>"],
                    )
                    (run_dir / "generated.txt").write_text(tokenizer.decode(generated), encoding="utf-8")
                print(
                    json.dumps(
                        {
                            "stage": "model_complete",
                            "variant": name,
                            "seed": seed,
                            "validation_loss": summary["final_validation_loss"],
                        }
                    ),
                    flush=True,
                )
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "numpy", "sentence-transformers", "transformers", "scikit-learn")
    }
    _json(root / "environment.json", versions)
    from .report import write_report

    write_report(root, stats, data_stats, results, identity)
    print(
        json.dumps({"stage": "complete", "output": str(root), "elapsed_seconds": time.perf_counter() - started}),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="BGE + PCA + SOM curation with controlled A1 comparisons")
    parser.add_argument("--source", default="tests/fixtures/tinystories_sample_5M.txt")
    parser.add_argument("--output", default="runs/som-curation-v1")
    parser.add_argument("--grid", type=int, default=8)
    parser.add_argument("--dimensions", type=int, default=32)
    parser.add_argument("--sample-size", type=int, default=1200)
    parser.add_argument("--som-epochs", type=int, default=10)
    parser.add_argument(
        "--threshold", type=float, default=0.94, help="Conservative threshold floor; sanity suite can increase it"
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--pool-limit", type=int, default=1024)
    parser.add_argument("--retain-fraction", type=float, default=0.8)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--embedding-batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--review-labels", help="Reviewed proposed-removals JSONL; only explicit true labels permit removal"
    )
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or not 0 < args.retain_fraction <= 1:
        parser.error("Threshold and retain fraction must be in (0, 1]")
    if min(args.top_k, args.pool_limit, args.embedding_batch) <= 0:
        parser.error("Candidate limits and embedding batch size must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Provide distinct random seeds in [0, 2**32)")
    if args.grid <= 0 or args.sample_size < args.grid**2 or args.steps < 2:
        parser.error("Need a positive grid, at least one training sample per node and steps >= 2")
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=4):
        run(args)


if __name__ == "__main__":
    main()
