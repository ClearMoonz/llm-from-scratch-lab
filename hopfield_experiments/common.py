"""Deterministic data, serialization and process measurements for the pilot."""

import hashlib
import json
from pathlib import Path

import numpy as np
import psutil
import torch


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def verify_files(files):
    changed = [name for name, digest in files.items() if not Path(name).is_file() or digest_file(name) != digest]
    if changed:
        raise ValueError("Frozen inputs changed: " + ", ".join(changed[:4]))


def random_batch(dataset, batch_size, context, rng):
    starts = torch.randint(len(dataset) - context, (batch_size,), generator=rng).numpy()
    return fixed_batch(dataset, starts, context)


def fixed_batch(dataset, starts, context):
    positions = np.asarray(starts)[:, None] + np.arange(context + 1)[None, :]
    tokens = torch.from_numpy(np.asarray(dataset[positions], dtype=np.int64))
    return tokens[:, :-1], tokens[:, 1:]


def batch_digest(previous, x, y):
    return hashlib.sha256(bytes.fromhex(previous) + x.contiguous().numpy().tobytes() + y.contiguous().numpy().tobytes()).hexdigest()


def memory_measurement():
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    return {"process_rss_bytes": info.rss, "process_peak_rss_bytes": peak if peak is not None else info.rss,
            "peak_kind": "OS_process_peak_working_set" if peak is not None else "RSS_sample_not_true_peak"}
