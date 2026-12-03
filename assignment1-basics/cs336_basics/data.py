import numpy as np
import torch


def get_batch(dataset, batch_size, context_length, device):
    if dataset.ndim != 1 or len(dataset) <= context_length or batch_size <= 0 or context_length <= 0:
        raise ValueError("Need a 1D dataset longer than the positive context length, and a positive batch size")
    starts = np.random.randint(0, len(dataset) - context_length, size=batch_size)
    indices = starts[:, None] + np.arange(context_length)[None, :]
    x = torch.from_numpy(np.asarray(dataset[indices], dtype=np.int64)).to(device)
    y = torch.from_numpy(np.asarray(dataset[indices + 1], dtype=np.int64)).to(device)
    return x, y
