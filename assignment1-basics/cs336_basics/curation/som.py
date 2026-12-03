"""Batched SOM and BMU mapping without allocating N x N distances."""

import numpy as np
import torch


def normalize(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite 2D array")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Zero vectors do not have meaningful cosine similarity")
    return values / norms


def fit_pca(embeddings, sample_indices, dimensions=32):
    from sklearn.decomposition import PCA

    if not 1 <= dimensions <= min(len(sample_indices), embeddings.shape[1]):
        raise ValueError("PCA dimension exceeds the training sample rank bound")
    pca = PCA(n_components=dimensions, svd_solver="full")
    pca.fit(embeddings[sample_indices])
    reduced = normalize(pca.transform(embeddings))
    return reduced, pca


class BatchSOM:
    def __init__(
        self,
        width=8,
        height=8,
        epochs=10,
        alpha_start=0.5,
        alpha_end=0.05,
        radius_end=1.0,
        seed=42,
        device="cpu",
        batch_size=1024,
    ):
        if min(width, height, epochs, batch_size) <= 0 or radius_end <= 0:
            raise ValueError("Grid, epochs, batch size and radius must be positive")
        if not 0 < alpha_end <= alpha_start <= 1:
            raise ValueError("Learning rates must satisfy 0 < end <= start <= 1")
        self.width, self.height, self.epochs = width, height, epochs
        self.alpha_start, self.alpha_end, self.radius_end = alpha_start, alpha_end, radius_end
        self.seed, self.device, self.batch_size = seed, device, batch_size
        self.coordinates = np.array([(x, y) for y in range(height) for x in range(width)], dtype=np.int64)
        self.weights = None
        self.history = []

    def map(self, values, top_two=False):
        if self.weights is None:
            raise RuntimeError("Fit the SOM before mapping")
        prototypes = torch.as_tensor(self.weights, device=self.device)
        assignments, errors, secondary = [], [], []
        with torch.no_grad():
            for begin in range(0, len(values), self.batch_size):
                x = torch.as_tensor(values[begin : begin + self.batch_size], dtype=torch.float32, device=self.device)
                distances = torch.cdist(x, prototypes)
                k = 2 if top_two and len(prototypes) > 1 else 1
                result = distances.topk(k, largest=False, dim=1)
                assignments.append(result.indices[:, 0].cpu().numpy())
                errors.append(result.values[:, 0].cpu().numpy())
                if k == 2:
                    secondary.append(result.indices[:, 1].cpu().numpy())
        result = (np.concatenate(assignments), np.concatenate(errors))
        return (*result, np.concatenate(secondary)) if secondary else result

    def fit(self, values):
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
            raise ValueError("Need nonempty finite training vectors")
        rng = np.random.default_rng(self.seed)
        nodes = self.width * self.height
        initial = rng.choice(len(values), nodes, replace=len(values) < nodes)
        weights = torch.as_tensor(values[initial].copy(), device=self.device)
        positions = torch.as_tensor(self.coordinates, dtype=torch.float32, device=self.device)
        grid_distances = (positions[:, None, :] - positions[None, :, :]).square().sum(-1)
        with torch.no_grad():
            for epoch in range(self.epochs):
                fraction = epoch / max(1, self.epochs - 1)
                radius = max(
                    self.radius_end, max(self.width, self.height) / 2 * (1 - fraction) + self.radius_end * fraction
                )
                alpha = self.alpha_start + (self.alpha_end - self.alpha_start) * fraction
                sums = torch.zeros_like(weights)
                counts = torch.zeros(nodes, device=self.device)
                error_sum = 0.0
                for begin in range(0, len(values), self.batch_size):
                    x = torch.as_tensor(values[begin : begin + self.batch_size], device=self.device)
                    distance = torch.cdist(x, weights)
                    minimum, ids = distance.min(dim=1)
                    error_sum += minimum.sum().item()
                    sums.index_add_(0, ids, x)
                    counts.index_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))
                neighborhood = torch.exp(-grid_distances / (2 * radius * radius))
                mass = neighborhood @ counts
                target = (neighborhood @ sums) / mass[:, None].clamp_min(1e-12)
                target = torch.where(mass[:, None] > 1e-12, target, weights)
                weights.lerp_(target, alpha)
                self.history.append(
                    {
                        "epoch": epoch + 1,
                        "radius": radius,
                        "alpha": alpha,
                        "quantization_error": error_sum / len(values),
                    }
                )
        self.weights = weights.cpu().numpy()
        return self

    def diagnostics(self, values):
        mapped = self.map(values, top_two=True)
        ids, errors = mapped[:2]
        topo = 0.0
        if len(mapped) == 3:
            separation = np.abs(self.coordinates[ids] - self.coordinates[mapped[2]]).max(axis=1)
            topo = float(np.mean(separation > 1))
        hits = np.bincount(ids, minlength=self.width * self.height)
        return {
            "mean_quantization_error": float(errors.mean()),
            "topographic_error": topo,
            "occupied_nodes": int(np.count_nonzero(hits)),
            "max_bucket": int(hits.max()),
            "bucket_counts": hits.tolist(),
            "history": self.history,
        }
