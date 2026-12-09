"""Weighted k-nearest-neighbour classification on frozen embeddings.

The standard SSL protocol (Wu et al. 2018, used by DINO): cosine similarity, the k most
similar training galaxies vote for their class with weight exp(sim / T). No training, no
hyper-parameters to tune on the test set, so it is the cleanest single number for comparing
encoders.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _normalise(x: np.ndarray | torch.Tensor, device) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    return F.normalize(t, dim=1)


@torch.no_grad()
def knn_predict(
    train_x: np.ndarray,
    train_y: np.ndarray,
    query_x: np.ndarray,
    ks: tuple[int, ...] = (1, 20, 200),
    temperature: float = 0.07,
    num_classes: int | None = None,
    chunk: int = 2048,
    device: str | None = None,
) -> dict[int, np.ndarray]:
    """Predicted class per query for each ``k`` in ``ks``."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gallery = _normalise(train_x, device)
    labels = torch.as_tensor(np.asarray(train_y), device=device, dtype=torch.long)
    c = num_classes or int(labels.max()) + 1
    kmax = min(max(ks), len(gallery))
    preds = {k: [] for k in ks}
    for start in range(0, len(query_x), chunk):
        q = _normalise(query_x[start : start + chunk], device)
        sim, idx = (q @ gallery.T).topk(kmax, dim=1)
        weights = (sim / temperature).exp()
        neighbour_labels = labels[idx]
        for k in ks:
            kk = min(k, kmax)
            votes = torch.zeros(len(q), c, device=device)
            votes.scatter_add_(1, neighbour_labels[:, :kk], weights[:, :kk])
            preds[k].append(votes.argmax(1).cpu())
    return {k: torch.cat(v).numpy() for k, v in preds.items()}


def knn_accuracy(train_x, train_y, test_x, test_y, ks=(1, 20, 200), **kw) -> dict[str, float]:
    preds = knn_predict(train_x, train_y, test_x, ks=ks, **kw)
    test_y = np.asarray(test_y)
    return {f"knn_top1_k{k}": float((p == test_y).mean()) for k, p in preds.items()}
