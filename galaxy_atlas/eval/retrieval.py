"""Retrieval quality: are a galaxy's nearest look-alikes the same kind of galaxy?

This measures exactly what the atlas side panel shows ("its 12 nearest look-alikes"), so it is
reported as mAP@12 and precision@12 with Galaxy10 classes as relevance.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def map_at_k(
    query_x: np.ndarray,
    query_y: np.ndarray,
    gallery_x: np.ndarray,
    gallery_y: np.ndarray,
    k: int = 12,
    exclude_self: bool = False,
    chunk: int = 2048,
    device: str | None = None,
) -> dict[str, float]:
    """Mean average precision at ``k`` and precision at ``k``.

    AP@k = Σ_{i ≤ k, hit at i} precision@i / min(k, #relevant in gallery). Set
    ``exclude_self`` when the queries are also in the gallery (same arrays, same order).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    g = F.normalize(torch.as_tensor(np.asarray(gallery_x, np.float32), device=device), dim=1)
    gy = torch.as_tensor(np.asarray(gallery_y), device=device)
    class_counts = torch.bincount(gy)
    aps, precisions = [], []
    ranks = torch.arange(1, k + 1, device=device, dtype=torch.float32)
    for s in range(0, len(query_x), chunk):
        q = F.normalize(
            torch.as_tensor(np.asarray(query_x[s : s + chunk], np.float32), device=device), dim=1
        )
        qy = torch.as_tensor(np.asarray(query_y[s : s + chunk]), device=device)
        sim = q @ g.T
        if exclude_self:
            rows = torch.arange(len(q), device=device)
            sim[rows, rows + s] = -float("inf")
        idx = sim.topk(k, dim=1).indices
        hits = (gy[idx] == qy[:, None]).float()
        prec_at_i = hits.cumsum(1) / ranks
        n_rel = class_counts[qy].float() - (1 if exclude_self else 0)
        denom = n_rel.clamp(max=k).clamp(min=1)
        aps.append(((prec_at_i * hits).sum(1) / denom).cpu())
        precisions.append(hits.mean(1).cpu())
    return {
        f"map_at_{k}": float(torch.cat(aps).mean()),
        f"precision_at_{k}": float(torch.cat(precisions).mean()),
    }
