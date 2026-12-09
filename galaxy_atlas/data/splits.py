"""Fixed, reproducible train/val/test splits.

Splits are created once, saved as JSON next to the data, and reused by every experiment, so
all encoders are evaluated on exactly the same galaxies.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def stratified_split(
    labels: np.ndarray, fractions: dict[str, float], seed: int = 0
) -> dict[str, np.ndarray]:
    """Split indices so every class keeps the same proportions in each part."""
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {k: [] for k in fractions}
    names = list(fractions)
    for cls in np.unique(labels):
        idx = rng.permutation(np.nonzero(labels == cls)[0])
        cuts = np.round(np.cumsum([fractions[k] for k in names]) * len(idx)).astype(int)
        start = 0
        for name, end in zip(names, cuts, strict=True):
            parts[name].append(idx[start:end])
            start = end
    return {k: np.sort(np.concatenate(v)) for k, v in parts.items()}


def hash_split(
    ra: np.ndarray, dec: np.ndarray, fractions: dict[str, float], salt: str = "galaxy-atlas"
) -> np.ndarray:
    """Assign each galaxy to a split from a hash of its sky position.

    Unlike a random permutation, the assignment of a galaxy never changes when the catalogue
    grows or is re-ordered, which keeps the 300k → 1M expansion leak-free.
    Returns an array of split names.
    """
    names = list(fractions)
    edges = np.cumsum([fractions[k] for k in names])
    out = np.empty(len(ra), dtype=object)
    for i, (r, d) in enumerate(zip(np.round(ra, 5), np.round(dec, 5), strict=True)):
        h = hashlib.blake2b(f"{salt}:{r:.5f}:{d:.5f}".encode(), digest_size=8).digest()
        u = int.from_bytes(h, "big") / 2**64
        out[i] = names[int(np.searchsorted(edges, u, side="right"))]
    return out


def save_splits(splits: dict[str, np.ndarray], path: str | Path) -> None:
    Path(path).write_text(json.dumps({k: v.tolist() for k, v in splits.items()}), encoding="utf-8")


def load_splits(path: str | Path) -> dict[str, np.ndarray]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: np.asarray(v, dtype=np.int64) for k, v in raw.items()}
