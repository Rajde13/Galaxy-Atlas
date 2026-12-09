"""Label-efficiency curves: probe quality when only 1%, 10% or 100% of labels are available.

Self-supervised encoders tend to show their largest advantage when labels are scarce, which is
the realistic case for new surveys. Each fraction is repeated over several seeds (different
random subsets) and reported as mean ± std.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def subsample(n: int, fraction: float, seed: int, min_size: int = 50) -> np.ndarray:
    size = max(min_size, int(round(n * fraction)))
    return np.sort(np.random.default_rng(seed).choice(n, size=min(size, n), replace=False))


def label_efficiency(
    probe: Callable[..., dict[str, float]],
    train_x: np.ndarray,
    train_target: np.ndarray,
    other_args: tuple,
    fractions: tuple[float, ...] = (0.01, 0.1, 1.0),
    seeds: tuple[int, ...] = (0, 1, 2),
    **probe_kw,
) -> list[dict]:
    """Run ``probe(train_x[sub], train_target[sub], *other_args, seed=s)`` for every cell.

    The full-data fraction uses every training galaxy, so only its probe seed varies.
    """
    rows = []
    for frac in fractions:
        for seed in seeds:
            idx = np.arange(len(train_x)) if frac >= 1.0 else subsample(len(train_x), frac, seed)
            metrics = probe(train_x[idx], train_target[idx], *other_args, seed=seed, **probe_kw)
            rows.append({"label_fraction": frac, "seed": seed, "n_train": len(idx), **metrics})
    return rows


def summarise(rows: list[dict], metric: str) -> dict[float, tuple[float, float]]:
    """``{fraction: (mean, std)}`` of ``metric`` across seeds."""
    out = {}
    for frac in sorted({r["label_fraction"] for r in rows}):
        vals = [r[metric] for r in rows if r["label_fraction"] == frac]
        out[frac] = (float(np.mean(vals)), float(np.std(vals)))
    return out
