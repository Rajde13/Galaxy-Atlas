"""Run the full, fixed evaluation protocol on one encoder's embeddings.

Galaxy10 (classes):     kNN top-1 (k = 1, 20, 200), linear-probe top-1, mAP@12 / precision@12
GZ DECaLS (vote counts): vote-fraction probe R² per question, at 1% / 10% / 100% of labels

Every encoder goes through exactly this function, and results land in one JSON per
(encoder, dataset) under ``<data root>/results/``, which ``report.py`` turns into the table.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..paths import data_root
from .knn import knn_accuracy
from .label_efficiency import label_efficiency, summarise
from .linear_probe import classification_probe, vote_probe
from .retrieval import map_at_k


def results_dir() -> Path:
    d = data_root() / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def evaluate_galaxy10(
    emb: np.ndarray, labels: np.ndarray, splits: dict, seeds=(0, 1, 2), **kw
) -> dict:
    tr, va, te = splits["train"], splits["val"], splits["test"]
    out = knn_accuracy(emb[tr], labels[tr], emb[te], labels[te])
    out.update(map_at_k(emb[te], labels[te], emb[tr], labels[tr], k=12))
    probes = [
        classification_probe(
            emb[tr], labels[tr], emb[va], labels[va], emb[te], labels[te], seed=s, **kw
        )
        for s in seeds
    ]
    vals = [p["probe_top1"] for p in probes]
    out.update(probe_top1=float(np.mean(vals)), probe_top1_std=float(np.std(vals)))
    return out


def evaluate_gz_decals(
    emb: np.ndarray,
    counts: np.ndarray,
    splits: dict,
    galaxy10_test: np.ndarray | None,
    fractions=(0.01, 0.1, 1.0),
    seeds=(0, 1, 2),
    **kw,
) -> dict:
    """``galaxy10_test`` marks galaxies that are Galaxy10 test galaxies; they are removed from
    the probe's training and validation sets (the leakage guard)."""
    if galaxy10_test is None:
        raise ValueError("leakage flags missing: prepare Galaxy10, then rebuild the GZ catalogue")
    tr = splits["train"][~galaxy10_test[splits["train"]]]
    va = splits["val"][~galaxy10_test[splits["val"]]]
    te = splits["test"]
    rows = label_efficiency(
        vote_probe,
        emb[tr],
        counts[tr],
        (emb[va], counts[va], emb[te], counts[te]),
        fractions=fractions,
        seeds=seeds,
        **kw,
    )
    out = {"vote_rows": rows, "n_removed_for_leakage": int(galaxy10_test[splits["train"]].sum())}
    for frac, (mean, std) in summarise(rows, "r2_mean").items():
        out[f"r2_mean@{frac:g}"] = mean
        out[f"r2_mean@{frac:g}_std"] = std
    return out


def save_result(encoder: str, dataset: str, metrics: dict) -> Path:
    path = results_dir() / f"{encoder}__{dataset}.json"
    path.write_text(
        json.dumps(
            {"encoder": encoder, "dataset": dataset, "time": time.time(), **metrics}, indent=1
        )
    )
    return path


def run(encoder: str, dataset: str, size: int = 128) -> Path:
    from ..embed.extract import load_embeddings

    emb = load_embeddings(encoder, dataset, size)
    if dataset == "galaxy10":
        from ..data.galaxy10 import Galaxy10

        ds = Galaxy10(size=size)
        metrics = evaluate_galaxy10(emb, ds.labels, ds.splits)
    elif dataset == "gz_decals":
        from ..data.gzdecals import GZDecals

        ds = GZDecals(size=size)
        flags = (
            ds.catalog["in_galaxy10_test"].to_numpy() if "in_galaxy10_test" in ds.catalog else None
        )
        metrics = evaluate_gz_decals(emb, ds.counts, ds.splits, flags)
    else:
        raise KeyError(dataset)
    return save_result(encoder, dataset, metrics)
