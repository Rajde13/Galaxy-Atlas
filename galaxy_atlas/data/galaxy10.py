"""Galaxy10 DECaLS: 17,736 galaxies, 256×256 g/r/z colour cutouts, 10 morphology classes.

This is the small, labelled set used to build and test the pipeline and to report kNN
accuracy. The raw file is ~2.7 GB; :func:`prepare` downloads it once and writes a resized
``uint8`` array (≈0.9 GB at 128 px) plus metadata, which load in seconds afterwards.

On Kaggle, attach the dataset that holds ``Galaxy10_DECals.h5`` (or the prepared files) to the
notebook and nothing is downloaded.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..paths import data_root, ensure_free, find_file, local_copy, locate, scratch_root
from .arrays import MemmapImages
from .splits import load_splits, save_splits, stratified_split

H5_NAME = "Galaxy10_DECals.h5"
URLS = [
    "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5",
    "https://www.astro.utoronto.ca/~hleung/shared/Galaxy10/Galaxy10_DECals.h5",
]
CLASSES = [
    "Disturbed",
    "Merging",
    "Round Smooth",
    "In-between Round Smooth",
    "Cigar Shaped Smooth",
    "Barred Spiral",
    "Unbarred Tight Spiral",
    "Unbarred Loose Spiral",
    "Edge-on without Bulge",
    "Edge-on with Bulge",
]
SPLIT_FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}


def _download(dest: Path) -> Path:
    tmp = dest.with_suffix(".part")
    last_error: Exception | None = None
    for url in URLS:
        try:
            print(f"[galaxy10] downloading {url} (~2.7 GB)")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_error = exc
            print(f"[galaxy10] failed from {url}: {exc}")
    raise RuntimeError("could not download Galaxy10 DECaLS from any mirror") from last_error


def raw_path(download: bool = True) -> Path:
    found = find_file(H5_NAME)
    if found:
        return found
    if not download:
        raise FileNotFoundError(f"{H5_NAME} not found in {data_root()} or attached inputs")
    ensure_free(scratch_root(), 4, "the Galaxy10 download (2.7 GB)")
    return _download(scratch_root() / H5_NAME)  # raw file: scratch, not the saved folder


def prepared_dir(size: int) -> Path:
    """An attached/saved prepared copy if one exists, else where to create it."""
    return locate(f"galaxy10_{size}", "splits.json")


def resize_uint8(images: np.ndarray, size: int, batch: int = 512) -> np.ndarray:
    """``(N, H, W, 3)`` uint8 → ``(N, size, size, 3)`` uint8 with antialiased bilinear resizing."""
    out = np.empty((len(images), size, size, 3), dtype=np.uint8)
    for i in range(0, len(images), batch):
        x = (
            torch.from_numpy(np.ascontiguousarray(images[i : i + batch]))
            .permute(0, 3, 1, 2)
            .float()
        )
        x = F.interpolate(
            x, size=(size, size), mode="bilinear", antialias=True, align_corners=False
        )
        out[i : i + batch] = x.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    return out


def prepare(size: int = 128, seed: int = 0, download: bool = True) -> Path:
    """Write ``images.npy``, ``meta.npz`` and ``splits.json`` at ``size`` px, unless present."""
    out = prepared_dir(size)
    if (
        (out / "images.npy").exists()
        and (out / "meta.npz").exists()
        and (out / "splits.json").exists()
    ):
        return out
    import h5py  # optional dependency: pip install 'galaxy-atlas[data]'

    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(raw_path(download), "r") as f:
        labels = f["ans"][:].astype(np.int64)
        meta = {
            "labels": labels,
            "ra": f["ra"][:].astype(np.float64),
            "dec": f["dec"][:].astype(np.float64),
            "redshift": f["redshift"][:].astype(np.float64),
        }
        images = f["images"]
        resized = np.empty((len(labels), size, size, 3), dtype=np.uint8)
        chunk = 1024
        for i in range(0, len(labels), chunk):
            resized[i : i + chunk] = resize_uint8(images[i : i + chunk], size)
    np.save(out / "images.npy", resized)
    np.savez(out / "meta.npz", **meta)
    save_splits(stratified_split(labels, SPLIT_FRACTIONS, seed=seed), out / "splits.json")
    print(f"[galaxy10] prepared {len(labels)} images at {size}px in {out}")
    return out


class Galaxy10(MemmapImages):
    """Returns ``(image uint8 (3, H, W), label, index)``; augmentation happens later on the GPU."""

    def __init__(self, size: int = 128, split: str | None = None, root: Path | None = None):
        root = Path(root) if root else prepared_dir(size)
        meta = np.load(root / "meta.npz")
        self.labels, self.ra, self.dec, self.redshift = (
            meta["labels"],
            meta["ra"],
            meta["dec"],
            meta["redshift"],
        )
        self.splits = load_splits(root / "splits.json")
        indices = self.splits[split] if split else None
        images = local_copy(root / "images.npy")  # off Google Drive before random reads
        super().__init__(images, indices=indices, targets=self.labels)
