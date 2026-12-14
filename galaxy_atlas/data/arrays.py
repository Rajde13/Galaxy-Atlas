"""Image storage shared by every dataset.

Two formats, each used where it is best:

- **JPEG packs** (``packs/pack-00000.jpg.npy`` + ``pack-00000.idx.npy`` ...): each pack is
  one flat uint8 ``.npy`` of up to 10,000 JPEGs back to back, plus an index of
  ``(row, start, end)``. Compact (~7 KB per 128 px galaxy, ~1.6 GB for 228k), so they are what
  goes on Kaggle Datasets and the Hugging Face Hub. ``.npy``, not ``.tar``: Kaggle unpacks
  archives in a dataset into loose files, and reading 228k loose files from ``/kaggle/input``
  measured ~67 ms each (~4 h per session), while a few large files read sequentially.
- **A uint8 ``.npy`` memmap** (``N, H, W, 3``): decoded once per session onto the machine's
  local disk. Training reads it with no JPEG decoding, so 2 CPU cores never starve the GPU.

Older copies may hold ``shards/`` instead: tar shards, or the folders Kaggle unpacked them
into. :func:`iter_jpegs` reads all three, so ``repack`` can turn either into packs.

Every image is addressed by its row index in the dataset's metadata table.
"""

from __future__ import annotations

import io
import os
import tarfile
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PACK_SIZE = 10_000
READ_THREADS = 64  # loose files on a network mount: latency-bound, so read many at once


def load_resized(path_or_bytes: str | Path | bytes, size: int) -> np.ndarray:
    """Read a JPEG/PNG and resize to ``size``×``size`` RGB uint8 with Lanczos filtering."""
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def encode_jpeg(img: np.ndarray, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _save_npy(path: Path, arr: np.ndarray) -> None:
    with open(path, "wb") as f:  # a file object, so numpy never appends another ".npy"
        np.save(f, arr)


def write_packs(
    jpegs: Iterable[tuple[int, bytes]], out_dir: str | Path, pack_size: int = PACK_SIZE
) -> int:
    """Write ``(row, jpeg_bytes)`` pairs as packs of ``pack_size``. Returns how many were written.

    Each pack is written under a ``.partial`` name and renamed (index first, data last), so a
    session that dies mid-pack never leaves one that looks complete."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n, pack, rows, chunks = 0, 0, [], []

    def flush() -> None:
        nonlocal pack, rows, chunks
        lengths = np.asarray([len(c) for c in chunks], np.int64)
        ends = np.cumsum(lengths)
        idx = np.stack([np.asarray(rows, np.int64), ends - lengths, ends], axis=1)
        data = np.frombuffer(b"".join(chunks), dtype=np.uint8)
        stem = out / f"pack-{pack:05d}"
        for suffix, arr in ((".idx.npy", idx), (".jpg.npy", data)):
            tmp = stem.with_name(stem.name + suffix + ".partial")
            _save_npy(tmp, arr)
            tmp.replace(stem.with_name(stem.name + suffix))
        pack, rows, chunks = pack + 1, [], []

    for row, data in jpegs:
        rows.append(row)
        chunks.append(data)
        n += 1
        if len(rows) == pack_size:
            flush()
    if rows:
        flush()
    return n


def pack_paths(root: str | Path) -> list[Path]:
    """The complete packs (data file present) under ``root/packs``, in order."""
    return sorted((Path(root) / "packs").glob("pack-*.jpg.npy"))


def stored_format(root: str | Path) -> str | None:
    """How a prepared dataset folder stores its images: ``"packs"``, ``"tar"`` (tar shards),
    ``"unpacked"`` (tar shards Kaggle unpacked into folders of JPEGs), or None."""
    root = Path(root)
    if pack_paths(root):
        return "packs"
    shards = root / "shards"
    if any(shards.glob("shard-*.tar")):
        return "tar"
    if any(p.is_dir() for p in shards.glob("shard-*")):
        return "unpacked"
    return None


def iter_jpegs(root: str | Path, threads: int = READ_THREADS) -> Iterator[tuple[int, bytes]]:
    """Yield ``(row, jpeg_bytes)`` from a prepared dataset folder, whatever its format."""
    root = Path(root)
    fmt = stored_format(root)
    if fmt == "packs":
        for data_path in pack_paths(root):
            idx = np.load(data_path.with_name(data_path.name.replace(".jpg.npy", ".idx.npy")))
            data = np.load(data_path)
            for row, start, end in idx:
                yield int(row), data[start:end].tobytes()
    elif fmt == "tar":
        for path in sorted((root / "shards").glob("shard-*.tar")):
            with tarfile.open(path) as tar:
                for member in tar:
                    if member.isfile() and member.name.endswith(".jpg"):
                        yield int(Path(member.name).stem), tar.extractfile(member).read()
    elif fmt == "unpacked":
        with ThreadPoolExecutor(threads) as pool:
            for folder in sorted(p for p in (root / "shards").glob("shard-*") if p.is_dir()):
                files = sorted(folder.glob("*.jpg"))
                for f, data in zip(files, pool.map(Path.read_bytes, files), strict=True):
                    yield int(f.stem), data
    else:
        raise FileNotFoundError(f"no packs or shards in {root}")


def decode_to_memmap(root: str | Path, out_npy: str | Path, n: int, size: int) -> Path:
    """Decode a dataset's JPEGs into a ``(n, size, size, 3)`` uint8 ``.npy`` (skipped if already
    complete). Decoding runs on every CPU core."""
    out_npy = Path(out_npy)
    done = out_npy.with_suffix(".complete")
    if out_npy.exists() and done.exists():
        return out_npy
    from ..paths import ensure_free

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    ensure_free(out_npy.parent, n * size * size * 3 / 1e9 + 1, "the decoded image array")
    arr = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    seen = np.zeros(n, dtype=bool)

    def decode(item: tuple[int, bytes]) -> int:
        idx, data = item
        arr[idx] = load_resized(data, size)
        return idx

    with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
        for idx in pool.map(decode, iter_jpegs(root), chunksize=256):
            seen[idx] = True
    arr.flush()
    if not seen.all():
        raise RuntimeError(f"{(~seen).sum()} of {n} images missing from {root}")
    done.touch()
    return out_npy


class MemmapImages(Dataset):
    """``(image uint8 (3, H, W), target, index)`` from a ``.npy`` memmap.

    Images stay uint8 until they reach the GPU (4× less host→device traffic); augmentation
    then runs batched on the GPU. ``targets`` may be class labels, vote-fraction rows or None.
    """

    def __init__(self, npy: str | Path, indices: np.ndarray | None = None, targets=None):
        self.images = np.load(npy, mmap_mode="r")
        self.indices = np.arange(len(self.images)) if indices is None else np.asarray(indices)
        self.targets = targets

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        img = torch.from_numpy(np.array(self.images[j])).permute(2, 0, 1)
        target = -1 if self.targets is None else self.targets[j]
        return img, torch.as_tensor(target), j
