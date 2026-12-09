"""Image storage shared by every dataset.

Two formats, each used where it is best:

- **JPEG tar shards** (``shard-00000.tar`` ...): compact (~6 KB per 128 px galaxy, ~2 GB for
  300k), so they are what goes on Kaggle Datasets and the Hugging Face Hub, and what Colab
  downloads (a raw array would not fit in free Google Drive).
- **A uint8 ``.npy`` memmap** (``N, H, W, 3``): decoded once per session onto the machine's
  local disk. Training reads it with no JPEG decoding, so 2 CPU cores never starve the GPU.

Every image is addressed by its row index in the dataset's metadata table.
"""

from __future__ import annotations

import io
import tarfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_resized(path_or_bytes: str | Path | bytes, size: int) -> np.ndarray:
    """Read a JPEG/PNG and resize to ``size``×``size`` RGB uint8 with Lanczos filtering."""
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def write_shards(
    images: Iterable[np.ndarray],
    out_dir: str | Path,
    shard_size: int = 10_000,
    quality: int = 92,
) -> int:
    """Write ``(H, W, 3)`` uint8 images, in row order, as ``{index:09d}.jpg`` in tar shards.

    Returns the number of images written. Each shard is written to a temp name first, so a
    session that dies mid-shard never leaves a truncated shard that looks complete.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n, shard, tar, tmp = 0, -1, None, None
    try:
        for img in images:
            if n % shard_size == 0:
                if tar is not None:
                    tar.close()
                    tmp.replace(tmp.with_suffix(".tar"))
                shard += 1
                tmp = out / f"shard-{shard:05d}.partial"
                tar = tarfile.open(tmp, "w")
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=quality)
            info = tarfile.TarInfo(f"{n:09d}.jpg")
            info.size = buf.tell()
            buf.seek(0)
            tar.addfile(info, buf)
            n += 1
    finally:
        if tar is not None:
            tar.close()
            tmp.replace(tmp.with_suffix(".tar"))
    return n


def iter_shards(shard_dir: str | Path) -> Iterator[tuple[int, bytes]]:
    """Yield ``(index, jpeg_bytes)`` from every shard in ``shard_dir``."""
    for path in sorted(Path(shard_dir).glob("shard-*.tar")):
        with tarfile.open(path) as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(".jpg"):
                    yield int(Path(member.name).stem), tar.extractfile(member).read()


def shards_to_memmap(shard_dir: str | Path, out_npy: str | Path, n: int, size: int) -> Path:
    """Decode shards into a ``(n, size, size, 3)`` uint8 ``.npy`` (skipped if already complete)."""
    out_npy = Path(out_npy)
    done = out_npy.with_suffix(".complete")
    if out_npy.exists() and done.exists():
        return out_npy
    from ..paths import ensure_free

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    ensure_free(out_npy.parent, n * size * size * 3 / 1e9 + 1, "the decoded image array")
    arr = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    seen = np.zeros(n, dtype=bool)
    for idx, data in iter_shards(shard_dir):
        arr[idx] = load_resized(data, size)
        seen[idx] = True
    arr.flush()
    if not seen.all():
        raise RuntimeError(f"{(~seen).sum()} of {n} images missing from {shard_dir}")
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
