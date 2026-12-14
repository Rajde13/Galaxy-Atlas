"""Where data lives on each platform: a *saved* folder, a *scratch* folder, read-only inputs.

| platform | saved (``data_root``)                         | scratch (big, fast, temporary) |
|----------|-----------------------------------------------|--------------------------------|
| Kaggle   | ``/kaggle/working/data`` (20 GB limit, kept   | ``/tmp/galaxy-atlas``          |
|          | as the notebook's output)                     |                                |
| Colab    | ``/content/drive/MyDrive/galaxy-atlas-data``  | ``/content/scratch``           |
|          | when Drive is mounted (5 TB), else ``/content/data`` |                         |
| laptop   | ``~/galaxy-atlas-data`` (never inside the OneDrive repo folder) | ``<saved>/scratch`` |

- **Saved** holds small, valuable results: prepared datasets (JPEG packs + catalogues),
  embeddings, results tables.
- **Scratch** holds what is large and can be rebuilt: raw downloads (the Galaxy Zoo archive is
  11.2 GB, ~22 GB unpacked, which would overflow Kaggle's 20 GB saved folder) and the decoded
  uint8 training arrays.
- **Inputs** are read-only places where a prepared dataset may already be: Kaggle Datasets
  attached under ``/kaggle/input``, plus any folders in ``GALAXY_ATLAS_INPUTS``. They are
  searched before anything is rebuilt, up to ``INPUT_DEPTH`` folders deep, because Kaggle may
  mount a dataset at ``/kaggle/input/<slug>/`` or deeper (e.g. ``.../<owner>/<slug>/``).

Google Drive is a network mount and slow for random reads, so :func:`local_copy` copies a file
from Drive to scratch before training reads it.

Environment overrides: ``GALAXY_ATLAS_DATA``, ``GALAXY_ATLAS_SCRATCH``, ``GALAXY_ATLAS_INPUTS``
(``os.pathsep``-separated).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

DRIVE = Path("/content/drive/MyDrive")


def platform() -> str:
    """Return ``"kaggle"``, ``"colab"`` or ``"local"``."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or Path("/content").exists():
        return "colab"
    return "local"


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_root() -> Path:
    """The saved folder (see module docstring)."""
    env = os.environ.get("GALAXY_ATLAS_DATA")
    if env:
        return _mk(Path(env))
    plat = platform()
    if plat == "kaggle":
        return _mk(Path("/kaggle/working/data"))
    if plat == "colab":
        if DRIVE.exists():
            return _mk(DRIVE / "galaxy-atlas-data")
        print("[paths] Google Drive is not mounted: results will be lost when Colab disconnects")
        return _mk(Path("/content/data"))
    return _mk(Path.home() / "galaxy-atlas-data")


def scratch_root() -> Path:
    """The scratch folder: large and fast, but erased when the session ends."""
    env = os.environ.get("GALAXY_ATLAS_SCRATCH")
    if env:
        return _mk(Path(env))
    plat = platform()
    if plat == "kaggle":
        return _mk(Path("/tmp/galaxy-atlas"))
    if plat == "colab":
        return _mk(Path("/content/scratch"))
    return _mk(data_root() / "scratch")


INPUT_DEPTH = 7  # folders between an input root and the item (Kaggle may nest owner/slug/version)


def input_roots() -> list[Path]:
    """Read-only places that may hold prepared data: ``GALAXY_ATLAS_INPUTS``, then (on Kaggle)
    ``/kaggle/input`` itself, so a dataset is found however deep Kaggle mounts it."""
    dirs = [Path(p) for p in os.environ.get("GALAXY_ATLAS_INPUTS", "").split(os.pathsep) if p]
    if platform() == "kaggle":
        dirs.append(Path("/kaggle/input"))
    return dirs


def _below(root: Path, name: str, max_depth: int) -> list[Path]:
    """``root/name``, ``root/*/name``, ... with up to ``max_depth`` folders in between,
    shallowest first (then alphabetical, so the result never depends on disk order)."""
    if not root.is_dir():
        return []
    found: list[Path] = []
    for depth in range(max_depth + 1):
        found.extend(sorted(root.glob("/".join(["*"] * depth + [name]))))
    return found


def _search(name: str, saved_depth: int) -> list[Path]:
    """Every path called ``name``: in the inputs (deep), then the saved and scratch folders
    (shallow, ``saved_depth``: they hold runs and caches we must not wander into)."""
    hits = [p for root in input_roots() for p in _below(root, name, INPUT_DEPTH)]
    for root in (data_root(), scratch_root()):
        hits.extend(_below(root, name, saved_depth))
    return hits


def find_file(name: str) -> Path | None:
    """Look for the file ``name`` in the inputs, saved and scratch folders before downloading it."""
    return next((p for p in _search(name, saved_depth=2) if p.is_file()), None)


def find_dir(name: str, marker: str) -> Path | None:
    """The first folder ``name`` that contains ``marker`` (e.g. a prepared dataset), or None."""
    return next((p for p in _search(name, saved_depth=1) if (p / marker).exists()), None)


def locate(name: str, marker: str) -> Path:
    """The folder ``name`` that contains ``marker``, searched in the inputs first; if none
    exists yet, where it should be created in the saved folder."""
    return find_dir(name, marker) or data_root() / name


# Prepared dataset folders and the entry that marks a usable copy.
PREPARED = (("galaxy10_{size}", "splits.json"), ("gz_decals_{size}", "packs"))


def where_report(size: int = 128) -> str:
    """What ``python -m galaxy_atlas where`` prints: platform, folders, attached inputs, and
    where each prepared dataset was found. Cheap to run, so a CPU session can check that an
    attached dataset is visible before any GPU time is spent."""
    lines = [f"platform: {platform()}"]
    for label, root in (("saved  ", data_root()), ("scratch", scratch_root())):
        free = shutil.disk_usage(root).free / 1e9
        lines.append(f"{label} {root}  ({free:.0f} GB free)")
    for root in input_roots():
        inside = sorted(p.name for p in root.glob("*")) if root.is_dir() else []
        lines.append(f"input   {root}: {', '.join(inside) or 'nothing attached'}")
    saved = data_root()
    for pattern, marker in PREPARED:
        name = pattern.format(size=size)
        found = find_dir(name, marker)
        if found is None:
            old = find_dir(name, "shards")
            if old is not None:
                lines.append(f"{name:<15} only old shards at {old}: run `repack --size {size}`")
            else:
                lines.append(f"{name:<15} NOT FOUND (would be prepared in {saved / name})")
            continue
        where = "attached input"
        if found.is_relative_to(saved):
            where = "saved folder"
        elif found.is_relative_to(scratch_root()):
            where = "scratch"
        packs = len(list((found / "packs").glob("pack-*.jpg.npy")))
        extra = f", {packs} packs" if packs else ""
        lines.append(f"{name:<15} {found}  ({where}{extra})")
    return "\n".join(lines)


def is_slow(path: str | Path) -> bool:
    """True for network-mounted storage (Google Drive), where random reads are slow."""
    return str(Path(path).as_posix()).startswith(DRIVE.as_posix())


def local_copy(path: str | Path) -> Path:
    """``path`` itself, or for files on Drive a copy in scratch (made once per session)."""
    path = Path(path)
    if not is_slow(path):
        return path
    dest = scratch_root() / "drive-cache" / path.relative_to(DRIVE)
    if not dest.exists() or dest.stat().st_size != path.stat().st_size:
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[paths] copying {path.name} from Drive to local disk")
        shutil.copyfile(path, dest)
    return dest


def ensure_free(path: str | Path, need_gb: float, what: str) -> None:
    """Fail early, with a clear message, instead of filling the disk half-way through."""
    free_gb = shutil.disk_usage(_mk(Path(path))).free / 1e9
    if free_gb < need_gb:
        raise OSError(
            f"{what} needs ~{need_gb:.0f} GB free in {path}, only {free_gb:.1f} GB available. "
            "Set GALAXY_ATLAS_SCRATCH to a larger disk."
        )


def run_dir(run_name: str) -> Path:
    return _mk(data_root() / "runs" / run_name)
