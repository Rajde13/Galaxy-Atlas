"""Where data lives on each platform: a *saved* folder, a *scratch* folder, read-only inputs.

| platform | saved (``data_root``)                         | scratch (big, fast, temporary) |
|----------|-----------------------------------------------|--------------------------------|
| Kaggle   | ``/kaggle/working/data`` (20 GB limit, kept   | ``/tmp/galaxy-atlas``          |
|          | as the notebook's output)                     |                                |
| Colab    | ``/content/drive/MyDrive/galaxy-atlas-data``  | ``/content/scratch``           |
|          | when Drive is mounted (5 TB), else ``/content/data`` |                         |
| laptop   | ``~/galaxy-atlas-data`` (never inside the OneDrive repo folder) | ``<saved>/scratch`` |

- **Saved** holds small, valuable results: prepared datasets (JPEG shards + catalogues),
  embeddings, results tables.
- **Scratch** holds what is large and can be rebuilt: raw downloads (the Galaxy Zoo archive is
  11.2 GB, ~22 GB unpacked, which would overflow Kaggle's 20 GB saved folder) and the decoded
  uint8 training arrays.
- **Inputs** are read-only places where a prepared dataset may already be: Kaggle Datasets
  attached under ``/kaggle/input``, plus any folders in ``GALAXY_ATLAS_INPUTS``. They are
  searched before anything is rebuilt.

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


def input_dirs() -> list[Path]:
    """Read-only places to look for data first, then the saved and scratch folders."""
    dirs = [Path(p) for p in os.environ.get("GALAXY_ATLAS_INPUTS", "").split(os.pathsep) if p]
    if platform() == "kaggle":
        dirs.extend(sorted(Path("/kaggle/input").glob("*")))
    return [*dirs, data_root(), scratch_root()]


def find_file(name: str) -> Path | None:
    """Look for ``name`` in every input dir (up to two levels deep) before downloading it."""
    for d in input_dirs():
        for candidate in (d / name, *d.glob(f"*/{name}"), *d.glob(f"*/*/{name}")):
            if candidate.is_file():
                return candidate
    return None


def locate(name: str, marker: str) -> Path:
    """The folder ``name`` that contains ``marker`` (e.g. a prepared dataset), searched in the
    inputs first; if none exists yet, where it should be created in the saved folder."""
    for d in input_dirs():
        for candidate in (d / name, *d.glob(f"*/{name}")):
            if (candidate / marker).exists():
                return candidate
    return data_root() / name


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
