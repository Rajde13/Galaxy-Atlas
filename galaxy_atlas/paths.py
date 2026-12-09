"""Where data, checkpoints and outputs live on each platform.

Large files must never sit inside the repo (this checkout is in a OneDrive folder, which would
try to sync tens of GB). The data root is chosen in this order:

1. the ``GALAXY_ATLAS_DATA`` environment variable,
2. ``/kaggle/working`` (outputs) and ``/kaggle/input`` (read-only datasets) on Kaggle,
3. ``/content`` on Colab,
4. ``~/galaxy-atlas-data`` everywhere else.
"""

from __future__ import annotations

import os
from pathlib import Path


def platform() -> str:
    """Return ``"kaggle"``, ``"colab"`` or ``"local"``."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or Path("/content").exists():
        return "colab"
    return "local"


def data_root() -> Path:
    env = os.environ.get("GALAXY_ATLAS_DATA")
    if env:
        root = Path(env)
    elif platform() == "kaggle":
        root = Path("/kaggle/working/data")
    elif platform() == "colab":
        root = Path("/content/data")
    else:
        root = Path.home() / "galaxy-atlas-data"
    root.mkdir(parents=True, exist_ok=True)
    return root


def input_dirs() -> list[Path]:
    """Read-only places a dataset may already be mounted (Kaggle Datasets), plus the data root."""
    dirs = []
    if platform() == "kaggle":
        dirs.extend(sorted(Path("/kaggle/input").glob("*")))
    dirs.append(data_root())
    return dirs


def find_file(name: str) -> Path | None:
    """Look for ``name`` in every input dir (one level deep) before downloading it again."""
    for d in input_dirs():
        for candidate in (d / name, *d.glob(f"*/{name}")):
            if candidate.exists():
                return candidate
    return None


def run_dir(run_name: str) -> Path:
    d = data_root() / "runs" / run_name
    d.mkdir(parents=True, exist_ok=True)
    return d
