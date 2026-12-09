"""Move checkpoints and artifacts between Kaggle, Colab and the laptop via the Hugging Face Hub.

Both Kaggle and Colab can read from and write to the Hub, so it is the shared store that lets a
run started on one platform resume on the other. The token comes from the ``HF_TOKEN``
environment variable, which the notebook wrapper fills from Kaggle Secrets or Colab Secrets.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path


def _api():
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError("pip install 'galaxy-atlas[train]' to use the Hugging Face Hub") from exc
    return HfApi()


def push_checkpoint_fn(repo_id: str, run_name: str) -> Callable[[Path], None]:
    """Return a ``Checkpointer.sync`` callback that uploads to ``<repo>/<run_name>/latest.pt``.

    After each upload, older versions of that file are **permanently deleted** from the repo.
    A Hub repo is a git repo: overwriting ``latest.pt`` otherwise keeps every old copy in its
    history (a ResNet-50 checkpoint is ~300 MB, so one run would pile up ~10 GB) until the free
    private-storage limit stops uploads. With the clean-up, each run occupies one checkpoint.
    Nothing here can incur a charge; a free account is never billed, only limited.
    """
    api = _api()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    path_in_repo = f"{run_name}/latest.pt"

    def push(path: Path) -> None:
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"{run_name}: {path.stem}",
        )
        try:
            delete_old_versions(api, repo_id, path_in_repo)
        except Exception as exc:  # clean-up is best effort; the upload itself succeeded
            print(f"[hub] could not delete old versions of {path_in_repo}: {exc}")

    return push


def default_repo() -> str | None:
    """``GALAXY_ATLAS_HUB_REPO``, else ``hub.repo`` from ``configs/_base.yaml`` (the notebook
    runs from the repo checkout, so the file is there)."""
    import os

    if os.environ.get("GALAXY_ATLAS_HUB_REPO"):
        return os.environ["GALAXY_ATLAS_HUB_REPO"]
    base = Path("configs/_base.yaml")
    if base.exists():
        import yaml

        return (yaml.safe_load(base.read_text(encoding="utf-8")).get("hub") or {}).get("repo")
    return None


def push_file(repo_id: str, path: str | Path, path_in_repo: str) -> None:
    """Upload one file (e.g. a finished ``encoder.pt``), keeping only its latest version."""
    api = _api()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"upload {path_in_repo}",
    )
    try:
        delete_old_versions(api, repo_id, path_in_repo)
    except Exception as exc:
        print(f"[hub] could not delete old versions of {path_in_repo}: {exc}")


def pull_file(repo_id: str, path_in_repo: str) -> Path | None:
    """Download one file from the repo (cached by huggingface_hub); None if absent."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

    try:
        return Path(hf_hub_download(repo_id, path_in_repo, repo_type="model"))
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None


def delete_old_versions(api, repo_id: str, path_in_repo: str) -> int:
    """Permanently delete stored versions of ``path_in_repo`` other than the current one.

    Returns how many were deleted."""
    (info,) = api.get_paths_info(repo_id, [path_in_repo], repo_type="model")
    current = info.lfs.sha256 if getattr(info, "lfs", None) else None
    if current is None:
        return 0
    old = [
        f
        for f in api.list_lfs_files(repo_id, repo_type="model")
        if f.filename == path_in_repo and current not in (f.file_oid, f.oid)
    ]
    if old:
        api.permanently_delete_lfs_files(repo_id, old, rewrite_history=True, repo_type="model")
    return len(old)


def pull_checkpoint(repo_id: str, run_name: str, into: str | Path) -> Path | None:
    """Download ``<run_name>/latest.pt`` into ``into`` as a step file the Checkpointer will find."""
    import torch
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

    try:
        local = hf_hub_download(repo_id, f"{run_name}/latest.pt", repo_type="model")
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None
    step = torch.load(local, map_location="cpu", weights_only=False)["step"]
    dest = Path(into) / f"step_{step:09d}.pt"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(Path(local).read_bytes())
    return dest


def push_folder(
    repo_id: str, folder: str | Path, path_in_repo: str, repo_type: str = "model"
) -> None:
    """Upload a folder of artifacts (embeddings, layouts, octree pages)."""
    api = _api()
    api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(folder), path_in_repo=path_in_repo, repo_id=repo_id, repo_type=repo_type
    )
