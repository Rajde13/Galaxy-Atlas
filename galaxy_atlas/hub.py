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
    """Return a ``Checkpointer.sync`` callback that uploads to ``<repo>/<run_name>/latest.pt``."""
    api = _api()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)

    def push(path: Path) -> None:
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=f"{run_name}/latest.pt",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"{run_name}: {path.stem}",
        )

    return push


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
