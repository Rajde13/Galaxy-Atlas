"""Multi-GPU training on Kaggle's T4×2 with DistributedDataParallel (DDP).

Kaggle charges the GPU quota per session hour whether one GPU works or both, so every training
config sets ``train.devices: 2``. DDP runs one process per GPU (about 1.9× the throughput of
one T4, against roughly 1.5× for ``DataParallel``).

How a run starts: the notebook calls ``python -m galaxy_atlas train <config>`` as usual. If the
config asks for more than one device, the machine has them, and we are not already inside a
distributed launch, :func:`relaunch_with_torchrun` re-runs the same command under
``torchrun --standalone --nproc_per_node=<devices>``. On Colab (one T4) or the laptop nothing
changes: ``devices`` is capped at the GPUs actually present.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Any

import torch
import torch.distributed as dist


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if is_dist() else 0


def world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return rank() == 0


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def under_launcher() -> bool:
    """True inside a ``torchrun`` worker."""
    return "LOCAL_RANK" in os.environ and "WORLD_SIZE" in os.environ


def init_from_env() -> torch.device:
    """Join the process group torchrun set up; return this process's device."""
    if not under_launcher() or is_dist():
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank())
    dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    return torch.device(f"cuda:{local_rank()}" if use_cuda else "cpu")


def barrier() -> None:
    if is_dist():
        dist.barrier()


def broadcast_flag(flag: bool) -> bool:
    """Rank 0's decision, everywhere: collective steps (like checkpointing) must run on every
    rank or none, otherwise the ranks deadlock."""
    if not is_dist():
        return flag
    box = [flag]
    dist.broadcast_object_list(box, src=0)
    return bool(box[0])


def all_gather_object(obj: Any) -> list[Any]:
    if not is_dist():
        return [obj]
    out: list[Any] = [None] * world_size()
    dist.all_gather_object(out, obj)
    return out


def usable_devices(requested: int) -> int:
    return max(1, min(int(requested), torch.cuda.device_count()))


def relaunch_command(requested: int, argv: list[str]) -> list[str] | None:
    """The torchrun command to re-run ``argv`` on several GPUs, or None to run in-process."""
    n = usable_devices(requested)
    if n <= 1 or under_launcher():
        return None
    torchrun = shutil.which("torchrun")
    head = [torchrun] if torchrun else [sys.executable, "-m", "torch.distributed.run"]
    return [*head, "--standalone", f"--nproc_per_node={n}", "-m", "galaxy_atlas", *argv]


def relaunch_with_torchrun(requested: int, argv: list[str]) -> bool:
    """Re-run under torchrun if worthwhile. Returns True if it did (the caller should exit)."""
    cmd = relaunch_command(requested, argv)
    if cmd is None:
        return False
    print("[dist] relaunching on", cmd[cmd.index("--standalone") + 1].split("=")[1], "GPUs")
    subprocess.run(cmd, check=True)
    return True
