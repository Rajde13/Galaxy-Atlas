"""A resumable training loop for runs that outlive a single Kaggle or Colab session.

A Kaggle session ends after at most 12 hours, and Colab can disconnect at any moment, so every
run here can be killed and restarted without losing more than ``every_minutes`` of work. A
checkpoint holds everything needed for a bit-exact resume on the same device:

- model, optimizer, LR scheduler and AMP grad-scaler state,
- the global step,
- Python, NumPy and torch RNG states,
- the data order, because :class:`ResumableSampler` derives each epoch's permutation from
  ``(seed, epoch)`` and can start part-way through an epoch.

Checkpoints are written atomically (temp file, then rename), the newest ``keep`` are kept, and
an optional ``sync`` callback (e.g. :func:`galaxy_atlas.hub.push_checkpoint`) copies each one
off the machine so a new session can pull it back.

Multi-GPU (Kaggle T4×2): when launched under ``torchrun`` (see :mod:`galaxy_atlas.train.dist`)
the model is wrapped in DistributedDataParallel and each rank reads its own share of every
global batch. ``batch_size`` is the *global* batch, so results do not depend on how many GPUs
ran them. Only rank 0 logs and writes checkpoints; checkpoints hold every rank's RNG state, so
a two-GPU run also resumes exactly.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from . import dist

# --------------------------------------------------------------------------------------------
# Data order
# --------------------------------------------------------------------------------------------


class ResumableSampler(Sampler[int]):
    """Shuffles indices with a permutation fixed by ``(seed, epoch)``, starting at ``offset``.

    With ``world_size > 1``, every rank draws the same permutation and takes every
    ``world_size``-th index from ``offset + rank``. Rank r's j-th batch of ``B / world_size``
    items then falls inside the global window ``[offset + j·B, offset + (j+1)·B)``, so the
    ranks together see exactly the batches a single GPU would, and ``offset`` (a global
    position) resumes all of them consistently.
    """

    def __init__(
        self, n: int, seed: int = 0, shuffle: bool = True, rank: int = 0, world_size: int = 1
    ):
        self.n = n
        self.seed = seed
        self.shuffle = shuffle
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0
        self.offset = 0

    def set_position(self, epoch: int, offset: int) -> None:
        self.epoch, self.offset = epoch, offset

    def permutation(self, epoch: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.n)
        return np.random.default_rng((self.seed, epoch)).permutation(self.n)

    def _remaining(self) -> int:
        # Equal length on every rank, or one rank would wait forever for the others.
        return (self.n - self.offset) // self.world_size * self.world_size

    def __iter__(self) -> Iterator[int]:
        idx = self.permutation(self.epoch)[self.offset : self.offset + self._remaining()]
        return iter(idx[self.rank :: self.world_size].tolist())

    def __len__(self) -> int:
        return self._remaining() // self.world_size


# --------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------


def _rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


class Checkpointer:
    """Time-based, atomic checkpointing to ``directory`` with optional off-machine sync."""

    def __init__(
        self,
        directory: str | Path,
        every_minutes: float = 20.0,
        keep: int = 2,
        sync: Callable[[Path], None] | None = None,
        sync_every_minutes: float = 60.0,
    ):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.every_s = every_minutes * 60.0
        self.keep = keep
        self.sync = sync
        self.sync_every_s = sync_every_minutes * 60.0
        self._last = time.monotonic()
        self._last_sync = time.monotonic()

    def paths(self) -> list[Path]:
        return sorted(self.dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))

    def latest(self) -> Path | None:
        found = self.paths()
        return found[-1] if found else None

    def due(self) -> bool:
        return time.monotonic() - self._last >= self.every_s

    def save(self, state: dict, step: int, final: bool = False) -> Path:
        """Write a checkpoint locally; copy it off the machine (``sync``) at most every
        ``sync_every_minutes``, and always when ``final`` (end of run or of session)."""
        path = self.dir / f"step_{step:09d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)
        for old in self.paths()[: -self.keep]:
            old.unlink(missing_ok=True)
        self._last = time.monotonic()
        sync_due = final or time.monotonic() - self._last_sync >= self.sync_every_s
        if self.sync is not None and sync_due:
            self._last_sync = time.monotonic()
            try:
                self.sync(path)
            except Exception as exc:  # a failed upload must never kill training
                print(f"[checkpoint] sync failed, kept local copy only: {exc}")
        return path

    def load_latest(self, map_location: Any = "cpu") -> dict | None:
        path = self.latest()
        if path is None:
            return None
        return torch.load(path, map_location=map_location, weights_only=False)


# --------------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------------


@dataclass
class TrainConfig:
    max_steps: int
    batch_size: int = 256
    num_workers: int = 2
    seed: int = 0
    amp: bool = True  # fp16 autocast on CUDA; ignored on CPU
    grad_clip: float | None = None
    log_every: int = 50
    checkpoint_every_minutes: float = 20.0
    keep_checkpoints: int = 2
    drop_last: bool = True
    devices: int = 1  # GPUs to use; >1 means a torchrun launch (Kaggle T4x2)
    # Stop cleanly (final checkpoint + upload) before Kaggle's hard 12 h session limit;
    # the next session resumes. None = no limit.
    max_session_hours: float | None = 11.5

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


LossFn = Callable[[torch.nn.Module, Any, torch.device], tuple[torch.Tensor, dict[str, float]]]


class Trainer:
    """Step-based loop: ``loss_fn(model, batch, device) -> (loss, metrics)``.

    The loss function owns everything model-specific (augmenting views, SimCLR/BYOL/DINO
    losses, EMA teacher updates through ``on_step``), so one loop serves every training run.
    Under DDP, ``model`` is the wrapped module: the loss function must go through its
    ``forward`` (not call sub-modules directly), or gradients will not be synchronised.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        loss_fn: LossFn,
        dataset: Dataset,
        optimizer: torch.optim.Optimizer,
        cfg: TrainConfig,
        checkpointer: Checkpointer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        device: str | torch.device | None = None,
        log: Callable[[dict[str, float], int], None] | None = None,
        on_step: Callable[[int], None] | None = None,
        extra_state: dict[str, Any] | None = None,
    ):
        self.model = model
        self.loss_fn = loss_fn
        self.dataset = dataset
        self.opt = optimizer
        self.sched = scheduler
        self.cfg = cfg
        self.ckpt = checkpointer
        if dist.under_launcher() and not dist.is_dist():
            device = dist.init_from_env()  # join torchrun's process group first
        self.rank, self.world = dist.rank(), dist.world_size()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if cfg.batch_size % self.world:
            raise ValueError(f"batch_size {cfg.batch_size} not divisible by {self.world} GPUs")
        self.log = log or (
            lambda m, s: print(f"step {s}: " + ", ".join(f"{k}={v:.4g}" for k, v in m.items()))
        )
        self.on_step = on_step
        # Objects with state_dict()/load_state_dict() to checkpoint too (EMA teacher, etc.)
        self.extra_state = extra_state or {}
        self.use_amp = cfg.amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.sampler = ResumableSampler(
            len(dataset), seed=cfg.seed, rank=self.rank, world_size=self.world
        )
        self.step = 0
        self.model.to(self.device)
        if self.world > 1:
            ids = [self.device.index] if self.device.type == "cuda" else None
            self.model = torch.nn.parallel.DistributedDataParallel(self.model, device_ids=ids)

    @property
    def module(self) -> torch.nn.Module:
        """The bare model, without the DDP wrapper (what gets saved)."""
        return self.model.module if self.world > 1 else self.model

    # -- state ------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "step": self.step,
            "model": self.module.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scheduler": self.sched.state_dict() if self.sched else None,
            "scaler": self.scaler.state_dict(),
            "rng": dist.all_gather_object(_rng_state()),  # one entry per rank
            "extra": {k: v.state_dict() for k, v in self.extra_state.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.step = state["step"]
        self.module.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        if self.sched and state["scheduler"] is not None:
            self.sched.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        for k, v in self.extra_state.items():
            v.load_state_dict(state["extra"][k])
        rngs = state["rng"] if isinstance(state["rng"], list) else [state["rng"]]
        if len(rngs) != self.world:
            print(
                f"[trainer] checkpoint has {len(rngs)} RNG states for {self.world} ranks: "
                "resuming correctly, but not bit-exactly"
            )
        _set_rng_state(rngs[self.rank % len(rngs)])

    def resume(self) -> bool:
        # Load to CPU: RNG states must stay CPU tensors (torch.set_rng_state rejects GPU ones);
        # model and optimiser tensors are copied onto the training device by load_state_dict.
        state = self.ckpt.load_latest(map_location="cpu")
        if state is None:
            return False
        self.load_state_dict(state)
        if dist.is_main():
            print(f"[trainer] resumed from step {self.step}")
        return True

    # -- loop -------------------------------------------------------------------------------

    def steps_per_epoch(self) -> int:
        n, b = len(self.dataset), self.cfg.batch_size
        return n // b if self.cfg.drop_last else -(-n // b)

    def _loader(self) -> DataLoader:
        spe = self.steps_per_epoch()
        epoch, within = divmod(self.step, spe)
        self.sampler.set_position(epoch, within * self.cfg.batch_size)
        # A private generator: creating a DataLoader otherwise draws from the global torch RNG,
        # which would make a resumed run's augmentations diverge from an uninterrupted one.
        gen = torch.Generator().manual_seed(self.cfg.seed * 1_000_003 + epoch * 7919 + self.rank)
        return DataLoader(
            self.dataset,
            generator=gen,
            batch_size=self.cfg.batch_size // self.world,
            sampler=self.sampler,
            num_workers=self.cfg.num_workers,
            pin_memory=self.device.type == "cuda",
            drop_last=self.cfg.drop_last,
            persistent_workers=False,
        )

    def fit(self) -> int:
        """Train until ``max_steps``; returns the final step. Call :meth:`resume` first."""
        self.model.train()
        started = time.monotonic()
        hours = self.cfg.max_session_hours
        limit_s = float("inf") if hours is None else hours * 3600
        while self.step < self.cfg.max_steps:
            for batch in self._loader():
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    loss, metrics = self.loss_fn(self.model, batch, self.device)
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                if self.cfg.grad_clip:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.opt)
                self.scaler.update()
                if self.sched:
                    self.sched.step()
                self.step += 1
                if self.on_step:
                    self.on_step(self.step)
                if self.step % self.cfg.log_every == 0 and dist.is_main():
                    metrics = {"loss": float(loss.detach()), **metrics}
                    if self.sched:
                        metrics["lr"] = self.sched.get_last_lr()[0]
                    self.log(metrics, self.step)
                # Collective checks only every 20 steps (same step on every rank): a broadcast
                # per step would cost throughput on two GPUs for no benefit.
                check = self.step % 20 == 0
                if check and dist.broadcast_flag(self.ckpt.due()):
                    self._save()
                if self.step >= self.cfg.max_steps:
                    break
                if check and dist.broadcast_flag(time.monotonic() - started >= limit_s):
                    if dist.is_main():
                        print(
                            f"[trainer] session time limit reached at step {self.step}; "
                            "saving. Run the same command again to continue."
                        )
                    self._save(final=True)
                    return self.step
        self._save(final=True)
        return self.step

    def _save(self, final: bool = False) -> None:
        state = self.state_dict()  # collective under DDP: every rank must call it
        if dist.is_main():
            self.ckpt.save(state, self.step, final=final)
        dist.barrier()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def warmup_cosine(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int, min_ratio: float = 0.0
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warm-up followed by cosine decay to ``min_ratio`` of the base LR."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
