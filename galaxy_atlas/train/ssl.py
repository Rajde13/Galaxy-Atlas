"""Train one self-supervised encoder from a config: ``galaxy-atlas train <config.yaml>``.

What happens:
1. Join the multi-GPU process group if launched under torchrun (Kaggle T4×2).
2. Pull the run's latest checkpoint from the Hugging Face Hub if this machine has none, so a
   run can continue on a different session or platform.
3. Build data, method (SimCLR / BYOL / DINO), AdamW with linear warm-up and cosine decay.
4. Train with the resumable loop; stop at the end, or cleanly before the 12 h session limit.
5. When training is complete, save the backbone alone as ``encoder.pt`` (and upload it): this
   is what the ``embed`` command loads as encoder ``<run name>``.

SSL never sees the GZ test split, not even unlabelled, so every test-set number stays clean.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from .. import hub
from ..paths import run_dir
from ..track import Tracker
from . import dist
from .loop import Checkpointer, TrainConfig, Trainer, seed_everything, warmup_cosine


def build_dataset(cfg: dict):
    data = cfg.get("data", {})
    name, size = data.get("dataset", "gz_decals"), data.get("size", 128)
    if name == "gz_decals":
        from ..data.gzdecals import GZDecals

        ds = GZDecals(size=size)
        pool = np.concatenate([ds.splits["train"], ds.splits["val"]])  # never the test split
    elif name == "galaxy10":
        from ..data.galaxy10 import Galaxy10

        ds = Galaxy10(size=size)
        pool = np.concatenate([ds.splits["train"], ds.splits["val"]])
    else:
        raise KeyError(f"unknown dataset {name!r}")
    subset = data.get("subset")
    if subset and subset < len(pool):
        # The same subset for every seed and variant, so ablation runs differ only in what
        # the ablation changes.
        pool = np.sort(np.random.default_rng(12345).choice(pool, size=subset, replace=False))
    return Subset(ds, pool.tolist())  # ds was built without a split, so it indexes rows directly


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """No weight decay on biases and normalisation weights (standard for SSL)."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def hub_repo(cfg: dict) -> str | None:
    repo = (cfg.get("hub") or {}).get("repo")
    return repo if repo and os.environ.get("HF_TOKEN") else None


def train(cfg: dict, stop_after: int | None = None, smoke: bool = False) -> Path:
    """Train ``cfg`` (one seed). ``stop_after`` ends early without changing the LR schedule
    (smoke tests); ``smoke`` also keeps the run apart from the real one and off the Hub."""
    device = dist.init_from_env() if dist.under_launcher() else None
    name = cfg["name"] + ("_smoke" if smoke else "")
    seed = int(cfg.get("seed", 0))
    seed_everything(seed + dist.rank())
    out = run_dir(name)
    ckpt_dir = out / "checkpoints"
    repo = None if smoke else hub_repo(cfg)

    if not smoke and finished(name, repo, out):
        if dist.is_main():
            print(f"[train] {name} already finished; skipping")
        return out

    if repo and dist.is_main() and not any(ckpt_dir.glob("step_*.pt")):
        if hub.pull_checkpoint(repo, name, ckpt_dir):
            print(f"[train] pulled the latest checkpoint of {name} from {repo}")
    dist.barrier()

    from ..models.ssl import build_method

    dataset = build_dataset(cfg)
    method = build_method(cfg)
    t = dict(cfg.get("train", {}))
    batch = int(t.get("batch_size", 256))
    total = int(t.get("epochs", 100)) * (len(dataset) // batch)
    if cfg["method"] == "dino":
        t.setdefault("grad_clip", 3.0)
    o = cfg.get("optim", {})
    lr = float(o.get("lr", 1e-3)) * batch / 256  # linear LR scaling with batch size
    opt = torch.optim.AdamW(param_groups(method, float(o.get("weight_decay", 1e-6))), lr=lr)
    sched = warmup_cosine(opt, min(int(o.get("warmup_steps", 500)), total // 10), total)

    tcfg = TrainConfig.from_dict({**t, "max_steps": min(total, stop_after or total), "seed": seed})
    sync = hub.push_checkpoint_fn(repo, name) if repo and dist.is_main() else None
    ckpt = Checkpointer(ckpt_dir, tcfg.checkpoint_every_minutes, tcfg.keep_checkpoints, sync=sync)
    tracker = Tracker(out, {**cfg, "name": name}) if dist.is_main() else None

    trainer = Trainer(
        method,
        lambda m, b, d: m(b[0].to(d, non_blocking=True).float() / 255),
        dataset,
        opt,
        tcfg,
        ckpt,
        scheduler=sched,
        device=device,
        log=tracker or (lambda *_: None),
        on_step=lambda step: trainer.module.momentum_update(step / total),
    )
    trainer.resume()
    if dist.is_main():
        print(
            f"[train] {name}: {len(dataset)} galaxies, {total} steps, batch {batch} on "
            f"{dist.world_size()} device(s), lr {lr:.2e}"
        )
    trainer.fit()

    if trainer.step >= total and dist.is_main():
        path = save_encoder(trainer.module, cfg, out / "encoder.pt")
        if repo:
            hub.push_file(repo, path, f"{name}/encoder.pt")
        print(f"[train] finished {name}; encoder saved to {path}")
    if tracker:
        tracker.finish()
    dist.barrier()
    return out


def finished(name: str, repo: str | None, out: Path) -> bool:
    """A run is finished once its encoder exists locally or on the Hub."""
    if (out / "encoder.pt").exists():
        return True
    if repo:
        found = hub.pull_file(repo, f"{name}/encoder.pt")
        if found:
            (out / "encoder.pt").write_bytes(found.read_bytes())
            return True
    return False


def save_encoder(method, cfg: dict, path: Path) -> Path:
    enc = method.encoder
    torch.save(
        {
            "backbone": enc.name,
            "img_size": cfg.get("augment", {}).get("out_size", 96),
            "state_dict": enc.state_dict(),
            "config": cfg,
        },
        path,
    )
    return path
