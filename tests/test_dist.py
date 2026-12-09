"""Multi-GPU (DDP) logic, tested on CPU with the gloo backend and two processes."""

import os
import sys

import pytest
import torch
import torch.distributed as torch_dist
import torch.multiprocessing as mp

from galaxy_atlas.train import dist
from galaxy_atlas.train.loop import ResumableSampler


def test_ranks_cover_the_same_batches_as_one_gpu():
    n, batch, world = 103, 8, 2
    single = list(ResumableSampler(n, seed=5))
    ranks = [list(ResumableSampler(n, seed=5, rank=r, world_size=world)) for r in range(world)]
    assert len(ranks[0]) == len(ranks[1])  # equal lengths, or DDP deadlocks
    per = batch // world
    for j in range(len(ranks[0]) // per):
        together = sorted(ranks[0][j * per : (j + 1) * per] + ranks[1][j * per : (j + 1) * per])
        assert together == sorted(single[j * batch : (j + 1) * batch])


def test_rank_sharding_resumes_mid_epoch():
    s = ResumableSampler(100, seed=1, rank=1, world_size=2)
    full = list(s)
    s.set_position(0, 40)  # 40 global samples done = 20 per rank
    assert list(s) == full[20:]


def test_relaunch_only_when_worthwhile(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    cmd = dist.relaunch_command(2, ["train", "configs/x.yaml"])
    assert (
        cmd is not None and "--nproc_per_node=2" in cmd and cmd[-2:] == ["train", "configs/x.yaml"]
    )
    assert dist.relaunch_command(1, ["train"]) is None
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)  # Colab: one T4
    assert dist.relaunch_command(2, ["train"]) is None
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert dist.relaunch_command(2, ["train"]) is None  # already inside torchrun


# -- two real processes --------------------------------------------------------------------------


def _worker(rank: int, world: int, store_file: str, ckpt_dir: str, plan: list[int], out: str):
    torch_dist.init_process_group(
        "gloo", init_method=f"file:///{store_file}", rank=rank, world_size=world
    )
    from test_loop_and_config import _make  # same toy problem as the single-GPU resume test

    for max_steps in plan:  # e.g. [9, 20] = stop at 9, resume in a fresh trainer, go to 20
        trainer = _make(__import__("pathlib").Path(ckpt_dir), max_steps, every_minutes=1e9)
        assert trainer.world == 2 and isinstance(
            trainer.model, torch.nn.parallel.DistributedDataParallel
        )
        assert trainer.cfg.batch_size // trainer.world == 8  # each rank reads half the batch
        trainer.resume()
        trainer.fit()
    if rank == 0:
        torch.save(trainer.module.state_dict(), out)
    torch_dist.barrier()
    torch_dist.destroy_process_group()


def _run(tmp_path, name: str, plan: list[int]):
    store = tmp_path / f"{name}.store"
    out = tmp_path / f"{name}.pt"
    mp.spawn(
        _worker,
        args=(2, str(store).replace("\\", "/"), str(tmp_path / name), plan, str(out)),
        nprocs=2,
        join=True,
    )
    return torch.load(out)


@pytest.mark.skipif(not torch_dist.is_gloo_available(), reason="gloo backend unavailable")
def test_two_process_resume_is_exact(tmp_path):
    sys.path.insert(0, os.path.dirname(__file__))
    straight = _run(tmp_path, "straight", [20])
    resumed = _run(tmp_path, "resumed", [9, 20])
    for k in straight:
        assert torch.equal(straight[k], resumed[k]), k
