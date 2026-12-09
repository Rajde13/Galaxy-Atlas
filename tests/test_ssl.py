"""SimCLR / BYOL / DINO: loss maths, teacher updates, multi-GPU loss, and full train runs."""

import os
import sys

import numpy as np
import pytest
import torch
import torch.distributed as torch_dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from galaxy_atlas.models.ssl import cosine_momentum, ema_update, nt_xent


def reference_nt_xent(z1, z2, t):
    """Textbook SimCLR loss, written independently of the implementation."""
    z = torch.cat([z1, z2])
    n = len(z)
    sim = z @ z.T / t
    losses = []
    for i in range(n):
        j = (i + n // 2) % n
        others = torch.cat([sim[i, :i], sim[i, i + 1 :]])
        pos = sim[i, j]
        losses.append(-pos + torch.logsumexp(others, 0))
    return torch.stack(losses).mean()


def test_nt_xent_matches_textbook():
    torch.manual_seed(0)
    z1, z2 = F.normalize(torch.randn(6, 8), dim=1), F.normalize(torch.randn(6, 8), dim=1)
    loss, _ = nt_xent(z1, z2, 0.2)
    assert loss.item() == pytest.approx(reference_nt_xent(z1, z2, 0.2).item(), rel=1e-5)


def test_nt_xent_perfect_pairs_give_full_accuracy():
    z = F.normalize(torch.eye(8)[:4] * 10 + 0.01, dim=1)
    loss, acc = nt_xent(z, z.clone(), 0.1)
    assert acc == 1.0 and loss.item() < 0.01


def test_momentum_schedule_and_ema():
    assert cosine_momentum(0.996, 0.0) == pytest.approx(0.996)
    assert cosine_momentum(0.996, 1.0) == pytest.approx(1.0)
    online, target = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    before = target.weight.clone()
    ema_update(target, online, 0.9)
    assert torch.allclose(target.weight, 0.9 * before + 0.1 * online.weight)


# -- SimCLR across two processes == SimCLR on one machine ----------------------------------------


def _gather_worker(rank, world, store, z1, z2, out):
    torch_dist.init_process_group(
        "gloo", init_method=f"file:///{store}", rank=rank, world_size=world
    )
    b = len(z1) // world
    loss, _ = nt_xent(z1[rank * b : (rank + 1) * b], z2[rank * b : (rank + 1) * b], 0.2)
    losses = [torch.zeros(()) for _ in range(world)]
    torch_dist.all_gather(losses, loss.detach())
    if rank == 0:
        torch.save(torch.stack(losses).mean(), out)
    torch_dist.destroy_process_group()


@pytest.mark.skipif(not torch_dist.is_gloo_available(), reason="gloo unavailable")
def test_simclr_negatives_are_shared_across_gpus(tmp_path):
    torch.manual_seed(1)
    z1, z2 = F.normalize(torch.randn(8, 16), dim=1), F.normalize(torch.randn(8, 16), dim=1)
    store, out = str(tmp_path / "store").replace("\\", "/"), str(tmp_path / "loss.pt")
    mp.spawn(_gather_worker, args=(2, store, z1, z2, out), nprocs=2, join=True)
    single, _ = nt_xent(z1, z2, 0.2)
    assert torch.load(out).item() == pytest.approx(single.item(), rel=1e-5)


# -- full training runs on a tiny fake Galaxy10 --------------------------------------------------


@pytest.fixture
def galaxy10_data(tmp_path, monkeypatch):
    monkeypatch.setenv("GALAXY_ATLAS_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    sys.path.insert(0, os.path.dirname(__file__))
    from test_pipeline import make_galaxy10

    make_galaxy10()
    return tmp_path


def run_cfg(name, method, model, out_size=32):
    return {
        "name": name,
        "seed": 0,
        "method": method,
        "model": model,
        "augment": {"kind": "astro", "out_size": out_size},
        "data": {"dataset": "galaxy10", "size": 128},
        "train": {
            "epochs": 1,
            "batch_size": 16,
            "num_workers": 0,
            "amp": False,
            "checkpoint_every_minutes": 1e9,
            "log_every": 2,
        },
        "optim": {"lr": 1e-3, "warmup_steps": 2},
        "hub": {"repo": None},
    }


@pytest.mark.parametrize(
    "method,model",
    [
        ("simclr", {"backbone": "resnet18", "hidden": 64}),
        ("byol", {"backbone": "resnet18", "hidden": 64}),
        (
            "dino",
            {"backbone": "vit_small_patch16", "out_dim": 256, "local_crops": 2, "local_size": 16},
        ),
    ],
)
def test_train_resume_finish_and_embed(galaxy10_data, method, model):
    from galaxy_atlas.data.galaxy10 import Galaxy10
    from galaxy_atlas.embed.extract import build_encoder, extract
    from galaxy_atlas.train.ssl import train

    cfg = run_cfg(f"tiny_{method}", method, model)
    out = train(cfg, stop_after=3)  # a session that ended early
    assert not (out / "encoder.pt").exists() and list((out / "checkpoints").glob("step_*.pt"))
    train(cfg)  # resumes and finishes: 96 train+val galaxies / 16 = 6 steps
    assert (out / "encoder.pt").exists()
    metrics = (out / "metrics.jsonl").read_text().strip().splitlines()
    assert metrics and all(
        np.isfinite(eval(line.replace("null", "None"))["loss"]) for line in metrics
    )

    train(cfg)  # already finished → skipped, nothing changes
    enc = build_encoder(f"tiny_{method}")
    emb = extract(enc, Galaxy10(size=128), out / "emb", batch_size=32, num_workers=0, device="cpu")
    assert emb.shape[0] == 120 and np.isfinite(np.asarray(emb, dtype=np.float32)).all()


def test_smoke_run_is_kept_apart(galaxy10_data):
    from galaxy_atlas.paths import data_root
    from galaxy_atlas.train.ssl import train

    train(
        run_cfg("tiny_smoke_check", "simclr", {"backbone": "resnet18", "hidden": 32}),
        stop_after=2,
        smoke=True,
    )
    assert (data_root() / "runs" / "tiny_smoke_check_smoke").exists()
    assert not (data_root() / "runs" / "tiny_smoke_check").exists()


def test_cli_trains_each_seed(galaxy10_data, tmp_path):
    import yaml

    from galaxy_atlas.__main__ import main
    from galaxy_atlas.paths import data_root

    cfg = run_cfg("tiny_seeds", "simclr", {"backbone": "resnet18", "hidden": 32})
    cfg.pop("name")
    cfg["seeds"] = [0, 1]
    path = tmp_path / "tiny_seeds.yaml"
    path.write_text(yaml.safe_dump(cfg))
    main(["train", str(path), "--stop-after", "2"])
    runs = sorted(p.name for p in (data_root() / "runs").iterdir())
    assert runs == ["tiny_seeds_s0", "tiny_seeds_s1"]
