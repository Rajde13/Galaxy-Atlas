from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from galaxy_atlas.compute import collect
from galaxy_atlas.config import load_config
from galaxy_atlas.train.loop import (
    Checkpointer,
    ResumableSampler,
    TrainConfig,
    Trainer,
    seed_everything,
    warmup_cosine,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


# -- config -----------------------------------------------------------------------------------


def test_inheritance_and_overrides():
    cfg = load_config(
        CONFIGS / "ssl/ablation/a3_plus_psf.yaml", ["optim.lr=3e-4", "train.amp=false"]
    )
    assert cfg["name"] == "a3_plus_psf"
    assert cfg["method"] == "simclr"  # from the ablation base
    assert cfg["train"]["num_workers"] == 2  # from _base.yaml
    assert cfg["train"]["batch_size"] == 512  # ablation base overrides _base
    assert cfg["augment"]["psf"] is True and cfg["augment"]["noise"] is False
    assert cfg["augment"]["out_size"] == 64
    assert cfg["optim"]["lr"] == pytest.approx(3e-4)  # "3e-4" must not stay a string
    assert cfg["train"]["amp"] is False


def test_ablation_seeds_expand_to_named_runs():
    from galaxy_atlas.config import expand_seeds

    runs = expand_seeds(load_config(CONFIGS / "ssl/ablation/a2_rot_flip.yaml"))
    assert [r["name"] for r in runs] == ["a2_rot_flip_s0", "a2_rot_flip_s1", "a2_rot_flip_s2"]
    assert [r["train"]["seed"] for r in runs] == [0, 1, 2]
    assert all("seeds" not in r for r in runs)
    single = load_config(CONFIGS / "ssl/s1_simclr_r50.yaml")
    assert expand_seeds(single) == [single]


def test_two_week_schedule_fits_the_kaggle_quota():
    from galaxy_atlas.compute import over_quota, weekly

    rows = collect(CONFIGS)
    assert over_quota(rows) == []
    weeks = weekly(rows)
    core = [r for r in rows if r["tier"] == "core"]
    assert all(r["weeks"] and max(r["weeks"]) <= 2 for r in core), "core runs must fit 2 weeks"
    assert weeks[1]["kaggle"] + weeks[2]["kaggle"] <= 60


def test_inheritance_loop_detected(tmp_path):
    (tmp_path / "a.yaml").write_text("inherit: b.yaml\n")
    (tmp_path / "b.yaml").write_text("inherit: a.yaml\n")
    with pytest.raises(ValueError, match="loop"):
        load_config(tmp_path / "a.yaml")


def test_every_config_loads_and_ledger_skips_bases():
    rows = collect(CONFIGS)
    names = {r["run"] for r in rows}
    assert {"a1_generic", "s1_simclr_r50", "s3_dino_vits16"} <= names
    assert not any(n.startswith("_") for n in names)
    assert all(r["gpu_hours"] > 0 for r in rows)


# -- sampler ----------------------------------------------------------------------------------


def test_sampler_offset_continues_the_same_permutation():
    s = ResumableSampler(100, seed=3)
    full = list(s)
    s.set_position(0, 40)
    assert list(s) == full[40:]
    s.set_position(1, 0)
    assert list(s) != full and sorted(s) == list(range(100))


# -- trainer: interrupted run == uninterrupted run --------------------------------------------


def _make(tmp: Path, max_steps: int, every_minutes: float):
    seed_everything(0)
    x = torch.randn(96, 8)
    y = x @ torch.randn(8, 1) + 0.1 * torch.randn(96, 1)
    ds = TensorDataset(x, y)
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.Dropout(0.2), torch.nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = warmup_cosine(opt, warmup_steps=3, total_steps=40)

    def loss_fn(m, batch, device):
        xb, yb = (t.to(device) for t in batch)
        xb = xb + 0.05 * torch.randn_like(xb)  # stands in for random augmentation
        loss = torch.nn.functional.mse_loss(m(xb), yb)
        return loss, {}

    cfg = TrainConfig(
        max_steps=max_steps,
        batch_size=16,
        num_workers=0,
        log_every=10**9,
        checkpoint_every_minutes=every_minutes,
    )
    ckpt = Checkpointer(tmp, every_minutes=every_minutes, keep=2)
    return Trainer(model, loss_fn, ds, opt, cfg, ckpt, scheduler=sched, device="cpu")


def test_resume_is_bit_exact(tmp_path):
    straight = _make(tmp_path / "a", max_steps=20, every_minutes=1e9)
    straight.fit()

    # Stop at step 9 (mid-epoch: 6 steps per epoch), then resume in a fresh "session".
    first = _make(tmp_path / "b", max_steps=9, every_minutes=1e9)
    first.fit()
    second = _make(tmp_path / "b", max_steps=20, every_minutes=1e9)
    assert second.resume() and second.step == 9
    second.fit()

    for p, q in zip(straight.model.parameters(), second.model.parameters(), strict=True):
        assert torch.equal(p, q)


def test_checkpointer_keeps_only_newest(tmp_path):
    ck = Checkpointer(tmp_path, keep=2)
    for step in (5, 10, 15):
        ck.save({"step": step}, step)
    assert [p.stem for p in ck.paths()] == ["step_000000010", "step_000000015"]
    assert ck.load_latest()["step"] == 15
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_sync_does_not_crash(tmp_path):
    def broken(_):
        raise ConnectionError("offline")

    Checkpointer(tmp_path, sync=broken).save({"step": 1}, 1)
    assert (tmp_path / "step_000000001.pt").exists()


def test_sync_is_throttled_but_final_always_syncs(tmp_path):
    synced = []
    ck = Checkpointer(tmp_path, every_minutes=0, sync=synced.append, sync_every_minutes=60)
    ck.save({"step": 1}, 1)  # within the first hour: local only
    ck.save({"step": 2}, 2)
    ck.save({"step": 3}, 3, final=True)
    assert [p.stem for p in synced] == ["step_000000003"]


def test_session_time_limit_stops_cleanly_and_resumes(tmp_path):
    t = _make(tmp_path, max_steps=60, every_minutes=1e9)
    t.cfg.max_session_hours = 0.0  # already past the limit at the first check (step 20)
    assert t.fit() == 20
    t2 = _make(tmp_path, max_steps=60, every_minutes=1e9)
    t2.cfg.max_session_hours = None
    assert t2.resume() and t2.step == 20
    assert t2.fit() == 60


def test_resume_loads_checkpoint_on_cpu(tmp_path, monkeypatch):
    """On a GPU, loading straight to the device moved RNG states there and broke resume."""
    t = _make(tmp_path, max_steps=20, every_minutes=1e9)
    t.fit()
    seen = []
    original = t.ckpt.load_latest

    def spy(map_location="cpu"):
        seen.append(map_location)
        state = original(map_location=map_location)
        assert all(r["torch"].device.type == "cpu" for r in state["rng"])
        return state

    t2 = _make(tmp_path, max_steps=40, every_minutes=1e9)
    monkeypatch.setattr(t2.ckpt, "load_latest", spy)
    assert t2.resume() and seen == ["cpu"]
