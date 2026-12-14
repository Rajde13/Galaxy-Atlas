"""End-to-end, offline: fake Galaxy10 + fake GZ DECaLS → packs → memmap → leakage flags →
resumable embedding → evaluation → results table. No downloads, no GPU."""

import io
import json
import tarfile

import numpy as np
import pytest
import torch
from PIL import Image

from galaxy_atlas.data import galaxy10, gzdecals
from galaxy_atlas.data.arrays import (
    decode_to_memmap,
    encode_jpeg,
    iter_jpegs,
    stored_format,
    write_packs,
)
from galaxy_atlas.data.splits import save_splits, stratified_split
from galaxy_atlas.embed import extract as ex
from galaxy_atlas.eval import evaluate, report

CLASS_COLOURS = np.array([[200, 60, 60], [60, 200, 60], [60, 60, 200], [200, 200, 60]])


class MeanColour(torch.nn.Module):
    """A stand-in encoder: per-channel mean and std of the image."""

    def forward(self, x):
        return torch.cat([x.mean((2, 3)), x.std((2, 3))], dim=1)


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("GALAXY_ATLAS_DATA", str(tmp_path / "data"))
    monkeypatch.setitem(
        ex.ENCODERS, "mean_colour", lambda: ex.Encoder("mean_colour", MeanColour(), 32, None, None)
    )
    return tmp_path / "data"


def make_galaxy10(n_per=30):
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(4), n_per)
    imgs = CLASS_COLOURS[labels][:, None, None, :] + rng.integers(
        -20, 20, (len(labels), 128, 128, 3)
    )
    root = galaxy10.prepared_dir(128)
    root.mkdir(parents=True)
    np.save(root / "images.npy", imgs.clip(0, 255).astype(np.uint8))
    ra, dec = rng.uniform(100, 200, len(labels)), rng.uniform(0, 30, len(labels))
    np.savez(root / "meta.npz", labels=labels, ra=ra, dec=dec, redshift=np.full(len(labels), 0.05))
    save_splits(stratified_split(labels, galaxy10.SPLIT_FRACTIONS, seed=0), root / "splits.json")
    return labels, ra, dec


def iau_name(ra: float, dec: float) -> str:
    """J HHMMSS.ss ±DDMMSS.s, truncated like real IAU names."""
    import math

    t = ra / 15 * 3600
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    sign = "-" if dec < 0 else "+"
    a = abs(dec) * 3600
    d, rem = divmod(a, 3600)
    dm, ds = divmod(rem, 60)
    s, ds = math.floor(s * 100) / 100, math.floor(ds * 10) / 10
    return f"J{int(h):02d}{int(m):02d}{s:05.2f}{sign}{int(d):02d}{int(dm):02d}{ds:04.1f}"


def fake_gz_catalog(tmp_path, g10_ra, g10_dec, n=300):
    import pandas as pd

    rng = np.random.default_rng(1)
    img_dir = tmp_path / "raw_images"
    img_dir.mkdir()
    cls = rng.integers(0, 4, n)
    ra, dec = rng.uniform(100, 200, n), rng.uniform(0, 30, n)
    ra[:40], dec[:40] = g10_ra[:40], g10_dec[:40]  # 40 galaxies shared with Galaxy10
    files = []
    for i in range(n):
        arr = np.full((64, 64, 3), CLASS_COLOURS[cls[i]], dtype=np.uint8)
        f = img_dir / f"{i}.jpg"
        Image.fromarray(arr).save(f)
        files.append(str(f))
    counts = np.zeros((n, len(gzdecals.ANSWER_COLUMNS)), dtype=np.float32)
    counts[np.arange(n), cls % 3] = 20  # first question: answer set by colour
    counts[:, 3] = 5
    cat = pd.DataFrame(counts, columns=gzdecals.ANSWER_COLUMNS)
    # Like the real DR5 catalogue: no ra/dec columns, positions only in the IAU name.
    cat["iauname"] = [iau_name(r, d) for r, d in zip(ra, dec, strict=True)]
    cat["id_str"] = cat["iauname"]
    cat["file_loc"] = files
    cat["official_split"] = np.where(np.arange(n) % 5 == 0, "test", "train")
    return cat


def _jpegs(values, size=16):
    return [
        (i, encode_jpeg(np.full((size, size, 3), v, dtype=np.uint8))) for i, v in enumerate(values)
    ]


def test_packs_round_trip(tmp_path):
    jpegs = _jpegs((10, 120, 240))
    assert write_packs(iter(jpegs), tmp_path / "d" / "packs", pack_size=2) == 3
    assert sorted(p.name for p in (tmp_path / "d" / "packs").iterdir()) == [
        "pack-00000.idx.npy",
        "pack-00000.jpg.npy",
        "pack-00001.idx.npy",
        "pack-00001.jpg.npy",
    ]  # no .partial left behind
    assert stored_format(tmp_path / "d") == "packs"
    assert list(iter_jpegs(tmp_path / "d")) == jpegs  # byte for byte
    arr = np.load(decode_to_memmap(tmp_path / "d", tmp_path / "a.npy", 3, 16))
    assert np.abs(arr.astype(int).mean((1, 2, 3)) - [10, 120, 240]).max() <= 2


def write_old_shards(root, jpegs, shard_size, unpacked):
    """The pre-pack layout: ``shards/shard-00000.tar`` ..., or as Kaggle serves a dataset made
    from them: each tar unpacked into ``shards/shard-00000/000000000.jpg`` ..."""
    shards = root / "shards"
    shards.mkdir(parents=True)
    for k in range(0, len(jpegs), shard_size):
        part = jpegs[k : k + shard_size]
        name = f"shard-{k // shard_size:05d}"
        if unpacked:
            (shards / name).mkdir()
            for i, data in part:
                (shards / name / f"{i:09d}.jpg").write_bytes(data)
        else:
            with tarfile.open(shards / f"{name}.tar", "w") as tar:
                for i, data in part:
                    info = tarfile.TarInfo(f"{i:09d}.jpg")
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))


@pytest.mark.parametrize("unpacked", [False, True])
def test_old_shards_still_read(tmp_path, unpacked):
    jpegs = _jpegs((10, 120, 240, 60, 200))
    write_old_shards(tmp_path, jpegs, 2, unpacked)
    assert stored_format(tmp_path) == ("unpacked" if unpacked else "tar")
    assert sorted(iter_jpegs(tmp_path, threads=4)) == jpegs


def test_repack_turns_kaggle_unpacked_shards_into_packs(tmp_path, monkeypatch):
    """The real situation: a dataset whose tar shards Kaggle unpacked into loose JPEGs."""
    import pandas as pd

    from galaxy_atlas import paths

    for var, sub in (("DATA", "saved"), ("SCRATCH", "scratch"), ("INPUTS", "inputs")):
        monkeypatch.setenv(f"GALAXY_ATLAS_{var}", str(tmp_path / sub))
    old = tmp_path / "inputs" / "datasets" / "owner" / "galaxy-atlas-data" / "data" / "gz_decals_16"
    jpegs = _jpegs(range(0, 250, 10))  # 25 galaxies
    write_old_shards(old, jpegs, 10, unpacked=True)
    pd.DataFrame({"id": [f"g{i}" for i in range(25)]}).to_parquet(old / "catalog.parquet")
    (old / "splits.json").write_text("{}")
    assert "only old shards" in paths.where_report(16)
    assert gzdecals.prepared_dir(16) == tmp_path / "saved" / "gz_decals_16"  # old copy unused

    out = gzdecals.repack(size=16, pack_size=10)
    assert out == tmp_path / "saved" / "gz_decals_16" == gzdecals.prepared_dir(16)
    assert (out / "catalog.parquet").exists() and (out / "splits.json").exists()
    assert list(iter_jpegs(out)) == jpegs  # every JPEG copied byte for byte, in row order
    assert "3 packs" in paths.where_report(16)
    mtime = (out / "packs" / "pack-00000.jpg.npy").stat().st_mtime_ns
    gzdecals.repack(size=16, pack_size=10)  # already complete: nothing rewritten
    assert (out / "packs" / "pack-00000.jpg.npy").stat().st_mtime_ns == mtime


def test_full_pipeline(data_root, tmp_path, monkeypatch):
    labels, g10_ra, g10_dec = make_galaxy10()
    cat = fake_gz_catalog(tmp_path, g10_ra, g10_dec)
    import galaxy_datasets

    def fake_gz_decals_5(root, train, download):  # the real loader's interface
        part = cat[cat["official_split"] == ("train" if train else "test")]
        return part.drop(columns="official_split").reset_index(drop=True), []

    monkeypatch.setattr(galaxy_datasets, "gz_decals_5", fake_gz_decals_5)
    monkeypatch.setattr(gzdecals, "RAW_DOWNLOAD_GB", 0)

    from galaxy_atlas.paths import scratch_root

    raw = scratch_root() / "gz_decals_raw"
    raw.mkdir(parents=True)
    (raw / "archive.tar.gz").write_bytes(b"x")  # stands in for the 11 GB download
    out = gzdecals.prepare(size=32, pack_size=64)
    assert len(list((out / "packs").glob("pack-*.jpg.npy"))) == 5  # ceil(300 / 64)
    assert not (out / "shards").exists()
    assert not raw.exists()  # raw download removed once packs are complete
    assert gzdecals.memmap_path(32).exists()  # training array in scratch...
    assert not (out / "images.npy").exists()  # ...not in the 20 GB saved folder
    ds = gzdecals.GZDecals(size=32)
    assert len(ds) == 300 and ds[0][0].shape == (3, 32, 32)

    # Leakage flags: exactly the shared galaxies that are in Galaxy10's *test* split.
    g10_test = set(galaxy10.Galaxy10(size=128, split="test").indices.tolist())
    expected = sum(1 for i in range(40) if i in g10_test)
    assert int(ds.catalog["in_galaxy10_test"].sum()) == expected == gzdecals.add_leakage_flags(32)
    official_test = np.nonzero(ds.catalog["official_split"].to_numpy() == "test")[0]
    assert set(ds.splits["test"]) == set(official_test) and len(official_test) == 60

    # Resumable embedding: interrupt after the first block, then resume.
    enc = ex.build_encoder("mean_colour")
    d = ex.embedding_dir("mean_colour", "gz_decals", 32)
    full = np.array(ex.extract(enc, ds, d, batch_size=32, num_workers=0, block=100, device="cpu"))
    meta = json.loads((d / "meta.json").read_text())
    meta["rows_done"] = 100
    (d / "meta.json").write_text(json.dumps(meta))
    emb = np.load(d / "embeddings.npy", mmap_mode="r+")
    emb[100:] = 0
    emb.flush()
    del emb
    resumed = np.array(
        ex.extract(enc, ds, d, batch_size=32, num_workers=0, block=100, device="cpu")
    )
    assert np.array_equal(full, resumed)

    ex.extract(
        enc,
        galaxy10.Galaxy10(size=128),
        ex.embedding_dir("mean_colour", "galaxy10", 128),
        batch_size=32,
        num_workers=0,
        device="cpu",
    )

    monkeypatch.setattr(evaluate, "label_efficiency", _fast_label_efficiency)
    r10 = json.loads(evaluate.run("mean_colour", "galaxy10", 128).read_text())
    assert r10["knn_top1_k20"] > 0.9 and r10["map_at_12"] > 0.9  # colour encodes the class
    rgz = json.loads(evaluate.run("mean_colour", "gz_decals", 32).read_text())
    assert rgz["n_removed_for_leakage"] >= 0 and "r2_mean@1" in rgz

    md = report.write(evaluate.results_dir(), tmp_path / "results.md", tmp_path / "results.csv")
    assert "mean_colour" in md and "kNN@20" in md


def _fast_label_efficiency(probe, *args, **kw):
    from galaxy_atlas.eval.label_efficiency import label_efficiency

    return label_efficiency(probe, *args, fractions=(1.0,), seeds=(0,), epochs=5, device="cpu")
