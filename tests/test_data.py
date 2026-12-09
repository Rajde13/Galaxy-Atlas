import numpy as np
import pytest

from galaxy_atlas.data.crossmatch import crossmatch, leakage_mask
from galaxy_atlas.data.galaxy10 import resize_uint8
from galaxy_atlas.data.splits import hash_split, load_splits, save_splits, stratified_split


def test_crossmatch_finds_close_pairs_only():
    ra1 = np.array([10.0, 20.0, 359.99995])
    dec1 = np.array([0.0, 45.0, -10.0])
    # 0.5" away, 5" away, and across the RA=0 wrap at 0.36"
    ra2 = np.array([10.0 + 0.5 / 3600, 20.0, 0.00005])
    dec2 = np.array([0.0, 45.0 + 5 / 3600, -10.0])
    i1, i2, sep = crossmatch(ra1, dec1, ra2, dec2, radius_arcsec=1.0)
    assert i1.tolist() == [0, 2] and i2.tolist() == [0, 2]
    assert sep[0] == pytest.approx(0.5, abs=1e-3)
    assert sep[1] == pytest.approx(0.1 * 3600 * 0.001 * np.cos(np.radians(10)), rel=1e-2)


def test_leakage_mask_removes_test_galaxies_from_training():
    rng = np.random.default_rng(0)
    ra, dec = rng.uniform(0, 360, 5000), np.degrees(np.arcsin(rng.uniform(-1, 1, 5000)))
    test_idx = rng.choice(5000, 300, replace=False)
    # The test catalogue has tiny astrometric offsets, as two surveys would.
    keep = leakage_mask(ra, dec, ra[test_idx] + 1e-5, dec[test_idx] - 1e-5, radius_arcsec=1.0)
    assert not keep[test_idx].any()
    assert keep.sum() == 5000 - 300
    _, matched, _ = crossmatch(ra[keep], dec[keep], ra[test_idx], dec[test_idx], 1.0)
    assert len(matched) == 0


def test_stratified_split_disjoint_complete_and_balanced():
    labels = np.repeat(np.arange(10), [100, 200, 300, 50, 80, 120, 90, 60, 40, 160])
    s = stratified_split(labels, {"train": 0.7, "val": 0.1, "test": 0.2}, seed=0)
    all_idx = np.concatenate(list(s.values()))
    assert len(all_idx) == len(labels) == len(np.unique(all_idx))
    for cls in range(10):
        frac = np.mean(labels[s["test"]] == cls) / np.mean(labels == cls)
        assert frac == pytest.approx(1.0, abs=0.1)
    assert (
        stratified_split(labels, {"train": 0.7, "val": 0.1, "test": 0.2}, seed=0)["test"].tolist()
        == s["test"].tolist()
    )


def test_splits_round_trip(tmp_path):
    s = {"train": np.array([0, 2]), "test": np.array([1])}
    save_splits(s, tmp_path / "s.json")
    assert {k: v.tolist() for k, v in load_splits(tmp_path / "s.json").items()} == {
        "train": [0, 2],
        "test": [1],
    }


def test_hash_split_stable_when_catalogue_grows():
    rng = np.random.default_rng(1)
    ra, dec = rng.uniform(0, 360, 2000), rng.uniform(-30, 30, 2000)
    fr = {"train": 0.8, "test": 0.2}
    small = hash_split(ra[:500], dec[:500], fr)
    big = hash_split(ra, dec, fr)
    assert (small == big[:500]).all()
    assert abs(np.mean(big == "test") - 0.2) < 0.03


def test_resize_uint8_shape_and_mean():
    img = np.full((3, 256, 256, 3), 120, dtype=np.uint8)
    out = resize_uint8(img, 64)
    assert out.shape == (3, 64, 64, 3) and out.dtype == np.uint8
    assert np.all(out == 120)
