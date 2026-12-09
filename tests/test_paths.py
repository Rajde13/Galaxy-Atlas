"""Saved / scratch / input folders, and finding prepared data before rebuilding it."""

import numpy as np
import pytest

from galaxy_atlas import paths
from galaxy_atlas.data import galaxy10
from galaxy_atlas.data.splits import save_splits, stratified_split


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.setenv("GALAXY_ATLAS_DATA", str(tmp_path / "saved"))
    monkeypatch.setenv("GALAXY_ATLAS_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setenv("GALAXY_ATLAS_INPUTS", str(tmp_path / "inputs"))
    return tmp_path


def test_locate_prefers_an_attached_input(roots):
    assert paths.locate("galaxy10_128", "splits.json") == roots / "saved" / "galaxy10_128"
    # Simulate a Kaggle Dataset attached as /kaggle/input/<dataset>/galaxy10_128
    attached = roots / "inputs" / "my-dataset" / "galaxy10_128"
    attached.mkdir(parents=True)
    (attached / "splits.json").write_text("{}")
    assert paths.locate("galaxy10_128", "splits.json") == attached


def test_galaxy10_loads_from_attached_input(roots):
    root = roots / "inputs" / "ds" / "galaxy10_32"
    root.mkdir(parents=True)
    labels = np.repeat(np.arange(2), 10)
    np.save(root / "images.npy", np.zeros((20, 32, 32, 3), np.uint8))
    np.savez(
        root / "meta.npz", labels=labels, ra=np.zeros(20), dec=np.zeros(20), redshift=np.zeros(20)
    )
    save_splits(stratified_split(labels, galaxy10.SPLIT_FRACTIONS), root / "splits.json")
    ds = galaxy10.Galaxy10(size=32)
    assert len(ds) == 20 and not (roots / "saved" / "galaxy10_32").exists()


def test_scratch_and_saved_are_separate(roots):
    assert paths.scratch_root() == roots / "scratch"
    assert paths.data_root() == roots / "saved"


def test_ensure_free_fails_early(roots):
    with pytest.raises(OSError, match="needs ~"):
        paths.ensure_free(roots, 10**9, "an impossible download")
    paths.ensure_free(roots, 0.001, "a tiny file")


def test_local_copy_is_a_no_op_off_drive(roots):
    f = roots / "x.npy"
    f.write_bytes(b"1")
    assert paths.local_copy(f) == f and not paths.is_slow(f)
    assert paths.is_slow("/content/drive/MyDrive/galaxy-atlas-data/x.npy")
