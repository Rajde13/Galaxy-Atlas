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


def _prepared(folder):
    folder.mkdir(parents=True)
    (folder / "splits.json").write_text("{}")
    return folder


@pytest.mark.parametrize(
    "mount",
    [
        "galaxy-atlas-data/data",  # /kaggle/input/<slug>/data/...
        "datasets/shalae45/galaxy-atlas-data/data",  # if Kaggle nests by owner
        "datasets/shalae45/galaxy-atlas-data/versions/1/data",  # ... and by version
    ],
)
def test_locate_finds_a_deeply_mounted_dataset(roots, mount):
    attached = _prepared(roots / "inputs" / mount / "gz_decals_128")
    assert paths.locate("gz_decals_128", "splits.json") == attached


def test_locate_prefers_the_shallowest_match_and_ignores_unmarked_folders(roots):
    _prepared(roots / "inputs" / "a" / "b" / "c" / "gz_decals_128")
    (roots / "inputs" / "gz_decals_128").mkdir(parents=True)  # no splits.json: not prepared
    shallow = _prepared(roots / "inputs" / "z" / "gz_decals_128")
    assert paths.locate("gz_decals_128", "splits.json") == shallow


def test_saved_folder_search_stays_shallow(roots):
    # Prepared copies buried in runs/ must not be picked up as the dataset.
    _prepared(roots / "saved" / "runs" / "a5_full_s0" / "gz_decals_128")
    assert paths.find_dir("gz_decals_128", "splits.json") is None


def test_find_file_searches_inputs_deeply(roots):
    f = roots / "inputs" / "datasets" / "owner" / "slug" / "raw" / "Galaxy10_DECals.h5"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"h5")
    assert paths.find_file("Galaxy10_DECals.h5") == f


def test_where_report_names_each_dataset(roots):
    report = paths.where_report(128)
    assert "galaxy10_128" in report and "NOT FOUND" in report
    mount = roots / "inputs" / "datasets" / "o" / "galaxy-atlas-data" / "data"
    gz = _prepared(mount / "gz_decals_128")
    (gz / "packs").mkdir()
    for i in range(3):
        (gz / "packs" / f"pack-{i:05d}.jpg.npy").write_bytes(b"")
    g10 = _prepared(roots / "saved" / "galaxy10_128")
    lines = paths.where_report(128).splitlines()
    gz_line = next(line for line in lines if line.startswith("gz_decals_128"))
    g10_line = next(line for line in lines if line.startswith("galaxy10_128"))
    assert str(gz) in gz_line and "attached input" in gz_line and "3 packs" in gz_line
    assert str(g10) in g10_line and "saved folder" in g10_line
    assert any(line.startswith("input") and "datasets" in line for line in lines)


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
