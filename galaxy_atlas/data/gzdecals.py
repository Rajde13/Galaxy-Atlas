"""Galaxy Zoo DECaLS (GZD-5): DECaLS DR5 galaxies with volunteer morphology votes.

The catalogue and 424 px JPEGs come from Mike Walmsley's ``galaxy-datasets`` package (the
same data Zoobot is trained on). Each galaxy has raw *vote counts* for 10 questions of the
Galaxy Zoo decision tree. Counts are kept, not just fractions: a fraction from 3 volunteers is
far noisier than one from 40, and the probes weight their loss by the number of votes.

``prepare`` produces, under ``<data root>/gz_decals_<size>/``:

- ``catalog.parquet`` — one row per galaxy (row index = image index): id, RA/Dec, vote
  counts, our split, and whether it is a Galaxy10 test galaxy (the leakage flag);
- ``packs/`` — JPEG packs (see ``arrays``), the portable copy to publish as a Kaggle Dataset
  / HF Hub (older copies hold ``shards/``: ``repack`` converts them);
- ``images.npy`` — the decoded uint8 memmap used for training (rebuilt per session).

Splits: the package's official test set stays our test set; its train set is divided 90/10
into train/val by a hash of sky position, so the split never moves as the catalogue grows.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from ..paths import data_root, ensure_free, find_dir, locate, scratch_root
from .arrays import (
    PACK_SIZE,
    MemmapImages,
    decode_to_memmap,
    encode_jpeg,
    iter_jpegs,
    load_resized,
    pack_paths,
    stored_format,
    write_packs,
)
from .crossmatch import leakage_mask
from .splits import hash_split, load_splits, save_splits

# The GZD-5 decision tree, copied from galaxy_datasets.shared.label_metadata so the schema is
# fixed in this repo even if the package changes.
QUESTIONS: dict[str, list[str]] = {
    "smooth-or-featured-dr5": ["_smooth", "_featured-or-disk", "_artifact"],
    "disk-edge-on-dr5": ["_yes", "_no"],
    "has-spiral-arms-dr5": ["_yes", "_no"],
    "bar-dr5": ["_strong", "_weak", "_no"],
    "bulge-size-dr5": ["_dominant", "_large", "_moderate", "_small", "_none"],
    "how-rounded-dr5": ["_round", "_in-between", "_cigar-shaped"],
    "edge-on-bulge-dr5": ["_boxy", "_none", "_rounded"],
    "spiral-winding-dr5": ["_tight", "_medium", "_loose"],
    "spiral-arm-count-dr5": ["_1", "_2", "_3", "_4", "_more-than-4", "_cant-tell"],
    "merging-dr5": ["_none", "_minor-disturbance", "_major-disturbance", "_merger"],
}
ANSWER_COLUMNS = [q + a for q, answers in QUESTIONS.items() for a in answers]
# Optional catalogue columns kept when present (used later for photo-z and colour modes).
EXTRA_COLUMNS = ["iauname", "redshift", "mag_g", "mag_r", "mag_z", "petro_th50", "elpetro_absmag_r"]
SPLIT_FRACTIONS = {"train": 0.9, "val": 0.1}


def question_slices() -> list[tuple[str, slice]]:
    """``[(question, slice into ANSWER_COLUMNS)]`` in schema order."""
    out, start = [], 0
    for q, answers in QUESTIONS.items():
        out.append((q, slice(start, start + len(answers))))
        start += len(answers)
    return out


def vote_fractions(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Counts ``(N, A)`` → ``(fractions (N, A), totals (N, Q))``.

    A question nobody answered (it was never reached in the tree) gets NaN fractions and a
    total of 0, so it is excluded from losses and metrics rather than treated as "all no".
    """
    counts = np.nan_to_num(np.asarray(counts, dtype=np.float64))
    fractions = np.full_like(counts, np.nan)
    totals = np.zeros((len(counts), len(QUESTIONS)))
    for qi, (_, sl) in enumerate(question_slices()):
        t = counts[:, sl].sum(axis=1)
        totals[:, qi] = t
        ok = t > 0
        fractions[ok, sl] = counts[ok, sl] / t[ok, None]
    return fractions, totals


def prepared_dir(size: int) -> Path:
    """An attached/saved prepared copy in packs if one exists, else where to create it.
    (A copy holding only the old ``shards/`` is not used: ``repack`` it first.)"""
    return locate(f"gz_decals_{size}", "packs")


def memmap_path(size: int) -> Path:
    """The decoded training array lives in scratch (~12 GB at 128 px for ~250k galaxies)."""
    return scratch_root() / f"gz_decals_{size}" / "images.npy"


RAW_DOWNLOAD_GB = 26  # 11.2 GB archive + ~11 GB unpacked + headroom


IAU_NAME = r"^J(\d{2})(\d{2})(\d{2}(?:\.\d+)?)([+-])(\d{2})(\d{2})(\d{2}(?:\.\d+)?)$"


def radec_from_iauname(names) -> tuple[np.ndarray, np.ndarray]:
    """RA/Dec in degrees from IAU names like ``J101635.15-011449.2`` (J HHMMSS.ss ±DDMMSS.s).

    The DR5 catalogue in galaxy-datasets has no ra/dec columns; the name encodes them,
    truncated to 0.01 s in RA (0.15") and 0.1" in Dec: ample for the 1" leakage crossmatch.
    """
    import pandas as pd

    names = pd.Series(names, dtype="string")
    p = names.str.extract(IAU_NAME)
    bad = p.isna().any(axis=1)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} names are not IAU J-names, e.g. {names[bad].head(3).tolist()}"
        )
    h, m, s = (p[i].astype(float).to_numpy() for i in (0, 1, 2))
    d, dm, ds = (p[i].astype(float).to_numpy() for i in (4, 5, 6))
    sign = np.where(p[3].to_numpy() == "-", -1.0, 1.0)
    return 15.0 * (h + m / 60 + s / 3600), sign * (d + dm / 60 + ds / 3600)


def fetch_catalog(raw_root: Path | None = None, download: bool = True):
    """Download (once) and return the combined catalogue as a pandas DataFrame."""
    import pandas as pd
    from galaxy_datasets import gz_decals_5  # pip install 'galaxy-atlas[data]'

    raw_root = Path(raw_root or scratch_root() / "gz_decals_raw")
    raw_root.mkdir(parents=True, exist_ok=True)
    if download:
        ensure_free(raw_root, RAW_DOWNLOAD_GB, "the Galaxy Zoo DECaLS download")
    parts = []
    for official, train in (("train", True), ("test", False)):
        cat, _ = gz_decals_5(root=str(raw_root), train=train, download=download)
        cat = cat.copy()
        cat["official_split"] = official
        parts.append(cat)
        download = False  # the first call fetches everything
    cat = pd.concat(parts, ignore_index=True)
    if ("ra" not in cat.columns or "dec" not in cat.columns) and "iauname" in cat.columns:
        cat["ra"], cat["dec"] = radec_from_iauname(cat["iauname"])
        print(f"[gz_decals] ra/dec computed from IAU names for {len(cat)} galaxies")
    missing = [c for c in ["ra", "dec", "file_loc", *ANSWER_COLUMNS] if c not in cat.columns]
    if missing:
        raise KeyError(f"catalogue lacks expected columns: {missing[:5]}...")
    return cat


def galaxy10_test_flags(ra: np.ndarray, dec: np.ndarray, galaxy10_size: int = 128) -> np.ndarray:
    """``True`` where a galaxy is (within 1") a Galaxy10 *test* galaxy. Needs Galaxy10 prepared."""
    from . import galaxy10

    root = galaxy10.prepared_dir(galaxy10_size)
    meta = np.load(root / "meta.npz")
    test = load_splits(root / "splits.json")["test"]
    return ~leakage_mask(ra, dec, meta["ra"][test], meta["dec"][test], radius_arcsec=1.0)


def prepare(
    size: int = 128,
    download: bool = True,
    pack_size: int = PACK_SIZE,
    build_memmap: bool = True,
    raw_root: Path | None = None,
    cleanup_raw: bool = True,
) -> Path:
    """Build catalogue, splits, packs (and optionally the memmap). Each step is skipped when
    its output already exists, so a rerun after a dropped session continues where it stopped.

    Catalogue, splits and packs go to the saved folder (~1.6 GB); the raw download and the
    memmap go to scratch, and the raw download is deleted once the packs are complete."""
    import pandas as pd
    from tqdm import tqdm

    out = prepared_dir(size)
    out.mkdir(parents=True, exist_ok=True)
    cat_path = out / "catalog.parquet"

    if not cat_path.exists():
        raw = fetch_catalog(raw_root, download)
        id_col = "id_str" if "id_str" in raw.columns else "iauname"
        keep = [id_col, "ra", "dec", "official_split", "file_loc", *ANSWER_COLUMNS]
        keep += [c for c in EXTRA_COLUMNS if c in raw.columns and c not in keep]
        cat = raw[keep].rename(columns={id_col: "id"}).reset_index(drop=True)
        cat[ANSWER_COLUMNS] = cat[ANSWER_COLUMNS].fillna(0).astype("float32")
        try:
            cat["in_galaxy10_test"] = galaxy10_test_flags(
                cat["ra"].to_numpy(), cat["dec"].to_numpy()
            )
            print(
                f"[gz_decals] {int(cat['in_galaxy10_test'].sum())} galaxies match a Galaxy10 "
                'test galaxy within 1" (kept out of every probe training set)'
            )
        except FileNotFoundError:
            print("[gz_decals] Galaxy10 not prepared yet; leakage flags will be added later")
        cat.to_parquet(cat_path)
    cat = pd.read_parquet(cat_path)
    n = len(cat)

    splits_path = out / "splits.json"
    if not splits_path.exists():
        is_test = (cat["official_split"] == "test").to_numpy()
        tv = hash_split(cat["ra"].to_numpy(), cat["dec"].to_numpy(), SPLIT_FRACTIONS)
        splits = {
            "train": np.nonzero(~is_test & (tv == "train"))[0],
            "val": np.nonzero(~is_test & (tv == "val"))[0],
            "test": np.nonzero(is_test)[0],
        }
        save_splits(splits, splits_path)

    pack_dir = out / "packs"
    if len(pack_paths(out)) < -(-n // pack_size):
        for stale in pack_dir.glob("pack-*"):
            stale.unlink()
        files = tqdm(cat["file_loc"].tolist(), desc="packing", mininterval=30)
        jpegs = ((i, encode_jpeg(load_resized(f, size))) for i, f in enumerate(files))
        write_packs(jpegs, pack_dir, pack_size=pack_size)

    raw_dir = Path(raw_root or scratch_root() / "gz_decals_raw")
    if cleanup_raw and raw_dir.exists():
        shutil.rmtree(raw_dir, ignore_errors=True)  # packs are complete; free ~22 GB

    if build_memmap:
        decode_to_memmap(out, memmap_path(size), n, size)
    print(f"[gz_decals] {n} galaxies ready in {out}")
    return out


def repack(size: int = 128, pack_size: int = PACK_SIZE) -> Path:
    """Copy a prepared dataset stored as ``shards/`` (tar, or folders Kaggle unpacked) into
    packs in the saved folder, byte for byte: JPEGs are copied, never re-encoded. Skipped when
    the packs are already complete. Catalogue and splits are copied alongside."""
    from tqdm import tqdm

    name = f"gz_decals_{size}"
    src = find_dir(name, "shards")
    if src is None or stored_format(src) not in ("tar", "unpacked"):
        raise FileNotFoundError(f"no {name} with shards/ in the inputs or saved folder")
    out = data_root() / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("catalog.parquet", "splits.json"):
        if (src / f).resolve() != (out / f).resolve():
            shutil.copyfile(src / f, out / f)
    import pandas as pd

    n = len(pd.read_parquet(out / "catalog.parquet", columns=["id"]))
    if len(pack_paths(out)) < -(-n // pack_size):
        for stale in (out / "packs").glob("pack-*"):
            stale.unlink()
        print(f"[gz_decals] repacking {n} images from {src} ({stored_format(src)})")
        jpegs = tqdm(iter_jpegs(src), total=n, desc="repacking", mininterval=30)
        written = write_packs(jpegs, out / "packs", pack_size=pack_size)
        if written != n:
            raise RuntimeError(f"repacked {written} images, the catalogue has {n}")
    print(f"[gz_decals] {len(pack_paths(out))} packs ready in {out / 'packs'}")
    return out


def add_leakage_flags(size: int = 128) -> int:
    """Add (or refresh) the ``in_galaxy10_test`` column after Galaxy10 has been prepared.

    Returns how many GZ galaxies are Galaxy10 test galaxies."""
    import pandas as pd

    path = prepared_dir(size) / "catalog.parquet"
    cat = pd.read_parquet(path)
    cat["in_galaxy10_test"] = galaxy10_test_flags(cat["ra"].to_numpy(), cat["dec"].to_numpy())
    cat.to_parquet(path)
    return int(cat["in_galaxy10_test"].sum())


class GZDecals(MemmapImages):
    """GZD-5 images with vote counts/fractions available as attributes.

    ``targets`` is left empty: SSL needs no labels, and the probes work on saved embeddings,
    looking labels up by the index each batch returns.
    """

    def __init__(self, size: int = 128, split: str | None = None, root: Path | None = None):
        import pandas as pd

        root = Path(root) if root else prepared_dir(size)
        self.catalog = pd.read_parquet(root / "catalog.parquet")
        images = decode_to_memmap(root, memmap_path(size), len(self.catalog), size)
        self.counts = self.catalog[ANSWER_COLUMNS].to_numpy(np.float32)
        self.fractions, self.totals = vote_fractions(self.counts)
        self.ra = self.catalog["ra"].to_numpy()
        self.dec = self.catalog["dec"].to_numpy()
        self.splits = load_splits(root / "splits.json")
        indices = self.splits[split] if split else None
        super().__init__(images, indices=indices, targets=None)
