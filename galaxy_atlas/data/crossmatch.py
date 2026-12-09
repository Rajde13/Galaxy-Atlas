"""Sky crossmatching with a k-d tree on unit vectors (no astropy needed, exact on the sphere).

Used to:
- find Galaxy10 galaxies inside Galaxy Zoo DECaLS (Galaxy10 is a subset of it), so probe
  training sets never contain a Galaxy10 test galaxy (the leakage guard);
- attach spectroscopic redshifts from SDSS / NSA catalogues;
- de-duplicate the ~1M expansion against the 300k core set.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra, dec = np.radians(np.asarray(ra_deg, float)), np.radians(np.asarray(dec_deg, float))
    cos_dec = np.cos(dec)
    return np.stack([cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)], axis=-1)


def _chord(radius_arcsec: float) -> float:
    return 2 * np.sin(np.radians(radius_arcsec / 3600) / 2)


def crossmatch(
    ra1: np.ndarray, dec1: np.ndarray, ra2: np.ndarray, dec2: np.ndarray, radius_arcsec: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest neighbour in catalogue 2 for each source in catalogue 1, within ``radius_arcsec``.

    Returns ``(idx1, idx2, sep_arcsec)`` for the matched pairs only.
    """
    tree = cKDTree(radec_to_xyz(ra2, dec2))
    dist, idx = tree.query(radec_to_xyz(ra1, dec1), k=1, distance_upper_bound=_chord(radius_arcsec))
    ok = np.isfinite(dist)
    sep = np.degrees(2 * np.arcsin(np.clip(dist[ok] / 2, 0, 1))) * 3600
    return np.nonzero(ok)[0], idx[ok], sep


def leakage_mask(
    train_ra: np.ndarray,
    train_dec: np.ndarray,
    test_ra: np.ndarray,
    test_dec: np.ndarray,
    radius_arcsec: float = 1.0,
) -> np.ndarray:
    """Boolean mask over the training catalogue: ``True`` = keep (not within radius of a test
    galaxy). Apply it to every probe/classifier training set."""
    if len(test_ra) == 0:
        return np.ones(len(train_ra), dtype=bool)
    tree = cKDTree(radec_to_xyz(test_ra, test_dec))
    dist, _ = tree.query(
        radec_to_xyz(train_ra, train_dec), k=1, distance_upper_bound=_chord(radius_arcsec)
    )
    return ~np.isfinite(dist)
