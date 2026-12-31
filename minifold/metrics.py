"""Rigid-body alignment and structure-comparison metrics for MiniFold.

All functions operate on coordinate arrays of shape (L, 3) in Angstroms.
Callers are responsible for filtering residues/atoms before calling.
"""

from __future__ import annotations

import numpy as np

LDDT_INCLUSION_RADIUS = 15.0
LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)


def _validate_coords(pred, true, *, min_atoms: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return validated float64 copies of two coordinate arrays."""
    try:
        p = np.asarray(pred, dtype=np.float64)
        t = np.asarray(true, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("pred and true must be numeric coordinate arrays") from exc

    for name, arr in (("pred", p), ("true", t)):
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"{name} must have shape (L, 3), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite coordinates")
    if p.shape != t.shape:
        raise ValueError(f"pred and true must have the same shape, got {p.shape} and {t.shape}")
    if p.shape[0] < min_atoms:
        raise ValueError(f"at least {min_atoms} points are required, got {p.shape[0]}")
    return p, t


def _kabsch_rotation(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return the proper rotation R (det R = +1) minimizing ||p @ R.T - q||."""
    # Inputs are already centered.
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    # Prevent a reflection: flip the least-significant axis if det is -1.
    d = np.linalg.det(vt.T @ u.T)
    sign = 1.0 if d >= 0.0 else -1.0
    correction = np.diag([1.0, 1.0, sign])
    return vt.T @ correction @ u.T


def align(pred, true, *, apply_to=None) -> np.ndarray:
    """Align ``pred`` onto ``true`` with a proper rigid transform (rotation + translation).

    Uses the Kabsch algorithm with a reflection correction so the result is a
    proper rotation. Optionally apply the fitted transform to a full trace.
    """
    p, q = _validate_coords(pred, true, min_atoms=1)
    p_centroid = p.mean(axis=0)
    q_centroid = q.mean(axis=0)
    rotation = _kabsch_rotation(p - p_centroid, q - q_centroid)
    points = p if apply_to is None else np.asarray(apply_to)
    return (points - p_centroid) @ rotation.T + q_centroid


def rmsd(pred, true) -> float:
    """Optimal-alignment RMSD in Angstroms (per atom) after proper rigid fitting."""
    p, q = _validate_coords(pred, true, min_atoms=1)
    aligned = align(p, q)
    diff = aligned - q
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _pairwise_distances(x: np.ndarray) -> np.ndarray:
    diff = x[:, None, :] - x[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def lddt(pred, true) -> float:
    """Global C-alpha lDDT on reference pairs within 15 Angstroms.

    Each reference pair (i < j) contributes the average over the standard
    distance-deviation thresholds (0.5, 1, 2, 4 Angstroms). The result is the
    mean pair score in [0, 1]. The predicted structure is not aligned because
    lDDT is based on internal pairwise distances, making it alignment-free.
    """
    p, q = _validate_coords(pred, true, min_atoms=2)
    d_pred = _pairwise_distances(p)
    d_true = _pairwise_distances(q)

    iu, ju = np.triu_indices(p.shape[0], k=1)
    ref = d_true[iu, ju]
    mol = d_pred[iu, ju]
    included = ref <= LDDT_INCLUSION_RADIUS
    if not np.any(included):
        raise ValueError("no reference pairs within the lDDT inclusion radius")

    delta = np.abs(mol[included] - ref[included])
    thresholds = np.asarray(LDDT_THRESHOLDS, dtype=np.float64)
    preserved = delta[:, None] <= thresholds[None, :]
    return float(np.mean(preserved))


def drmsd(pred, true) -> float:
    """Distance RMSD in Angstroms over all unique atom pairs (i < j)."""
    p, q = _validate_coords(pred, true, min_atoms=2)
    d_pred = _pairwise_distances(p)
    d_true = _pairwise_distances(q)

    iu, ju = np.triu_indices(p.shape[0], k=1)
    delta = d_pred[iu, ju] - d_true[iu, ju]
    return float(np.sqrt(np.mean(delta * delta)))
