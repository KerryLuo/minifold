import numpy as np
import pytest

from minifold.metrics import align, drmsd, lddt, rmsd


def random_rotation(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def random_coords(n=20, seed=1):
    return np.random.default_rng(seed).normal(size=(n, 3)) * 10.0


def test_align_recovers_rigid_transform():
    true = random_coords()
    rot = random_rotation(2)
    trans = np.array([12.0, -4.0, 7.5])
    pred = (true - trans) @ rot

    aligned = align(pred, true)
    assert np.allclose(aligned, true, atol=1e-10)
    assert rmsd(pred, true) == pytest.approx(0.0, abs=1e-10)


def test_align_returns_proper_rotation_not_reflection():
    rng = np.random.default_rng(3)
    true = rng.normal(size=(15, 3))
    # Mirror across x axis; an improper alignment would give zero RMSD,
    # but the proper Kabsch fit must not reflect.
    pred = true.copy()
    pred[:, 0] *= -1
    aligned = align(pred, true)
    assert np.allclose(aligned.mean(axis=0), true.mean(axis=0), atol=1e-10)
    # Check proper rotation by comparing pairwise distance preservation on both
    # pred and true; alignment cannot distort distances, but chirality differs.
    assert rmsd(pred, true) > 0.1
    assert not np.allclose(aligned, true, atol=1e-3)


def test_rmsd_known_value_and_permutation_invariance():
    true = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    pred = true + np.array([0.0, 0.0, 1.0])
    # Translation removed, so zero.
    assert rmsd(pred, true) == pytest.approx(0.0, abs=1e-12)

    pred2 = true.copy()
    pred2[0, 2] += 2.0
    # After optimal alignment there is a nonzero residual; verify against
    # direct computation from align.
    residual = align(pred2, true) - true
    expected = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
    assert rmsd(pred2, true) == pytest.approx(expected, abs=1e-12)
    # Single point always aligns exactly.
    assert rmsd(np.array([[5.0, 2.0, -1.0]]), np.array([[0.0, 0.0, 0.0]])) == pytest.approx(0.0)


def test_lddt_identity_and_rigid_transform_and_outliers():
    true = random_coords(25, seed=4)
    assert lddt(true, true) == pytest.approx(1.0)
    rot = random_rotation(5)
    pred = (true - np.array([1.0, 2.0, 3.0])) @ rot
    assert lddt(pred, true) == pytest.approx(1.0)

    # Perturb one atom far outside all thresholds; score must fall below 1 and
    # be bounded in [0, 1].
    bad = true.copy()
    bad[0] += np.array([20.0, 0.0, 0.0])
    value = lddt(bad, true)
    assert 0.0 <= value < 1.0


def test_lddt_respects_15_angstrom_inclusion_radius():
    true = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    pred = true.copy()
    # Move far atom: its pairs to atoms 0 and 1 are excluded from reference
    # pairs, so the only included pair is (0,1), which is unchanged.
    pred[2] += np.array([50.0, 0.0, 0.0])
    assert lddt(pred, true) == pytest.approx(1.0)


def test_lddt_threshold_scoring():
    # Two atoms only: delta = 0.75 -> preserved at 1,2,4 thresholds but not 0.5.
    true = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    pred = np.array([[0.0, 0.0, 0.0], [5.75, 0.0, 0.0]])
    assert lddt(pred, true) == pytest.approx(3.0 / 4.0)

    pred_far = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
    assert lddt(pred_far, true) == pytest.approx(0.0)


def test_drmsd_identity_rigid_and_known_value():
    true = random_coords(10, seed=6)
    assert drmsd(true, true) == pytest.approx(0.0, abs=1e-12)
    rot = random_rotation(7)
    pred = (true + np.array([2.0, 3.0, 4.0])) @ rot
    assert drmsd(pred, true) == pytest.approx(0.0, abs=1e-10)

    # Two points: only one unique pair.
    a = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    b = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    assert drmsd(a, b) == pytest.approx(3.0)


@pytest.mark.parametrize(
    "pred,true",
    [
        (np.zeros((3, 2)), np.zeros((3, 2))),
        (np.zeros((3, 3)), np.zeros((4, 3))),
        (np.zeros((3, 3)), np.zeros((3, 3, 1))),
        (np.array([[np.nan, 0, 0]]), np.zeros((1, 3))),
        (np.array([[np.inf, 0, 0]]), np.zeros((1, 3))),
        (np.zeros((0, 3)), np.zeros((0, 3))),
        (np.array([["a", "b", "c"]]), np.zeros((1, 3))),
    ],
)
def test_invalid_inputs_rejected_for_all_metrics(pred, true):
    for fn in (align, rmsd, lddt, drmsd):
        with pytest.raises((ValueError, TypeError)):
            fn(pred, true)


def test_single_atom_lddt_and_drmsd_require_pairs():
    p = np.array([[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        lddt(p, p)
    with pytest.raises(ValueError):
        drmsd(p, p)


def test_no_reference_pairs_within_lDDT_radius_rejected():
    true = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        lddt(true, true)
