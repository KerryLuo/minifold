import numpy as np
import pytest

pytest.importorskip("matplotlib")

from minifold.data import Chain
from minifold.plot import plot_comparison


def helix(length: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    angle = np.arange(length) * 1.7
    coords = np.column_stack([2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * np.arange(length)])
    return coords + rng.normal(scale=0.05, size=(length, 3))


def test_plot_comparison_writes_attractive_png_with_gaps(tmp_path):
    target_coords = helix(28)
    target_coords[9:13] = np.nan
    target_coords[20] = np.nan
    target = Chain("TEST:1", "ACDEFGHIKLMNPQRSTVWYACDEFGHI", target_coords)

    pred = helix(28, seed=2) + np.array([20.0, -15.0, 8.0])
    pred_before = pred.copy()
    output = tmp_path / "nested" / "comparison.png"

    plot_comparison(pred, target, output)

    data = output.read_bytes()
    assert output.exists()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(data) > 10_000
    np.testing.assert_array_equal(pred, pred_before)
    assert np.isnan(target.coords[9:13]).all()
    assert target.observed.sum() == 23


def test_plot_comparison_handles_single_observed_residue(tmp_path):
    coords = np.full((3, 3), np.nan)
    coords[1] = [1.0, 2.0, 3.0]
    target = Chain("ONE:1", "ACG", coords)
    pred = np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
    output = tmp_path / "single.png"

    plot_comparison(pred, target, output)

    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_plot_comparison_rejects_invalid_prediction(tmp_path):
    target = Chain("BAD:1", "ACG", helix(3))
    with pytest.raises(ValueError):
        plot_comparison(np.zeros((2, 3)), target, tmp_path / "bad.png")
    bad = np.zeros((3, 3))
    bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        plot_comparison(bad, target, tmp_path / "bad.png")
