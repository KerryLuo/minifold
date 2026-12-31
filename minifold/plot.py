"""Headless comparison plots for predicted and experimental C-alpha traces."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import Chain
from .metrics import align, lddt


def plot_comparison(pred: np.ndarray, target: Chain, output: Path) -> None:
    """Save a headless 3D PNG comparing a full prediction with a target chain.

    Alignment and metrics use only target-observed residues; the predicted trace
    is transformed with the same rigid transform and drawn over all residues.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    pred_coords = np.asarray(pred, dtype=np.float64)
    target_coords = np.asarray(target.coords, dtype=np.float64)
    mask = np.asarray(target.observed, dtype=bool)
    length = len(target.sequence)
    if pred_coords.shape != (length, 3):
        raise ValueError(f"pred must have shape {(length, 3)}, got {pred_coords.shape}")
    if target_coords.shape != (length, 3):
        raise ValueError(f"target coords must have shape {(length, 3)}, got {target_coords.shape}")
    if mask.shape != (length,):
        raise ValueError(f"target observed mask must have length {length}")
    if not np.all(np.isfinite(pred_coords)):
        raise ValueError("pred contains non-finite coordinates")
    if not np.any(mask):
        raise ValueError("target has no observed residues")

    true_observed = target_coords[mask]
    pred_observed = pred_coords[mask]
    if not np.all(np.isfinite(true_observed)):
        raise ValueError("observed target coordinates must be finite")

    aligned_pred = align(pred_observed, true_observed, apply_to=pred_coords)
    rmsd_value = float(np.sqrt(np.mean(np.sum((aligned_pred[mask] - true_observed) ** 2, axis=1))))
    try:
        lddt_value = lddt(pred_observed, true_observed)
    except ValueError:
        lddt_value = float("nan")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(8.0, 6.6), dpi=200, layout="constrained", facecolor="#fbfaf7")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection="3d", facecolor="#fbfaf7")
    ax.computed_zorder = False

    ax.plot(
        aligned_pred[:, 0],
        aligned_pred[:, 1],
        aligned_pred[:, 2],
        color="#0072B2",
        linewidth=2.1,
        alpha=0.88,
        label="Predicted",
        zorder=2,
    )
    # Matplotlib breaks the line at unresolved (NaN) positions.
    ax.plot(
        *target_coords.T,
        color="#D55E00",
        linewidth=2.2,
        marker="o",
        markersize=3.5,
        alpha=0.92,
        zorder=3,
        label="Experimental",
    )

    points = np.vstack([aligned_pred, true_observed])
    center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    half_span = max(float(np.max(np.ptp(points, axis=0))) * 0.55, 1.0)
    for setter, axis in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), range(3)):
        setter(center[axis] - half_span, center[axis] + half_span)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.view_init(elev=22, azim=-60)

    ax.set_xlabel("x (Å)", labelpad=6)
    ax.set_ylabel("y (Å)", labelpad=6)
    ax.set_zlabel("z (Å)", labelpad=6)
    ax.tick_params(labelsize=8, pad=2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#d5d0c8", fontsize=9)

    metrics_text = f"Aligned RMSD {rmsd_value:.2f} Å  ·  Cα lDDT {lddt_value:.3f}"
    if not np.isfinite(lddt_value):
        metrics_text = f"Aligned RMSD {rmsd_value:.2f} Å  ·  Cα lDDT n/a"
    fig.suptitle(target.name, fontsize=15, fontweight="bold", color="#222222")
    ax.set_title(metrics_text, fontsize=10.5, color="#555555", pad=12)

    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
