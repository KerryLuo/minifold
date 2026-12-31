"""Reconstruct a Cα trace from learned geometry and optional template restraints."""

import numpy as np
import torch
from torch.nn import functional as F

from .data import ALPHABET, Chain
from .model import CENTERS, MiniFold, encode, volume
from .msa import Evidence
from .templates import Hit, search


def transfer(hit: Hit) -> np.ndarray:
    """Simple baseline: copy the best alignment, interpolate gaps, extend ends."""
    coords = hit.coords
    idx = np.flatnonzero(np.isfinite(coords).all(axis=1))
    steps = np.arange(len(coords))
    xyz = np.column_stack([np.interp(steps, idx, col[idx]) for col in coords.T])
    for end, neighbor, missing in (
        (idx[0], idx[1], steps[steps < idx[0]]),
        (idx[-1], idx[-2], steps[steps > idx[-1]]),
    ):
        direction = coords[end] - coords[neighbor]
        unit = direction / max(np.linalg.norm(direction), 1e-6)
        xyz[missing] += 3.8 * np.abs(missing - end)[:, None] * unit
    return xyz


def embed(distances: torch.Tensor, signed: torch.Tensor) -> torch.Tensor:
    """Classical multidimensional scaling; signed volumes resolve the mirror choice."""
    squared = distances.square()
    squared.fill_diagonal_(0)
    centered = squared - squared.mean(0)
    gram = -0.5 * (centered - centered.mean(1, keepdim=True))
    values, axes = torch.linalg.eigh(gram)
    xyz = axes[:, -3:] * values[-3:].clamp_min(0).sqrt()
    if volume(xyz).dot(signed) < 0:
        xyz[:, -1].neg_()
    return xyz


def restraints(hits: list[Hit], size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine template distances independent of each PDB coordinate frame."""
    total = torch.zeros(size, size)
    weight = torch.zeros_like(total)
    for hit in hits:
        coords = torch.tensor(hit.coords, dtype=torch.float32)
        valid = coords.isfinite().all(1)
        mask = valid[:, None] & valid[None, :]
        # Give much less influence to distant homologs when a close one exists.
        w = mask * (hit.score / hits[0].score) ** 4
        weight += w
        total += w * torch.cdist(coords.nan_to_num(), coords.nan_to_num())
    return total / weight.clamp_min(1e-8), weight


def reconstruct(
    model: MiniFold, sequence: str, hits: list[Hit], msa: Evidence | None = None
) -> np.ndarray:
    """Fit coordinates using only predictions, mapped templates and geometry priors."""
    n = len(sequence)
    if msa is not None and msa.query != sequence:
        raise ValueError("MSA query differs from the prediction sequence")
    with torch.no_grad():
        logits, signed = model(encode(sequence))
        probs = logits.softmax(-1)
        expected = probs @ CENTERS
        variance = (probs @ CENTERS.square() - expected.square()).clamp_min(0)
        learned_weight = 1 / (variance + 4)
        ref, confidence = restraints(hits, n)
        # A reliable mapped distance takes priority over a statistical contact.
        contacts = None if msa is None else msa.contacts * (confidence == 0)
        if contacts is not None and not contacts.any():
            contacts = None
        if hits:
            start = torch.tensor(transfer(hits[0]), dtype=torch.float32)
            # Break collinearity in gaps and give LBFGS a direction at overlaps.
            noise = torch.randn(start.shape, generator=torch.Generator().manual_seed(0))
            start += 0.2 * noise * (~torch.tensor(np.isfinite(hits[0].coords)))
        else:
            start = embed(expected, signed)

    xyz = start.contiguous().clone().requires_grad_()
    optimizer = torch.optim.LBFGS([xyz], max_iter=100, line_search_fn="strong_wolfe")
    sep = (torch.arange(n)[:, None] - torch.arange(n)).abs()
    # Balance local constraints and the O(L²) long-range terms across lengths.
    scale = torch.where(sep <= 5, 1.0, 8 / n)
    learned_weight *= scale / (1 + 25 * confidence)
    template_weight = confidence * scale
    clash = (sep > 1).float()

    def objective():
        optimizer.zero_grad()
        d = torch.cdist(xyz, xyz)
        bond = (d.diagonal(1) - 3.8).square().sum()
        # Cα virtual bond angles typically put second neighbors 5-7 Å apart.
        angle = F.relu((d.diagonal(2) - 6).abs() - 1.1).square().sum()
        repulsion = (clash * F.relu(3.6 - d).square()).sum()
        geometry = (volume(xyz) - signed).square().sum()
        learned = (learned_weight * (d - expected).square()).sum()
        template = (template_weight * (d - ref).square()).sum()
        loss = 60 * bond + 6 * angle + 2 * repulsion + geometry + learned + template
        if contacts is not None:
            loss = loss + (contacts * F.relu(d - 8).square()).sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    if not xyz.isfinite().all():
        raise FloatingPointError("Coordinate optimization diverged")
    return xyz.detach().numpy()


def predict(
    model: MiniFold, sequence: str, library: list[Chain], *, msa: Evidence | None = None
) -> tuple[np.ndarray, list[Hit]]:
    sequence = sequence.upper()
    if not 4 <= len(sequence) <= 512 or set(sequence) - set(ALPHABET):
        raise ValueError("Expected 4 to 512 amino acids (standard letters or X)")
    hits = search(sequence, library)
    return reconstruct(model.eval(), sequence, hits, msa), hits
