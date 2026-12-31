"""Paired evaluation. Target coordinates are used only inside scoring."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import Chain
from .metrics import drmsd, lddt, rmsd
from .model import MiniFold, Original, encode, save_model, train, train_original
from .predict import predict, reconstruct, transfer
from .templates import overlaps, search


def check_split(train_set: list[Chain], test_set: list[Chain]) -> None:
    for c in test_set:
        for reference in train_set:
            if overlaps(reference.name, reference.sequence, c):
                raise ValueError(f"{c.name} overlaps training or template entry {reference.name}")


def score(target: Chain, pred: np.ndarray) -> dict:
    mask = target.observed
    p, t = pred[mask], target.coords[mask]
    bonds = np.linalg.norm(np.diff(pred, axis=0), axis=-1)
    return {
        "rmsd": rmsd(p, t),
        "lddt": lddt(p, t),
        "drmsd": drmsd(p, t),
        "bond_mae": float(np.abs(bonds - 3.8).mean()),
    }


def evaluate(
    model: MiniFold,
    original: Original,
    library: list[Chain],
    test_set: list[Chain],
    seed: int,
    *,
    masked: Original,
    extra_templates=(),
) -> list[dict]:
    rows = []
    for c in test_set:
        with torch.no_grad():
            tokens = encode(c.sequence).unsqueeze(0)
            baseline = original(tokens)[0].numpy()
            corrected = masked(tokens)[0].numpy()
        full, hits = predict(model, c.sequence, [*library, *extra_templates])
        base_hit = bool(search(c.sequence, library)) if extra_templates else bool(hits)
        predictions = {"original": baseline, "masked": corrected, "minifold": full}
        if hits:
            predictions["sequence"] = reconstruct(model, c.sequence, [])
            predictions["transfer"] = transfer(hits[0])
        else:
            predictions["sequence"] = full
        for method, coords in predictions.items():
            rows.append(
                {
                    "seed": seed,
                    "target": c.name,
                    "length": len(c.sequence),
                    "observed": int(c.observed.sum()),
                    "method": method,
                    "base_hit": int(base_hit),
                    "available_templates": ";".join(h.name for h in hits),
                    "top_identity": hits[0].identity if hits else None,
                    "top_coverage": hits[0].coverage if hits else None,
                    **score(c, coords),
                }
            )
    return rows


def summarize(rows: list[dict]) -> dict:
    """Equal weight per target per seed. No transfer-only estimate for missing hits."""
    result = {}
    for group in ("all", "base_hit", "base_miss"):
        cohort = [
            r for r in rows if group == "all" or bool(int(r["base_hit"])) == (group == "base_hit")
        ]
        for method in ("original", "masked", "sequence", "transfer", "minifold"):
            subset = [r for r in cohort if r["method"] == method]
            if not subset or (
                method == "transfer" and not all(r["available_templates"] for r in cohort)
            ):
                continue
            result[f"{group}/{method}"] = {
                "chains": len({r["target"] for r in subset}),
                **{
                    key: float(np.mean([r[key] for r in subset]))
                    for key in ("rmsd", "lddt", "drmsd", "bond_mae")
                },
            }
    return result


def report(rows: list[dict], output: Path, config: dict) -> None:
    output.mkdir(exist_ok=True, parents=True)
    with (output / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = json.dumps({"config": config, "means": summarize(rows)}, indent=2, allow_nan=False)
    (output / "summary.json").write_text(summary + "\n")
    print(summary)


def settings(library, extra_templates, seeds, epochs, baseline_epochs, baseline_threads):
    return {
        "seeds": seeds,
        "epochs": epochs,
        "baseline_epochs": baseline_epochs,
        "training_threads": torch.get_num_threads(),
        "baseline_training_threads": baseline_threads,
        "evaluation_threads": 1,
        "training_chains": len(library),
        "extra_templates": [c.name for c in extra_templates],
        "torch": torch.__version__,
    }


def benchmark(
    library,
    test_set,
    output,
    seeds,
    epochs,
    baseline_epochs,
    baseline_threads=4,
    extra_templates=(),
):
    templates = [*library, *extra_templates]
    check_split(templates, test_set)
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    for seed in seeds:
        print(f"Seed {seed}: training original architecture", flush=True)
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(baseline_threads)
            original = train_original(library, baseline_epochs, seed)
        finally:
            torch.set_num_threads(threads)
        masked = train_original(library, baseline_epochs, seed, mask_padding=True)
        model = train(library, epochs, seed)
        save_model(model, library, output / f"minifold-{seed}.pt")
        # Small reduction-order changes can alter the LBFGS line search.
        try:
            torch.set_num_threads(1)
            rows.extend(
                evaluate(
                    model,
                    original,
                    library,
                    test_set,
                    seed,
                    masked=masked,
                    extra_templates=extra_templates,
                )
            )
        finally:
            torch.set_num_threads(threads)
    config = settings(library, extra_templates, seeds, epochs, baseline_epochs, baseline_threads)
    report(rows, output, config)
