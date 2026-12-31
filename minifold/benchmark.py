"""Paired evaluation. Target coordinates are used only inside scoring."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import Chain
from .metrics import drmsd, lddt, rmsd
from .model import MiniFold, Original, encode, train, train_original
from .predict import predict, reconstruct, transfer
from .templates import search


def check_split(train_set: list[Chain], test_set: list[Chain]) -> None:
    entries = {c.name.split(":")[0] for c in train_set}
    sequences = {c.sequence for c in train_set}
    for c in test_set:
        if c.name.split(":")[0] in entries or c.sequence in sequences:
            raise ValueError(f"{c.name} overlaps the training set")
        if search(c.sequence, train_set, min_identity=0.90, max_identity=1.0, min_score=-np.inf):
            raise ValueError(f"{c.name} has a near-duplicate in training (>=90% identity)")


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
    model: MiniFold, original: Original, library: list[Chain], test_set: list[Chain], seed: int
) -> list[dict]:
    rows = []
    for c in test_set:
        with torch.no_grad():
            baseline = original(encode(c.sequence).unsqueeze(0))[0].numpy()
        full, hits = predict(model, c.sequence, library)
        predictions = {"original": baseline, "minifold": full}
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
    for group in ("all", "hit", "no_hit"):
        for method in ("original", "sequence", "transfer", "minifold"):
            if method == "transfer" and group != "hit":
                continue
            subset = [
                r
                for r in rows
                if r["method"] == method
                and (group == "all" or bool(r["available_templates"]) == (group == "hit"))
            ]
            if not subset:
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
        model = train(library, epochs, seed)
        torch.save(model.state_dict(), output / f"minifold-{seed}.pt")
        # Small reduction-order changes can alter the LBFGS line search.
        try:
            torch.set_num_threads(1)
            rows.extend(evaluate(model, original, templates, test_set, seed))
        finally:
            torch.set_num_threads(threads)
    config = settings(library, extra_templates, seeds, epochs, baseline_epochs, baseline_threads)
    report(rows, output, config)
