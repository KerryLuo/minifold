"""Paired MSA evaluation with frozen checkpoints, reference library and test split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .benchmark import check_split, score
from .data import load
from .model import MiniFold
from .msa import build_alignment, evidence, family_sequences
from .predict import reconstruct
from .templates import overlaps, search


def compare(weights, output, *, refresh=False):
    torch.set_num_threads(1)
    library = load(Path("data/train.json"))
    targets = load(Path("data/test.json"))
    check_split(library, targets)
    families = dict(line.split() for line in Path("data/families.txt").read_text().splitlines())
    models = []
    for path in weights:
        state = torch.load(path, weights_only=True, map_location="cpu")
        if any(overlaps(n, s, c) for c in targets for n, s in state["training"]):
            raise ValueError(f"Training overlap in {path}")
        model = MiniFold()
        model.load_state_dict(state["weights"])
        models.append((path.stem, model.eval()))

    rows = []
    for c in targets:
        family = families[c.name]
        snapshot = Path("data/msa") / (c.name.replace(":", "_") + ".a3m.gz")
        if refresh:
            build_alignment(c.sequence, family_sequences(family)).save(snapshot)
        profile = evidence(build_alignment(c.sequence, snapshot, aligned=True))
        hits = search(c.sequence, library)
        for name, net in models:
            for use_msa in (False, True):
                msa = profile if use_msa else None
                raw = reconstruct(net, c.sequence, [], msa)
                full = reconstruct(net, c.sequence, hits, msa) if hits else raw
                for mode, pred in (("no_templates", raw), ("default", full)):
                    rows.append(
                        {
                            "model": name,
                            "target": c.name,
                            "family": family,
                            "templates": len(hits),
                            "mode": mode,
                            "msa": int(use_msa),
                            "depth": profile.depth,
                            "effective_depth": profile.effective_depth,
                            "contacts": int((profile.contacts > 0).sum()) // 2,
                            **score(c, pred),
                        }
                    )
    means = {}
    for mode in ("no_templates", "default", "base_miss"):
        for flag in (0, 1):
            cohort = [
                r
                for r in rows
                if r["msa"] == flag
                and (
                    r["mode"] == mode
                    or (mode == "base_miss" and not r["templates"] and r["mode"] == "default")
                )
            ]
            means[f"{mode}/msa={flag}"] = {
                "chains": len({r["target"] for r in cohort}),
                **{
                    k: float(np.mean([r[k] for r in cohort]))
                    for k in ("rmsd", "lddt", "drmsd", "bond_mae")
                },
            }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = json.dumps({"models": [name for name, _ in models], "means": means}, indent=2)
    (output / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", nargs="+", type=Path, default=[Path("weights/minifold.pt")])
    parser.add_argument("--output", type=Path, default=Path("runs/msa"))
    parser.add_argument("--refresh", action="store_true", help="rebuild snapshots from UniProtKB")
    args = parser.parse_args()
    compare(args.weights, args.output, refresh=args.refresh)
