"""Paired MSA evaluation with frozen checkpoints, reference library and test split."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .benchmark import check_split, score
from .data import load
from .model import MiniFold
from .msa import build_alignment, evidence, family_sequences
from .predict import reconstruct
from .templates import overlaps, search


def shuffled(profile, seed):
    """Keep the weights and sequence separations, randomize which residues are linked."""
    generator = torch.Generator().manual_seed(seed)
    contacts = torch.zeros_like(profile.contacts)
    for offset in range(1, len(profile.query)):
        diagonal = profile.contacts.diagonal(offset)
        contacts.diagonal(offset).copy_(
            diagonal[torch.randperm(len(diagonal), generator=generator)]
        )
    return replace(profile, contacts=contacts + contacts.T)


def contact_counts(target, profile):
    """Post-hoc validation only, on pairs with two experimentally observed sites."""
    i, j = torch.nonzero(profile.contacts.triu(1), as_tuple=True)
    distances = np.linalg.norm(target.coords[i.numpy()] - target.coords[j.numpy()], axis=-1)
    return {
        "within_8A": int((distances <= 8).sum()),
        "observed_pairs": int(np.isfinite(distances).sum()),
    }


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
    for index, c in enumerate(targets):
        family = families[c.name]
        snapshot = Path("data/msa") / (c.name.replace(":", "_") + ".a3m.gz")
        if refresh:
            build_alignment(c.sequence, family_sequences(family)).save(snapshot)
        profile = evidence(build_alignment(c.sequence, snapshot, aligned=True))
        hits = search(c.sequence, library)
        for m, (name, net) in enumerate(models):
            control = shuffled(profile, 1000 * index + m)
            for variant, msa in (("off", None), ("on", profile), ("shuffled", control)):
                raw = reconstruct(net, c.sequence, [], msa)
                predictions = {"no_templates": raw}
                if variant != "shuffled":
                    predictions["default"] = (
                        reconstruct(net, c.sequence, hits, msa) if hits else raw
                    )
                for mode, pred in predictions.items():
                    rows.append(
                        {
                            "model": name,
                            "target": c.name,
                            "family": family,
                            "templates": len(hits),
                            "mode": mode,
                            "msa": variant,
                            "depth": profile.depth,
                            "effective_depth": profile.effective_depth,
                            "contacts": int((msa.contacts > 0).sum()) // 2 if msa else 0,
                            **(
                                contact_counts(c, msa)
                                if msa
                                else {"within_8A": 0, "observed_pairs": 0}
                            ),
                            **score(c, pred),
                        }
                    )
    means = {}
    for mode in ("no_templates", "default", "base_miss"):
        for flag in ("off", "on", "shuffled"):
            cohort = [
                r
                for r in rows
                if r["msa"] == flag
                and (
                    r["mode"] == mode
                    or (mode == "base_miss" and not r["templates"] and r["mode"] == "default")
                )
            ]
            if not cohort:
                continue
            n = sum(r["observed_pairs"] for r in cohort)
            means[f"{mode}/msa={flag}"] = {
                "chains": len({r["target"] for r in cohort}),
                "contact_precision": sum(r["within_8A"] for r in cohort) / n if n else None,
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
