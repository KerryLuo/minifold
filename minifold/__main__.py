"""Command line interface; all model and data paths are explicit or local."""

import argparse
from pathlib import Path

import numpy as np
import torch
from Bio import SeqIO
from Bio.SeqUtils import seq3

from .benchmark import benchmark, check_split, score
from .data import discover, download, find_family, load
from .model import MiniFold, save_model, train
from .msa import build_alignment, evidence, family_sequences
from .plot import plot_comparison
from .predict import predict
from .templates import overlaps


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def save_pdb(path: Path, sequence: str, coords: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("REMARK   1 MINIFOLD PREDICTED C-ALPHA TRACE\n")
        for i, (aa, (x, y, z)) in enumerate(zip(sequence, coords, strict=True), 1):
            name = seq3(aa).upper()
            f.write(
                f"ATOM  {i:5d}  CA  {name:3} A{i:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C  \n"
            )
        f.write("TER\nEND\n")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="minifold", description=__doc__)
    parser.add_argument("--threads", type=positive, default=2, help="MiniFold training threads")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download a list of PDB:label_asym_id chains")
    fetch.add_argument("manifest", type=Path)
    fetch.add_argument("output", type=Path)
    fit = commands.add_parser("train", help="train the distance model")
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--output", type=Path, default=Path("runs/model.pt"))
    run = commands.add_parser("benchmark", help="retrain both models and score held-out chains")
    run.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    run.add_argument("--baseline-epochs", type=positive, default=200)
    run.add_argument("--baseline-threads", type=positive, default=4)
    run.add_argument("--output", type=Path, default=Path("runs/benchmark"))
    infer = commands.add_parser("predict", help="write a Cα-only PDB")
    source = infer.add_mutually_exclusive_group(required=True)
    source.add_argument("--sequence")
    source.add_argument("--fasta", type=Path)
    source.add_argument("--target", help="use one chain in --test and report accuracy")
    infer.add_argument("--plot", type=Path, help="save comparison PNG (requires --target)")
    infer.add_argument("--weights", type=Path, default=Path("weights/minifold.pt"))
    alignment = infer.add_mutually_exclusive_group()
    alignment.add_argument(
        "--homologs", type=Path, help="local FASTA database of related sequences"
    )
    alignment.add_argument("--msa", type=Path, help="query-first A3M alignment, optionally gzipped")
    alignment.add_argument("--pfam", help="fetch a protein family from UniProtKB by Pfam ID")
    alignment.add_argument(
        "--find-family",
        action="store_true",
        help="send sequence to RCSB to identify a Pfam family and retrieve UniProtKB relatives",
    )
    infer.add_argument("--save-msa", type=Path, help="save the projected alignment as A3M")
    templates = infer.add_mutually_exclusive_group()
    templates.add_argument("--no-templates", action="store_true")
    templates.add_argument(
        "--rcsb", action="store_true", help="send sequence to RCSB and add related PDB templates"
    )
    infer.add_argument("--output", type=Path, default=Path("runs/prediction.pdb"))
    for cmd in (fit, run, infer):
        cmd.add_argument("--library", type=Path, default=Path("data/train.json"))
    for cmd in (fit, run):
        cmd.add_argument("--epochs", type=positive, default=16)
    for cmd in (run, infer):
        cmd.add_argument("--test", type=Path, default=Path("data/test.json"))
        cmd.add_argument(
            "--extra-templates", type=Path, help="add a template snapshot for inference only"
        )
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.command == "fetch":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        download(args.manifest, args.output)
    elif args.command == "train":
        chains = load(args.library)
        model = train(chains, args.epochs, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_model(model, chains, args.output)
    elif args.command == "benchmark":
        benchmark(
            load(args.library),
            load(args.test),
            args.output,
            args.seeds,
            args.epochs,
            args.baseline_epochs,
            args.baseline_threads,
            load(args.extra_templates) if args.extra_templates else [],
        )
    else:
        torch.set_num_threads(1)
        if args.plot and not args.target:
            parser.error("--plot requires --target")
        if args.no_templates and args.extra_templates:
            parser.error("--extra-templates conflicts with --no-templates")
        target = None
        if args.target:
            target = next((c for c in load(args.test) if c.name == args.target), None)
            if target is None:
                parser.error(f"Chain {args.target} not found in {args.test}")
            sequence = target.sequence
        elif args.fasta:
            sequence = str(SeqIO.read(args.fasta, "fasta").seq).upper()
        else:
            sequence = args.sequence.strip().upper()
        library = [] if args.no_templates else load(args.library)
        if args.extra_templates:
            library.extend(load(args.extra_templates))
        checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
        if target:
            if "training" not in checkpoint:
                parser.error("Scoring requires a checkpoint with training sequence metadata")
            if any(overlaps(name, seq, target) for name, seq in checkpoint["training"]):
                parser.error(f"{target.name} overlaps the checkpoint's training set")
            check_split(library, [target])
        if args.rcsb:
            exclude = target.name.split(":")[0] if target else ""
            for candidate in discover(sequence, exclude):
                if not target or not overlaps(candidate.name, candidate.sequence, target):
                    library.append(candidate)
        model = MiniFold()
        model.load_state_dict(checkpoint.get("weights", checkpoint))
        profile = None
        family = find_family(sequence) if args.find_family else args.pfam
        if family:
            print(f"Pfam family: {family}")
        elif args.find_family:
            print("No unambiguous Pfam family found. Skipping MSA restraints.")
        msa_path = family_sequences(family) if family else args.msa or args.homologs
        if msa_path:
            alignment = build_alignment(sequence, msa_path, aligned=bool(args.msa))
            if args.save_msa:
                alignment.save(args.save_msa)
            profile = evidence(alignment)
            n_contacts = int((profile.contacts > 0).sum()) // 2
            print(
                f"MSA: {profile.depth} sequences, effective depth {profile.effective_depth:.1f}, "
                f"{n_contacts} candidate contacts"
            )
        elif args.save_msa:
            parser.error("--save-msa requires a family or an input alignment")
        coords, hits = predict(model, sequence, library, msa=profile)
        if not hits:
            print("No structural template used. The global fold is highly uncertain.")
        for hit in hits:
            print(f"{hit.name}: {hit.identity:.1%} identity, {hit.coverage:.1%} coverage")
        save_pdb(args.output, sequence, coords)
        print(f"Wrote {len(coords)} Cα positions to {args.output}")
        if target is not None:
            for key, value in score(target, coords).items():
                print(f"{key}: {value:.4f}")
            if args.plot:
                plot_comparison(coords, target, args.plot)


if __name__ == "__main__":
    main()
