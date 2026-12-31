"""Single-GPU MiniFold training with validation, restartable epochs and CPU exports."""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from minifold.__main__ import positive, save_pdb
from minifold.benchmark import check_split
from minifold.data import ALPHABET, load
from minifold.model import MiniFold, checkpoint_data, loss
from minifold.predict import predict


def split_data(chains):
    """Keep chains from the same entry together. Use the same split across seeds."""
    entries = sorted({c.name.split(":")[0].upper() for c in chains})
    if len(entries) < 2:
        raise ValueError("Need at least two distinct PDB entries for training and validation")
    random.Random(7).shuffle(entries)
    held_out = set(entries[: max(1, round(len(entries) * 0.1))])
    train, validation = [], []
    for c in chains:
        if not 4 <= len(c.sequence) <= 512 or set(c.sequence) - set(ALPHABET):
            raise ValueError(f"Invalid sequence in {c.name}: expected 4 to 512 residues")
        group = validation if c.name.split(":")[0].upper() in held_out else train
        group.append(c)
    check_split(train, validation)
    return train, validation


def atomic_save(payload, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def export_best(directory, best, history):
    """Only publish the completed bundle after loading the checkpoint on CPU."""
    best_path = directory / "best.pt"
    atomic_save(best, best_path)
    model = MiniFold.from_checkpoint(torch.load(best_path, map_location="cpu", weights_only=True))
    # A fixed synthetic input verifies inference without accessing the test set.
    sequence = ALPHABET[:20]
    coords, _ = predict(model, sequence, [])
    save_pdb(directory / "check.pdb", sequence, coords)
    write_metrics(directory, history)
    bundle = directory / "minifold.zip"
    tmp = bundle.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for name in ("best.pt", "last.pt", "metrics.csv", "settings.json", "check.pdb"):
            archive.write(directory / name, name)
    tmp.replace(bundle)
    print(
        f"Verified best.pt on CPU (epoch {best['epoch']}, validation loss {best['val_loss']:.5f})."
    )
    print(f"Download: {bundle.resolve()}", flush=True)


def write_metrics(directory, history):
    with (directory / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def run(args):
    torch.set_num_threads(2)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Check nvidia-smi and the Runpod PyTorch template. "
            "For a local CPU test explicitly use --device cpu."
        )
    device = torch.device(args.device)
    print(
        f"PyTorch {torch.__version__} | {device}: "
        f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else 'local'}",
        flush=True,
    )
    directory = args.run_dir
    last_path = directory / "last.pt"
    if args.resume and not last_path.is_file():
        raise FileNotFoundError(f"No completed epoch in {directory}. Use a fresh --run-dir.")
    if not args.resume and directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"{directory} is not empty. Use a fresh --run-dir or --resume.")

    chains = load(args.library)
    train, validation = split_data(chains)
    if args.smoke:
        train, validation = train[:4], validation[:2]
    epochs = 1 if args.smoke else args.epochs
    lr = args.lr if args.lr is not None else (0.003 if args.size == "tiny" else 0.0003)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be positive and finite")
    torch.manual_seed(args.seed)
    model = MiniFold(args.size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    settings = {
        "size": args.size,
        "epochs": epochs,
        "seed": args.seed,
        "lr": lr,
        "smoke": args.smoke,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": args.device,
        "torch": str(torch.__version__),
        "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
        "train": [c.name for c in train],
        "validation": [c.name for c in validation],
    }
    print(
        f"{args.size}: {settings['parameters']:,} parameters | {len(train)} training, "
        f"{len(validation)} validation | {directory.resolve()}",
        flush=True,
    )
    best = None
    history = []
    if args.resume:
        state = torch.load(last_path, weights_only=True, map_location="cpu")
        if settings != state["settings"]:
            raise ValueError(
                "Resume requires the same arguments, dataset, device type and PyTorch version."
            )
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best, history = state["best"], state["history"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        print(f"Restored epoch {len(history)}/{epochs}", flush=True)
        del state
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    for epoch in range(len(history) + 1, epochs + 1):
        started = time.monotonic()
        model.train()
        total = 0.0
        for step, idx in enumerate(torch.randperm(len(train)).tolist(), 1):
            optimizer.zero_grad(set_to_none=True)
            error = loss(model, train[idx])
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += error.item()
            if step % 250 == 0:
                print(
                    f"Epoch {epoch}: {step}/{len(train)} chains, loss {total / step:.5f}",
                    flush=True,
                )
        model.eval()
        with torch.no_grad():
            val = sum(loss(model, c).item() for c in validation) / len(validation)
        if not math.isfinite(val + total):
            raise FloatingPointError("Nonfinite loss. Keeping the last valid checkpoint.")
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(train),
                "val_loss": val,
                "lr": scheduler.get_last_lr()[0],
            }
        )
        scheduler.step()
        current = {**checkpoint_data(model, train), "epoch": epoch, "val_loss": val}
        improved = best is None or val < best["val_loss"]
        if improved:
            best = current
        atomic_save(
            {
                **current,
                "best": best,
                "history": history,
                "settings": settings,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            },
            last_path,
        )
        if improved:
            atomic_save(best, directory / "best.pt")
        write_metrics(directory, history)
        print(
            f"Epoch {epoch}/{epochs} | train {total / len(train):.5f} | validation {val:.5f} "
            f"| best epoch {best['epoch']} | {time.monotonic() - started:.1f}s",
            flush=True,
        )
    export_best(directory, best, history)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--size", choices=MiniFold.SIZES, default="tiny")
    parser.add_argument("--library", type=Path, default=Path("data/train.json"))
    parser.add_argument("--epochs", type=positive, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lr", type=float, help="default: 0.003 for tiny, 0.0003 for medium")
    parser.add_argument("--run-dir", type=Path, required=True, help="dedicated output folder")
    parser.add_argument("--smoke", action="store_true", help="one epoch on a small subset")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt in --run-dir")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
