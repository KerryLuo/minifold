# Train MiniFold on Runpod

Use the `feat/minifold-template-prediction` branch. The script trains from scratch using [data/train.json](data/train.json). The default run uses 54 chains for training and six for validation. It leaves the 20 test chains alone. This is a small dataset, so a CPU is also practical.

The network learns Cα distances and handedness from amino acid sequences. The existing alignments in `data/msa/` belong to test targets. MiniFold uses alignments and structural templates at prediction time.

## 1. Deploy a Pod

1. Open [Runpod Pods](https://console.runpod.io/pods) and deploy one **on-demand GPU**. A low-cost GPU with 12 GB or more VRAM is a reasonable starting point for the bundled chains.
2. Select an official **Runpod PyTorch** template with Python 3.11 or newer, CUDA-enabled PyTorch 2.6 or newer, and JupyterLab. Leave the default volume disk mounted at `/workspace`. The bundled run only needs a few GB of free workspace.
3. Once the Pod is running, open **Connect → Jupyter Lab → Terminal**. Run the following blocks in that terminal.

## 2. Check out the code and verify CUDA

```bash
cd /workspace
git clone --branch feat/minifold-template-prediction --single-branch https://github.com/KerryLuo/minifold.git
cd /workspace/minifold
```

If the repo is already at `/workspace/minifold`, use this block instead:

```bash
cd /workspace/minifold
git fetch origin feat/minifold-template-prediction
git switch feat/minifold-template-prediction
git pull --ff-only origin feat/minifold-template-prediction
```

Confirm that Python can run code on the GPU before installing the project:

```bash
nvidia-smi
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda'))"
python -m pip install -e .
```

Expect a GPU name and `device='cuda:0'`. If the CUDA check fails, check the Pod's GPU allocation and PyTorch template. Skip the CPU-only PyTorch install in the main README when using a GPU.

## 3. Check one epoch

```bash
python -u train_runpod.py --smoke --run-dir runs/smoke
```

This trains on four chains, validates on two, then reloads the saved weights on CPU and writes a short test trace. Look for `Verified best.pt on CPU` and the ZIP path. Keep smoke outputs separate from your training run.

## 4. Train

```bash
python -u train_runpod.py --epochs 16 --run-dir runs/run1
```

The script uses one GPU and one variable-length chain per optimizer step. It prints both losses and the best epoch. The loss combines distance classification with signed volume error. It's different from RMSD in Å. A steadily falling training loss with a rising validation loss is a reason to use the earlier `best.pt`.

For a longer run, use this launch method **instead of** the foreground command. It keeps the process running if the terminal disconnects while the Pod stays on.

```bash
mkdir -p runs
nohup python -u train_runpod.py --epochs 16 --run-dir runs/run1 > runs/run1.log 2>&1 < /dev/null &
tail -f runs/run1.log
```

`Ctrl+C` exits `tail`. Before restarting, check for an active job with `pgrep -af train_runpod.py`. Never run two jobs in the same output directory.

## 5. Verify and download

After the final `Download:` message:

```bash
python -m zipfile -t runs/run1/minifold.zip
python -m minifold predict --target 1LZ1:A --no-templates --weights runs/run1/best.pt --output runs/run1/lysozyme.pdb
```

The second command checks a held-out chain using the new weights alone. It should write 130 Cα positions and print the accuracy metrics. Remove `--no-templates` to try the normal template-assisted pipeline.

In JupyterLab's file browser, open `minifold/runs/run1` under `/workspace`. Right-click **minifold.zip → Download**. Extract it on your computer before terminating the Pod. The ZIP contains:

| File | Purpose |
| --- | --- |
| `best.pt` | CPU-compatible weights from the epoch with the lowest validation loss. Use this for predictions. |
| `last.pt` | Latest completed epoch, optimizer, scheduler, random states, best checkpoint and loss history. Use this for resume. |
| `settings.json` | Model size, training settings, input fingerprint and split IDs. |
| `metrics.csv` | Training loss, validation loss and learning rate per epoch. |
| `check.pdb` | Synthetic trace from the automatic reload check. |

Checkpoints include training IDs and sequences for overlap checks. Keep them private if you use private data. The separate `lysozyme.pdb` is created after the archive. Download it separately if you want it.

With this branch checked out locally and the dependencies installed, extract the ZIP into `runs/downloaded/` and use:

```bash
python -m minifold predict --fasta data/example.fasta --weights runs/downloaded/best.pt --output runs/local.pdb
```

**Stop the GPU when you're finished.** The default volume under `/workspace` survives a stop and incurs storage charges. Terminating the Pod deletes that volume. An attached network volume persists independently. See [Runpod storage](https://docs.runpod.io/pods/storage/types) and [connection options](https://docs.runpod.io/pods/connect-to-a-pod).

## Resume after interruption

If necessary, reinstall with `python -m pip install -e .` after restarting the Pod. On a replacement Pod, restore the same code and dataset, and put the saved `last.pt` into `runs/run1/`. Use the same PyTorch version and device type.

```bash
cd /workspace/minifold
python -u train_runpod.py --epochs 16 --run-dir runs/run1 --resume
```

Repeat your original arguments with `--resume`. The script checks the settings and dataset and starts after the last completed epoch. The epoch count is the original total. If no epoch finished, start with a new directory. If training finished but ZIP creation failed, `--resume` rebuilds the ZIP.

## Other runs

- **CPU:** `python train_runpod.py --device cpu --epochs 16 --run-dir runs/local-training`
- **Larger model smoke test:** `python train_runpod.py --size medium --smoke --run-dir runs/medium-check`
- **Your own library:** `python train_runpod.py --size medium --library runs/library.json --epochs 30 --run-dir runs/medium1`

`tiny` has 55,803 parameters. `medium` has 1,719,003 and four attention blocks. Use the larger model for experiments with more data. It hasn't been benchmarked for accuracy on a large dataset. The script doesn't fetch a larger dataset automatically.

To build a library, make a manifest like [data/train.txt](data/train.txt), then run `python -m minifold fetch my-chains.txt runs/library.json`. Use curated, nonredundant chains of 4 to 512 residues. The script groups chains by PDB entry, holds out about 10% of entries and checks for near duplicates across the split. That pairwise check can be slow on big collections. Prepare data before renting the GPU where possible.
