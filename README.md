# MiniFold

MiniFold predicts the position of one alpha carbon (Cα) per amino acid in a single protein chain. You give it a sequence, and it writes a Cα trace you can open in a molecular viewer. The [trained model](weights/minifold.pt) has 55,803 parameters and runs on a CPU.

**Training on Runpod?** [Follow the setup, training, resume and download instructions](RUNPOD.md). The [training script](train_runpod.py) saves the best validation checkpoint and verifies that it works on a CPU.

The main question behind this project was how much a small model could learn from similar proteins. MiniFold searches for related sequences with known structures in the [Protein Data Bank (PDB)](https://www.rcsb.org/). It uses those structures as templates. The templates account for most of the improvement.

## Results

Both models trained on the same 60 chains. The table gives the mean over 20 held-out chains and three training seeds. With the default library, MiniFold reduced the aligned root mean square deviation (RMSD) by **64%**. It improved the average RMSD on 17 of the 20 chains.

| Method | Aligned Cα RMSD (Å) ↓ | Cα lDDT ↑ | Distance RMSD (Å) ↓ |
| --- | ---: | ---: | ---: |
| Original architecture, retrained | 13.87 | 0.103 | 16.43 |
| Original architecture, padding masked | 13.77 | 0.078 | 16.99 |
| New model, templates disabled | 14.10 | 0.309 | 7.48 |
| MiniFold, default library | **5.05** | **0.725** | **3.02** |
| MiniFold, expanded library (follow-up) | 2.23 | 0.855 | 1.61 |

**What happens without a template?** The default library had a match for 15 chains. MiniFold averaged 1.80 Å on those chains. Just copying the top template and interpolating gaps gave 1.85 Å. On the other five chains, MiniFold averaged 14.81 Å, slightly worse than the original model's 14.20 Å. Local distances improved, but the overall folds were still inaccurate.

For a follow-up, the RCSB search used the sequences of those five misses to find [15 more templates](data/extra.txt). With the same trained weights, RMSD on those five fell to 3.53 Å. This was a targeted expansion after seeing which chains had no match. All 20 now have templates. These results describe a small, hand-picked panel with related proteins, so they don't estimate accuracy on new protein families.

| Pin1, default library | Pin1, expanded library |
| --- | --- |
| ![Pin1 predicted from sequence](results/pin1.png) | ![Pin1 predicted with three additional templates](results/pin1-templates.png) |

The local distance difference test (lDDT) measures how well nearby Cα distances agree, on a scale from 0 to 1. Distance RMSD uses all pairs. Aligned RMSD measures the displacement per Cα after rotation and translation, without allowing a reflection. All three metrics use only positions with experimental coordinates.

The old README reported 26.30 Å. That calculation averaged errors per coordinate before alignment and used a different dataset. The baseline here is a PyTorch port of the original architecture, trained for 200 epochs with the original padded coordinate loss and missing experimental sites masked. A second control excludes padding from both attention and loss. MiniFold trained for 16 epochs.

The benchmark and `predict --target` reject shared PDB entries, identical sequences and alignments with at least 90% identity and 60% sequence coverage. The summaries keep the same 15 `base_hit` and five `base_miss` chains in both experiments. This lets you compare those groups directly after adding templates.

[Default scores](results/scores.csv) · [Default means](results/summary.json) · [Expanded scores](results/expanded/scores.csv) · [Expanded means](results/expanded/summary.json)

## What can we learn from relatives without a solved structure?

AlphaFold2 uses both structural templates and multiple sequence alignments (MSAs). A template tells us where residues sit in a related protein. An MSA lines up amino acids across many related sequences. When two positions change together across a family, they may be close in 3D.

MiniFold now uses a smaller version of this idea. It estimates which residue pairs change together, then encourages those pairs to sit within 8 Å of each other. A mapped template distance takes priority. This step uses the same trained weights as the original experiment.

| Experiment | Aligned Cα RMSD (Å) ↓ | Cα lDDT ↑ | Distance RMSD (Å) ↓ |
| --- | ---: | ---: | ---: |
| No templates | 14.10 | 0.309 | 7.48 |
| No templates, shuffled contacts | 13.49 | 0.334 | 8.31 |
| No templates, MSA contacts | 13.01 | 0.344 | 7.61 |
| Default library | 5.05 | 0.725 | 3.02 |
| Default library and MSA contacts | **4.83** | **0.734** | 3.07 |

Without templates, the MSA reduced mean aligned RMSD for 18 of the 20 chains. One was unchanged and one got worse. Distance RMSD increased slightly. On the five chains without a match in the default library, aligned RMSD went from 14.81 to 13.90 Å. The global folds still have large errors.

Shuffling keeps the same contact weights and sequence separations but changes which residues get paired. Of the proposed pairs with observed coordinates, 19.2% were actually within 8 Å, compared with 3.4% after shuffling. Since shuffling also improved aligned RMSD, some of the gain appears to come from making the trace more compact.

This comparison used [known Pfam families](data/families.txt), [saved alignments](data/msa) and the same three training seeds. It doesn't measure how often automatic family lookup finds the right family. [Scores by chain](results/msa/scores.csv) · [Means](results/msa/summary.json)

## Try it

Use Python 3.11 or newer. Run these commands from the repository root in a virtual environment. The first install selects CPU-only PyTorch on Linux or Windows. On macOS, skip that line.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,plot]"
python -m minifold predict --target 1LZ1:A --plot runs/lysozyme.png
```

This runs offline. It predicts human lysozyme, saves `runs/prediction.pdb`, and compares the prediction with the experimental structure. The best local match is hen egg-white lysozyme. About 60% of the aligned residues match.

<img src="results/lysozyme.png" alt="Predicted human lysozyme trace in blue aligned to the experimental trace in orange" width="490">

For your own sequence, supply a single FASTA record or use `--sequence`. MiniFold accepts 4 to 512 residues, with `X` for an unknown residue. The training chains were 20 to 247 residues long. The optional online search requires at least 25 residues.

```bash
python -m minifold predict --fasta data/example.fasta --output runs/example.pdb
python -m minifold predict --fasta data/example.fasta --rcsb --find-family --output runs/online.pdb
python -m minifold predict --target 1PIN:A --extra-templates data/extra.json
```

**Both `--rcsb` and `--find-family` send your sequence to RCSB.** Leave them off for private sequences. `--rcsb` adds up to eight structural candidates. `--find-family` looks at the Pfam annotations for the four highest ranked sequence clusters. If there's a unique winner, MiniFold retrieves up to 2,000 UniProtKB sequences from that family. Family lookup can be ambiguous, particularly for proteins with several domains. Results can change as the databases grow.

You can also specify a family yourself, supply a local FASTA file of relatives using `--homologs`, or reuse a query-first A3M file using `--msa`. `--pfam` sends only the family accession to UniProtKB. `--msa` and `--homologs` work offline. The local caches are `.cache/rcsb/` and `.cache/uniprot/`.

```bash
python -m minifold predict --target 1C44:A --msa data/msa/1C44_A.a3m.gz
python -m minifold predict --fasta data/example.fasta --pfam PF00062 --save-msa runs/lysozyme.a3m.gz
```

## What changed

The [original model](https://github.com/KerryLuo/minifold/blob/ac5a37e/protein_structure_prediction_molgen_research_project_kerry.py) gave every occurrence of the same amino acid the same input. Since its attention layer had no position information, two alanines in the same sequence received the same predicted coordinates. The original script could also join unrelated chains and shift the labels after a missing residue.

1. **Match each residue to its coordinates.** [The parser](minifold/data.py) reads the canonical sequence and Cα positions from the same PDBx/mmCIF file. It selects one `label_asym_id`, model 1 and the highest occupancy Cα at each `label_seq_id`. Unresolved residues keep their place in the sequence. Training and scoring skip their missing labels.
2. **Learn distances and handedness.** [The network](minifold/model.py) uses local sequence windows, attention and sequence separation. Each residue pair also receives information about its relationships to other residues. A second pass feeds the first set of distance probabilities back into the network. Since mirror images have the same distances, another output predicts the signed volume formed by four consecutive Cα atoms.
3. **Find templates.** [The search](minifold/templates.py) aligns sequences with BLOSUM62 and affine gap penalties. It rejects exact sequences, requires 25% to 95% identity and at least 60% coordinate coverage, and filters weak alignments by score. When whole-chain matching fails, it checks for a matching region inside a longer chain using stricter thresholds. Up to three templates contribute distances.
4. **Estimate contacts.** The [optional MSA step](minifold/msa.py) removes insertions relative to the query, filters out poorly covered sequences, and keeps up to 512 distinct relatives. Closely related sequences receive less weight. With an effective depth of at least 12, MiniFold uses regularized inverse covariance and average product correction to identify possible contacts at least eight positions apart.
5. **Fit a trace.** [The coordinate optimizer](minifold/predict.py) starts with the best template or, if none qualifies, a 3D embedding of the predicted distances. It adjusts the coordinates to fit the distance estimates while favoring realistic Cα spacing, bond angles and handedness. It also penalizes clashes.

These ideas come from [AlphaFold2](https://doi.org/10.1038/s41586-021-03819-2). MiniFold uses statistical contacts in place of the full learned Evoformer. It doesn't predict side chains, protein complexes or calibrated confidence scores.

## Reproduce the experiments

```bash
python -m pytest -q
python -m minifold benchmark
python -m minifold benchmark --extra-templates data/extra.json --output runs/expanded
python -m minifold.compare_msa --weights runs/benchmark/minifold-7.pt runs/benchmark/minifold-17.pt runs/benchmark/minifold-27.pt
```

The benchmark trains both architectures from scratch for seeds 7, 17 and 27. It writes per-chain scores, a summary and trained MiniFold weights. Checkpoints include the training chain IDs and sequences for overlap checks. Use `--seeds 7` for a single run. Small numerical differences across CPUs and PyTorch versions can change the coordinate optimization, especially without templates.

To train MiniFold alone and use the resulting checkpoint:

```bash
python -m minifold train --output runs/model.pt
python -m minifold predict --target 1LZ1:A --weights runs/model.pt
```

To build your own local library, put whitespace-separated `PDB:label_asym_id` identifiers in a text file like [data/train.txt](data/train.txt). `fetch` downloads the mmCIF files from RCSB and extracts the traces. `--library` replaces the default training or search set. `--extra-templates` adds candidates only at prediction time.

```bash
python -m minifold fetch data/train.txt runs/library.json
python -m minifold predict --fasta data/example.fasta --library runs/library.json
```

The [training](data/train.txt), [test](data/test.txt) and [additional template](data/extra.txt) manifests identify the source entries for the bundled snapshots. Structural data come from the [wwPDB archive](https://www.wwpdb.org/about/usage-policies), distributed under CC0. Use the bundled JSON files to reproduce the measurements, since archived entries can be revised.
