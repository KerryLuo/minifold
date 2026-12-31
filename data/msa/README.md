# Sequence alignments

These files contain amino acid sequences only. The first row is the query sequence from the [PDB snapshot](../test.json). The other rows are adapted from [UniProtKB](https://www.uniprot.org/) by the UniProt Consortium, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The FASTA headers retain each source accession. MiniFold aligned these sequences to the query, removed insertions and duplicate rows, filtered by coverage, and sampled up to 512 relatives.

[families.txt](../families.txt) maps PDB chain IDs to Pfam accessions. These are known family assignments from RCSB polymer entity annotations, with PF02081 for 1WAP:A from the [UniProtKB MtrB entry](https://www.uniprot.org/uniprotkb/P19466/entry). The family assignments are supplied to this experiment. MiniFold doesn't infer them.

`python -m minifold.compare_msa` uses these snapshots offline. `--refresh` replaces the snapshots using cached family sequences in `.cache/uniprot/` or new UniProtKB downloads. Database changes may affect the sample.
