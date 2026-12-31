"""Query-centered alignments of homologous sequences. No coordinates are used."""

import gzip
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import torch
from Bio import SeqIO

from .data import ALPHABET
from .templates import _alignment_resources


def family_sequences(family: str, cache: Path = Path(".cache/uniprot")) -> Path:
    """Retrieve up to 2,000 UniProtKB records by Pfam ID, without sending a query sequence."""
    if not re.fullmatch(r"PF[0-9]{5}", family):
        raise ValueError("Expected a Pfam accession such as PF00062")
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / f"{family}.fasta.gz"
    if path.exists():
        return path
    query = f"xref:pfam-{family} AND length:[25 TO 512] AND fragment:false"
    options = urlencode({"query": query, "format": "fasta", "size": 500})
    url = f"https://rest.uniprot.org/uniprotkb/search?{options}"
    pages = []
    for _ in range(4):
        with urlopen(url, timeout=40) as response:
            pages.append(response.read())
            link = re.search(
                r'<(https://rest\.uniprot\.org/[^>]+)>; rel="next"',
                response.headers.get("Link", ""),
            )
            if not link:
                break
            url = link[1]
    if not pages[0].startswith(b">"):
        raise ValueError(f"No matching UniProtKB sequences for {family}")
    path.write_bytes(gzip.compress(b"\n".join(pages), mtime=0))
    return path


def records(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for record in SeqIO.parse(f, "fasta"):
            yield record.id, str(record.seq)


@dataclass
class Alignment:
    query: str
    rows: list[tuple[str, str]]

    def save(self, path: Path):
        """Write aligned query positions as FASTA, with homolog insertions removed."""
        path.parent.mkdir(parents=True, exist_ok=True)
        text = f">query\n{self.query}\n" + "".join(f">{name}\n{row}\n" for name, row in self.rows)
        if path.suffix == ".gz":
            path.write_bytes(gzip.compress(text.encode(), mtime=0))
        else:
            path.write_text(text)


def build_alignment(query: str, path: Path, *, aligned: bool = False) -> Alignment:
    """Project raw FASTA homologs or a query-first A3M onto ungapped query columns."""
    if not 4 <= len(query) <= 512 or set(query) - set(ALPHABET):
        raise ValueError("Expected 4 to 512 amino acids (standard letters or X)")
    source = records(path)
    if aligned:
        first = next(source, ("", ""))[1]
        if first != query:
            raise ValueError("First A3M row must be the exact ungapped query sequence")
    aligner, _ = _alignment_resources("local")
    seen = {query}
    rows = []
    for name, sequence in source:
        if aligned:
            sequence = re.sub(r"[a-z.]", "", sequence)
            if len(sequence) != len(query) or set(sequence) - set(ALPHABET + "-"):
                raise ValueError(f"{name}: invalid A3M row for {len(query)} query positions")
            row = sequence
        else:
            sequence = sequence.upper()
            if not sequence or len(sequence) > 4096 or set(sequence) - set(ALPHABET):
                continue
            alignment = next(iter(aligner.align(query, sequence)), None)
            if alignment is None or alignment.score < max(20, 0.45 * len(query)):
                continue
            qi, ti = alignment.indices
            valid = (qi >= 0) & (ti >= 0)
            letters = ["-"] * len(query)
            for i, j in zip(qi[valid], ti[valid]):
                letters[i] = sequence[j]
            row = "".join(letters)
        if row in seen or sum(a not in "-X" for a in row) < 0.6 * len(query):
            continue
        seen.add(row)
        rows.append((name, row))
    if len(rows) > 512:
        indices = np.random.default_rng(0).choice(len(rows), 512, replace=False)
        rows = [rows[i] for i in sorted(indices)]
    return Alignment(query, rows)


@dataclass
class Evidence:
    query: str
    depth: int
    effective_depth: float
    contacts: torch.Tensor


def evidence(msa: Alignment) -> Evidence:
    """Estimate coevolution from regularized inverse covariance and average product correction."""
    length = len(msa.query)
    seqs = [msa.query, *(s for _, s in msa.rows)]
    tokens = torch.tensor([[ALPHABET.index(a) if a != "-" else 20 for a in s] for s in seqs])
    # Reduce the contribution of densely sampled relatives at >=80% identity.
    observed = (tokens < 20).float()
    overlap = observed @ observed.T
    equal = length - torch.cdist(tokens.float(), tokens.float(), p=0)
    equal -= (1 - observed) @ (1 - observed).T
    neighbors = (equal >= 0.8 * overlap) & (overlap >= 0.5 * length)
    weights = 1.0 / neighbors.sum(1).clamp_min(1)
    depth = weights.sum().item()
    result = Evidence(msa.query, len(seqs), depth, torch.zeros(length, length))
    if depth < 12:
        return result

    counts = weights @ observed
    valid = counts >= 0.7 * depth
    x = torch.nn.functional.one_hot(tokens, 21)[:, :, :20].float()
    mean = (weights[:, None, None] * x).sum(0) / counts[:, None].clamp_min(1)
    # Missing residues have zero centered contribution, not an extra amino acid.
    centered = (x - mean) * observed[:, :, None] * valid[None, :, None]
    x = (centered * (weights / depth).sqrt()[:, None, None]).flatten(1)
    # Woodbury identity: factor the small sequence-by-sequence matrix. The
    # off-diagonal precision blocks are proportional to Y.T @ Y.
    gram = x @ x.T
    gram.diagonal().add_(0.1)
    y = torch.linalg.solve_triangular(torch.linalg.cholesky(gram), x, upper=False)
    coupling = torch.empty(length, length)
    for i in range(0, length, 32):
        block = y[:, 20 * i : 20 * (i + 32)].T @ y
        coupling[i : i + 32] = block.reshape(-1, 20, length, 20).square().sum((1, 3)).sqrt()
    coupling.fill_diagonal_(0)
    totals = coupling.sum(0)
    corrected = coupling - torch.outer(totals, totals) / totals.sum().clamp_min(1e-8)
    idx = torch.arange(length)
    eligible = valid[:, None] & valid[None, :] & (idx[None, :] - idx[:, None] >= 8)
    scores = corrected[eligible]
    if scores.numel() < 2 or scores.std() < 1e-7:
        return result
    z = (corrected - scores.mean()) / scores.std()
    # A soft upper bound only for exceptional, nonlocal couplings.
    confidence = ((z - 2.5) / 3).clamp(0, 1) * eligible * min(1.0, depth / length)
    result.contacts = confidence + confidence.T
    return result
