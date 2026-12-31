"""Sequence-only template search for C-alpha trace prediction."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

from .data import Chain


@dataclass
class Hit:
    """A template hit mapped onto the query sequence."""

    name: str
    identity: float
    coverage: float
    coords: np.ndarray
    score: float = 0.0


@lru_cache(maxsize=2)
def _alignment_resources(mode="global") -> tuple[PairwiseAligner, str]:
    matrix = substitution_matrices.load("BLOSUM62")
    aligner = PairwiseAligner()
    aligner.substitution_matrix = matrix
    aligner.open_gap_score = -11.0
    aligner.extend_gap_score = -1.0
    aligner.mode = mode
    return aligner, "".join(matrix.alphabet)


def _prepare(sequence: str, alphabet: str) -> tuple[str, str]:
    """Return uppercase sequence and BLOSUM-safe version."""
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string")
    upper = sequence.upper()
    safe = "".join(char if char in alphabet else "X" for char in upper)
    return upper, safe


def overlaps(name: str, sequence: str, target: Chain) -> bool:
    """Check sequence overlap without using either chain's experimental coordinates."""
    if name.split(":")[0].upper() == target.name.split(":")[0].upper():
        return True
    if sequence.upper() == target.sequence.upper():
        return True
    for mode in ("global", "local"):
        aligner, alphabet = _alignment_resources(mode)
        query, q = _prepare(target.sequence, alphabet)
        template, t = _prepare(sequence, alphabet)
        alignment = next(iter(aligner.align(q, t)), None)
        if alignment is None:
            continue
        qi, ti = alignment.indices
        paired = (qi >= 0) & (ti >= 0)
        if paired.sum() < 0.6 * len(query):
            continue
        matches = sum(query[i] == template[j] for i, j in zip(qi[paired], ti[paired]))
        if matches >= 0.9 * paired.sum():
            return True
    return False


def search(
    sequence: str,
    library: list[Chain],
    *,
    top_k: int = 3,
    max_identity: float = 0.95,
    min_identity: float = 0.25,
    min_coverage: float = 0.6,
    min_score: float = 0.5,
    local_fallback: bool = True,
) -> list[Hit]:
    """Try whole-chain matches first, then look inside longer proteins.

    Identity is the fraction of aligned pairs of non-gap residues that match.
    Coverage is the fraction of query residues aligned to a finite template
    C-alpha coordinate.  Exact sequence matches and hits above max_identity
    are rejected, and duplicate template sequences are only considered once.
    Require a positive BLOSUM score per query residue to avoid spurious
    identities from heavily gapped alignments against unrelated chains.
    """
    if top_k <= 0 or not sequence:
        return []

    for mode in ("global", "local") if local_fallback else ("global",):
        hits = _rank(sequence, library, mode, max_identity, min_identity, min_coverage, min_score)
        if hits:
            return hits[:top_k]
    return []


def _rank(sequence, library, mode, max_identity, min_identity, min_coverage, min_score):
    aligner, alphabet = _alignment_resources(mode)
    query, query_safe = _prepare(sequence, alphabet)
    query_len = len(query)
    hits: list[Hit] = []
    seen_sequences: set[str] = set()

    for chain in library:
        template, template_safe = _prepare(chain.sequence, alphabet)
        if template in seen_sequences:
            continue
        seen_sequences.add(template)

        if template == query:
            continue
        if not template:
            continue

        template_coords = np.asarray(chain.coords, dtype=float)
        if template_coords.shape != (len(template), 3):
            raise ValueError(
                f"template {chain.name!r} coords have shape "
                f"{template_coords.shape}, expected {(len(template), 3)}"
            )

        alignment = next(iter(aligner.align(query_safe, template_safe)), None)
        if alignment is None:
            continue
        score = alignment.score / query_len
        if score < min_score:
            continue
        coords_out = np.full((query_len, 3), np.nan, dtype=float)
        finite_template = np.all(np.isfinite(template_coords), axis=1)

        qi, ti = alignment.indices
        paired = (qi >= 0) & (ti >= 0)
        qi, ti = qi[paired], ti[paired]
        if not len(qi):
            continue
        mapped = finite_template[ti]
        coords_out[qi[mapped]] = template_coords[ti[mapped]]
        identity = sum(query[i] == template[j] for i, j in zip(qi, ti)) / len(qi)
        coverage = mapped.sum() / query_len
        # Local alignments are easier to obtain by chance. Require a substantial
        # high-scoring region and never rescue a rejected near-duplicate.
        if mode == "local" and (
            alignment.score < max(50, len(qi))
            or len(qi) < 24
            or identity < 0.30
            or identity >= 0.90
        ):
            continue
        if identity > max_identity or identity < min_identity:
            continue
        if coverage < min_coverage:
            continue

        hits.append(
            Hit(
                name=chain.name,
                identity=float(identity),
                coverage=float(coverage),
                coords=coords_out,
                score=score,
            )
        )

    hits.sort(
        key=lambda hit: (
            -(hit.score * hit.coverage),
            -hit.identity,
            -hit.coverage,
            hit.name,
        )
    )
    return hits
