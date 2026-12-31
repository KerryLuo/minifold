"""RCSB mmCIF to single-chain Cα traces, indexed by polymer sequence position."""

import gzip
import json
import re
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import gemmi
import numpy as np

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


@dataclass
class Chain:
    name: str
    sequence: str
    coords: np.ndarray

    @property
    def observed(self) -> np.ndarray:
        return np.isfinite(self.coords).all(axis=1)


def parse_chain(block: gemmi.cif.Block, label: str) -> Chain:
    """Select one label_asym_id, model 1, highest occupancy Cα per label_seq_id."""
    entity = {a: b for a, b in block.find("_struct_asym.", ["id", "entity_id"])}[label]
    polymers = block.find("_entity_poly.", ["entity_id", "type", "pdbx_seq_one_letter_code_can"])
    sequences = {
        row[0]: "".join(row.str(2).split()).upper()
        for row in polymers
        if row.str(1) == "polypeptide(L)"
    }
    seq = "".join(a if a in ALPHABET else "X" for a in sequences[entity])
    coords = np.full((len(seq), 3), np.nan)
    occ = np.zeros(len(seq))
    fields = [
        "label_asym_id",
        "pdbx_PDB_model_num",
        "label_atom_id",
        "type_symbol",
        "label_seq_id",
        "occupancy",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    ]
    for row in block.find("_atom_site.", fields):
        if row[0] != label or row[1] != "1" or row[2] != "CA" or row[3] != "C":
            continue
        i = int(row[4]) - 1
        if not 0 <= i < len(seq):
            raise ValueError(f"Invalid sequence index {i + 1} for {block.name}:{label}")
        if float(row[5]) > occ[i]:
            coords[i] = [float(row[j]) for j in (6, 7, 8)]
            occ[i] = float(row[5])
    if np.count_nonzero(occ) < 4:
        raise ValueError(f"Too few resolved Cα atoms in {block.name}:{label}")
    return Chain(f"{block.name.upper()}:{label}", seq, coords)


def _entry(code: str, cache: Path = Path(".cache/rcsb")) -> gemmi.cif.Block:
    if not re.fullmatch(r"[0-9A-Za-z]{4}", code):
        raise ValueError(f"Invalid PDB ID: {code!r}")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{code.upper()}.cif.gz"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(f"https://files.rcsb.org/download/{path.name}", timeout=30) as response:
            raw = response.read(10_000_001)
            if len(raw) > 10_000_000:
                raise ValueError(f"{code} exceeds the 10 MB compressed file limit")
    block = gemmi.cif.read_string(gzip.decompress(raw)).sole_block()
    if block.name.upper() != code.upper():
        raise ValueError(f"Unexpected RCSB response for {code}")
    if not path.exists():
        path.write_bytes(raw)
    return block


def fetch(name: str, cache: Path = Path(".cache/rcsb")) -> Chain:
    if not re.fullmatch(r"[0-9A-Za-z]{4}:[0-9A-Za-z]+", name):
        raise ValueError(f"Expected PDB:label_asym_id, received {name!r}")
    code, label = name.split(":")
    return parse_chain(_entry(code, cache), label)


@lru_cache(maxsize=1)
def _related_entities(sequence: str) -> tuple[str, ...]:
    """RCSB sequence search shared by the optional family and structure lookups."""
    if not 25 <= len(sequence) <= 512 or set(sequence) - set(ALPHABET):
        raise ValueError("RCSB search expects 25 to 512 residues (standard letters or X)")
    query = {
        "query": {
            "type": "terminal",
            "service": "sequence",
            "parameters": {
                "evalue_cutoff": 0.001,
                "identity_cutoff": 0.3,
                "sequence_type": "protein",
                "value": sequence,
            },
        },
        "return_type": "polymer_entity",
        "request_options": {
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 90},
            "group_by_return_type": "representatives",
            "paginate": {"start": 0, "rows": 8},
        },
    }
    params = urlencode({"json": json.dumps(query, separators=(",", ":"))})
    with urlopen(f"https://search.rcsb.org/rcsbsearch/v2/query?{params}", timeout=30) as response:
        if response.status == 204:
            return ()
        return tuple(result["identifier"] for result in json.load(response)["result_set"])


def find_family(sequence: str) -> str | None:
    """Vote over Pfam annotations for the four highest ranked sequence clusters."""
    votes = Counter()
    for identifier in _related_entities(sequence)[:4]:
        code, entity = identifier.split("_")
        url = f"https://data.rcsb.org/rest/v1/core/polymer_entity/{code}/{entity}"
        with urlopen(url, timeout=30) as response:
            annotations = json.load(response).get("rcsb_polymer_entity_annotation", [])
        families = {a["annotation_id"] for a in annotations if a["type"] == "Pfam"}
        votes.update(sorted(families))
    ranked = votes.most_common(2)
    if not ranked or (len(ranked) == 2 and ranked[0][1] == ranked[1][1]):
        return None
    return ranked[0][0]


def discover(sequence: str, exclude: str = "") -> list[Chain]:
    """Opt-in RCSB search. Download representatives of up to eight sequence clusters."""
    chains = []
    for identifier in _related_entities(sequence):
        code, entity = identifier.split("_")
        if code.upper() == exclude.upper():
            continue
        try:
            block = _entry(code)
            for label, eid in block.find("_struct_asym.", ["id", "entity_id"]):
                if eid == entity:
                    chains.append(parse_chain(block, label))
                    break
        except (KeyError, ValueError, RuntimeError, OSError) as error:
            warnings.warn(f"Skipping {code}: {error}", stacklevel=2)
    return chains


def save(chains: list[Chain], path: Path) -> None:
    """Store a portable snapshot; unresolved residues are JSON nulls."""
    records = [
        {
            "name": c.name,
            "sequence": c.sequence,
            "coords": [p.tolist() if valid else None for p, valid in zip(c.coords, c.observed)],
        }
        for c in chains
    ]
    path.write_text(json.dumps(records, allow_nan=False, separators=(",", ":")) + "\n")


def load(path: Path) -> list[Chain]:
    chains = []
    for item in json.loads(path.read_text()):
        coords = np.array([p if p is not None else [np.nan] * 3 for p in item["coords"]], float)
        c = Chain(item["name"], item["sequence"], coords)
        if coords.shape != (len(c.sequence), 3) or c.observed.sum() < 4:
            raise ValueError(f"Invalid trace: {c.name}")
        chains.append(c)
    if not chains:
        raise ValueError(f"No chains in {path}")
    return chains


def download(manifest: Path, path: Path) -> None:
    names = []
    for item in manifest.read_text().split():
        code, label = item.split(":")
        names.append(f"{code.upper()}:{label}")
    if not names:
        raise ValueError("Empty manifest")
    # A single task per entry avoids racing to write a shared cache file.
    entries = {}
    for name in names:
        entries.setdefault(name.split(":")[0].upper(), []).append(name)
    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = pool.map(lambda group: [fetch(n) for n in group], entries.values())
        chains = {c.name: c for group in groups for c in group}
    save([chains[name] for name in names], path)
