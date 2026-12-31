import io
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import gemmi
import numpy as np
import pytest

from minifold import data
from minifold.data import discover, fetch, load, parse_chain, save
from minifold.templates import search


def test_parse_chain_preserves_sequence_gaps_and_selects_one_conformer(tmp_path):
    block = gemmi.cif.read_string("""data_TEST
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 1
_entity_poly.entity_id 1
_entity_poly.type 'polypeptide(L)'
_entity_poly.pdbx_seq_one_letter_code_can
;AGC
DT
;
loop_
_atom_site.label_asym_id
_atom_site.pdbx_PDB_model_num
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.label_seq_id
_atom_site.occupancy
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
A 1 CA C 1 0.4 0 0 0
A 1 CA C 1 0.6 1 2 3
B 1 CA C 1 1.0 9 9 9
A 2 CA C 2 1.0 9 9 9
A 1 CA CA 2 1.0 9 9 9
A 1 CB C 2 1.0 9 9 9
A 1 CA C 3 1.0 3 4 5
A 1 CA C 4 1.0 4 5 6
A 1 CA C 5 1.0 5 6 7
""").sole_block()
    c = parse_chain(block, "A")
    assert c.sequence == "AGCDT"
    assert c.observed.tolist() == [True, False, True, True, True]
    np.testing.assert_equal(c.coords[0], [1, 2, 3])
    np.testing.assert_equal(c.coords[2], [3, 4, 5])
    path = tmp_path / "example.json"
    save([c], path)
    np.testing.assert_equal(load(path)[0].coords, c.coords)


def test_bad_id_rejected_before_fetch():
    with pytest.raises(ValueError):
        fetch("../:B")
    with pytest.raises(ValueError):
        discover("ACD")


def test_discovery_queries_clusters_and_excludes_target(monkeypatch):
    seq = "A" * 50

    def response(url, timeout):
        query = json.loads(parse_qs(urlparse(url).query)["json"][0])
        assert query["query"]["parameters"]["value"] == seq
        assert query["request_options"]["group_by"]["similarity_cutoff"] == 90
        payload = {"result_set": [{"identifier": "1ABC_1"}, {"identifier": "2ABC_2"}]}
        stream = io.BytesIO(json.dumps(payload).encode())
        stream.status = 200
        return stream

    def entry(code):
        assert code == "2ABC"
        return gemmi.cif.read_string(
            "data_2ABC\nloop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\nB 2\n"
        ).sole_block()

    monkeypatch.setattr(data, "urlopen", response)
    monkeypatch.setattr(data, "_entry", entry)
    monkeypatch.setattr(data, "parse_chain", lambda block, label: label)
    assert discover(seq, exclude="1ABC") == ["B"]


def test_discovery_no_results(monkeypatch):
    stream = io.BytesIO()
    stream.status = 204
    monkeypatch.setattr(data, "urlopen", lambda url, timeout: stream)
    assert discover("A" * 40) == []


@pytest.mark.parametrize(
    "accessions,expected",
    [
        (["PF00042", "PF00042", "PF00062"], "PF00042"),
        (["PF00042", "PF00062"], None),
        ([], None),
    ],
)
def test_family_lookup_requires_clear_vote(accessions, expected, monkeypatch):
    ids = [f"1ABC_{i}" for i in range(len(accessions))]
    monkeypatch.setattr(data, "_related_entities", lambda sequence: ids)

    def response(url, timeout):
        accession = accessions[int(url.split("/")[-1])]
        annotation = {"type": "Pfam", "annotation_id": accession}
        return io.BytesIO(json.dumps({"rcsb_polymer_entity_annotation": [annotation]}).encode())

    monkeypatch.setattr(data, "urlopen", response)
    assert data.find_family("A" * 45) == expected


def test_frozen_panel():
    train, test = [load(Path(f"data/{key}.json")) for key in ("train", "test")]
    for chains, key in [(train, "train"), (test, "test")]:
        assert [c.name for c in chains] == Path(f"data/{key}.txt").read_text().split()
    assert len({c.sequence for c in train + test}) == 80
    assert {c.name[:4] for c in train}.isdisjoint(c.name[:4] for c in test)
    assert sum(bool(search(c.sequence, train)) for c in test) == 15
    for c in test:
        assert not search(c.sequence, train, min_identity=0.9, max_identity=1, min_score=-100)


def test_additional_templates_cover_original_misses():
    from minifold.benchmark import check_split

    train, test, extra = [load(Path(f"data/{key}.json")) for key in ("train", "test", "extra")]
    assert [c.name for c in extra] == Path("data/extra.txt").read_text().split()
    check_split(train + extra, test)
    for c in test:
        original = search(c.sequence, train)
        if not original:
            assert search(c.sequence, extra)
