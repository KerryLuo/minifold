import io
from pathlib import Path

import numpy as np
import pytest
import torch

from minifold import msa
from minifold.compare_msa import shuffled
from minifold.data import ALPHABET
from minifold.model import MiniFold
from minifold.predict import predict

QUERY = ALPHABET[:20] * 2


def test_projection_dedup_and_a3m_roundtrip(tmp_path):
    path = tmp_path / "family.fa"
    relative = QUERY[:10] + "KKK" + QUERY[10:30] + "V" + QUERY[31:]
    path.write_text(f">self\n{QUERY}\n>one\n{relative}\n>duplicate\n{relative}\n>short\nADC\n")
    aligned = msa.build_alignment(QUERY, path)
    assert aligned.rows == [("one", QUERY[:30] + "V" + QUERY[31:])]
    snapshot = tmp_path / "test.a3m.gz"
    aligned.save(snapshot)
    assert msa.build_alignment(QUERY, snapshot, aligned=True) == aligned
    assert not msa.evidence(aligned).contacts.any()


def test_a3m_preserves_deletions_and_strips_insertions(tmp_path):
    path = tmp_path / "query.a3m"
    path.write_text(f">query\n{QUERY}\n>variant\nA-gtk.{QUERY[2:]}\n")
    aligned = msa.build_alignment(QUERY, path, aligned=True)
    assert aligned.rows == [("variant", "A-" + QUERY[2:])]
    with pytest.raises(ValueError, match="exact ungapped"):
        msa.build_alignment(QUERY[::-1], path, aligned=True)
    path.write_text(f">query\n{QUERY}\n>variant\nAAAA\n")
    with pytest.raises(ValueError, match="invalid A3M"):
        msa.build_alignment(QUERY, path, aligned=True)


def test_inverse_covariance_detects_shared_variation_and_masks_gaps():
    rng = np.random.default_rng(6)
    letters = rng.choice(list(ALPHABET[:20]), size=(300, len(QUERY)))
    letters[:, 35] = letters[:, 2]
    letters[:, 15] = "-"
    profile = msa.evidence(
        msa.Alignment(QUERY, [(str(i), "".join(r)) for i, r in enumerate(letters)])
    )
    assert profile.effective_depth > 200
    assert profile.contacts[2, 35] > 0.9
    assert not profile.contacts[15].any()
    assert not profile.contacts.diagonal().any()
    assert torch.equal(profile.contacts, profile.contacts.T)


def test_shallow_alignment_falls_back_exactly():
    torch.set_num_threads(1)
    model = MiniFold()
    shallow = msa.evidence(msa.Alignment(QUERY, []))
    xyz, _ = predict(model, QUERY, [])
    augmented, _ = predict(model, QUERY, [], msa=shallow)
    np.testing.assert_array_equal(augmented, xyz)
    with pytest.raises(ValueError, match="MSA query"):
        predict(model, QUERY[::-1], [], msa=shallow)


def test_family_fetch_reuses_cache_and_checks_accession(tmp_path, monkeypatch):
    calls = []

    def page(url, timeout):
        calls.append(url)
        data = io.BytesIO(f">id{len(calls)}\n{QUERY}\n".encode())
        data.headers = (
            {"Link": '<https://rest.uniprot.org/next>; rel="next"'} if len(calls) == 1 else {}
        )
        return data

    monkeypatch.setattr(msa, "urlopen", page)
    path = msa.family_sequences("PF00062", tmp_path)
    assert msa.family_sequences("PF00062", tmp_path) == path
    assert len(calls) == 2 and len(list(msa.records(path))) == 2
    with pytest.raises(ValueError):
        msa.family_sequences("../test", tmp_path)


def test_frozen_example_supplies_contacts():
    query = next(msa.records(Path("data/example.fasta")))[1]
    family = msa.build_alignment(query, Path("data/msa/1LZ1_A.a3m.gz"), aligned=True)
    profile = msa.evidence(family)
    assert profile.contacts.any()
    control = shuffled(profile, 2)
    assert not torch.equal(control.contacts, profile.contacts)
    for i in range(len(query)):
        torch.testing.assert_close(
            control.contacts.diagonal(i).sort().values, profile.contacts.diagonal(i).sort().values
        )
