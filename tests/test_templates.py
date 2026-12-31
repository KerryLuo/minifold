import inspect

import numpy as np
import pytest

from minifold.data import Chain
from minifold.templates import Hit, overlaps, search

QUERY = "ACDEFGHIKLMNPQRSTVWY"


def coords_for(length, offset=0.0):
    return np.arange(3 * length, dtype=float).reshape(length, 3) + offset


def mutate(sequence, changes):
    chars = list(sequence)
    for index, residue in changes.items():
        chars[index] = residue
    return "".join(chars)


def test_exact_match_is_rejected_even_at_max_identity_one():
    chain = Chain("exact", QUERY, coords_for(len(QUERY)))
    assert search(QUERY, [chain]) == []
    assert search(QUERY.lower(), [chain], max_identity=1.0) == []


def test_basic_hit_identity_coverage_and_coordinate_mapping():
    template = mutate(QUERY, {19: "A"})
    coords = coords_for(len(QUERY))
    hits = search(QUERY, [Chain("one_mismatch", template, coords)])

    assert len(hits) == 1
    hit = hits[0]
    assert isinstance(hit, Hit)
    assert hit.name == "one_mismatch"
    assert hit.identity == pytest.approx(19 / 20)
    assert hit.coverage == pytest.approx(1.0)
    np.testing.assert_allclose(hit.coords, coords)
    assert hit.coords.shape == (len(QUERY), 3)


def test_max_identity_is_a_cap_not_overwritten_by_default():
    template = mutate(QUERY, {19: "A"})
    chain = Chain("near", template, coords_for(len(QUERY)))

    assert search(QUERY, [chain], max_identity=0.94) == []
    hits = search(QUERY, [chain], max_identity=0.95)
    assert len(hits) == 1
    assert hits[0].identity == pytest.approx(0.95)


def test_template_insertion_aligns_through_gaps_in_query():
    template = "ACDEFGHIKWWLMNPQRSTVWA"
    coords = coords_for(len(template))
    hits = search(QUERY, [Chain("insertion", template, coords)])

    assert len(hits) == 1
    hit = hits[0]
    assert hit.identity == pytest.approx(19 / 20)
    assert hit.coverage == pytest.approx(1.0)
    expected_indices = list(range(9)) + list(range(11, 22))
    np.testing.assert_allclose(hit.coords, coords[expected_indices])


def test_query_insertion_leaves_unmapped_rows_as_nan():
    template = "ACDEFLMNPQRSTVWA"
    coords = coords_for(len(template))
    hits = search(QUERY, [Chain("deletion", template, coords)])

    assert len(hits) == 1
    hit = hits[0]
    assert hit.identity == pytest.approx(15 / 16)
    assert hit.coverage == pytest.approx(16 / 20)

    is_mapped = np.all(np.isfinite(hit.coords), axis=1)
    expected_mapped = [True] * 5 + [False] * 4 + [True] * 11
    assert is_mapped.tolist() == expected_mapped
    assert np.isnan(hit.coords[5:9]).all()
    np.testing.assert_allclose(hit.coords[is_mapped], coords)


def test_unresolved_template_coordinates_reduce_coverage():
    template = mutate(QUERY, {19: "A"})
    coords = coords_for(len(QUERY))
    coords[2] = np.nan
    coords[3] = np.nan
    hits = search(QUERY, [Chain("partial_coords", template, coords)])

    assert len(hits) == 1
    hit = hits[0]
    assert hit.identity == pytest.approx(19 / 20)
    assert hit.coverage == pytest.approx(18 / 20)

    is_mapped = np.all(np.isfinite(hit.coords), axis=1)
    assert not is_mapped[2] and not is_mapped[3]
    assert np.isnan(hit.coords[2]).all()
    assert np.isnan(hit.coords[3]).all()
    np.testing.assert_allclose(hit.coords[is_mapped], coords[is_mapped])


def test_min_identity_and_min_coverage_filters():
    template = "ACDEFLMNPQRSTVWA"
    chain = Chain("deletion", template, coords_for(len(template)))

    assert len(search(QUERY, [chain], min_identity=0.9, min_coverage=0.8)) == 1
    assert search(QUERY, [chain], min_identity=0.95) == []
    assert search(QUERY, [chain], min_coverage=0.81) == []


def test_duplicate_sequences_are_returned_once_using_first_entry():
    template = mutate(QUERY, {19: "A"})
    coords_a = coords_for(len(QUERY), offset=0.0)
    coords_b = coords_for(len(QUERY), offset=1000.0)
    library = [
        Chain("first", template, coords_a),
        Chain("second", template, coords_b),
    ]

    hits = search(QUERY, library)
    assert len(hits) == 1
    assert hits[0].name == "first"
    np.testing.assert_allclose(hits[0].coords, coords_a)


def test_ranking_and_top_k():
    strong = mutate(QUERY, {19: "A"})
    medium = mutate(QUERY, {16: "A", 17: "A", 18: "A", 19: "A"})
    weak = mutate(
        QUERY,
        {12: "A", 13: "A", 14: "A", 15: "A", 16: "A", 17: "A", 18: "A", 19: "A"},
    )
    library = [
        Chain("weak", weak, coords_for(len(QUERY), offset=30.0)),
        Chain("strong", strong, coords_for(len(QUERY), offset=10.0)),
        Chain("medium", medium, coords_for(len(QUERY), offset=20.0)),
    ]

    hits = search(QUERY, library)
    assert [hit.name for hit in hits] == ["strong", "medium", "weak"]
    assert hits[0].identity == pytest.approx(0.95)
    assert hits[1].identity == pytest.approx(0.8)
    assert hits[2].identity == pytest.approx(0.6)

    top_two = search(QUERY, library, top_k=2)
    assert [hit.name for hit in top_two] == ["strong", "medium"]
    assert search(QUERY, library, top_k=0) == []
    assert search(QUERY, [], top_k=3) == []


def test_lowercase_query_and_template_are_accepted_but_not_exact():
    template = mutate(QUERY, {19: "A"})
    chain = Chain("lower", template.lower(), coords_for(len(QUERY)))
    hits = search(QUERY.lower(), [chain])

    assert len(hits) == 1
    assert hits[0].identity == pytest.approx(0.95)


def test_search_takes_no_query_coordinates_argument():
    parameters = inspect.signature(search).parameters
    assert list(parameters)[:2] == ["sequence", "library"]
    assert "coords" not in parameters
    chain = Chain("near", mutate(QUERY, {19: "A"}), coords_for(len(QUERY)))
    with pytest.raises(TypeError):
        search(QUERY, [chain], coords=coords_for(len(QUERY)))


def test_fallback_finds_a_related_domain_inside_longer_chain():
    query = QUERY * 2
    core = mutate(query, {5: "H", 9: "W", 13: "I", 18: "H", 27: "K", 32: "D"})
    longer = "P" * 130 + core + "P" * 130
    chain = Chain("long", longer, coords_for(len(longer)))
    assert not search(query, [chain], local_fallback=False)
    (hit,) = search(query, [chain])
    np.testing.assert_equal(hit.coords, chain.coords[130:-130])
    assert hit.coverage == 1
    target = Chain("target", query, coords_for(len(query)))
    assert overlaps("other", "P" * 130 + query + "P" * 130, target)
