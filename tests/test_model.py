from pathlib import Path

import numpy as np
import pytest
import torch

from minifold.benchmark import check_split, score, summarize
from minifold.data import Chain, load
from minifold.model import MiniFold, Original, encode, loss, volume
from minifold.predict import embed, predict, restraints
from minifold.templates import Hit


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(2)
    net = MiniFold()
    net.load_state_dict(
        torch.load("weights/minifold.pt", map_location="cpu", weights_only=True)["weights"]
    )
    return net.eval()


def test_recycling_updates_symmetric_distance_logits(model):
    x = encode("ACDCDEACDC")
    first, _ = model(x, cycles=1)
    second, signed = model(x)
    assert signed.shape == (7,)
    torch.testing.assert_close(second, second.transpose(0, 1))
    assert not torch.allclose(first, second)
    assert not torch.allclose(second[0], second[6])


def test_masked_loss_rigid_invariance_and_backward(model):
    xyz = np.random.default_rng(4).normal(size=(12, 3))
    xyz[5] = np.nan
    a = Chain("original", "ACDEFGHIKLMN", xyz)
    b = Chain("rotated", a.sequence, xyz[:, [1, 2, 0]] + 5)
    error = loss(model, a)
    torch.testing.assert_close(error, loss(model, b))
    error.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_embed_recovers_handedness():
    t = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0.0, 2.0, 1.0], [4.0, 0.0, 1.0]], dtype=torch.float64
    )
    d = torch.cdist(t, t)
    p = embed(d, volume(t))
    torch.testing.assert_close(torch.cdist(p, p), d)
    torch.testing.assert_close(volume(p), volume(t))


def test_template_frames_do_not_matter_and_missing_pairs_stay_masked():
    xyz = np.arange(15.0).reshape(5, 3)
    xyz[1] = np.nan
    a = Hit("a", 0.6, 0.8, xyz, 2.0)
    b = Hit("b", 0.5, 0.8, xyz[:, [1, 2, 0]] - 7, 1.0)
    d, weights = restraints([a, b], 5)
    assert weights[0, 2] > 1
    assert (weights[1] == 0).all()
    assert d[0, 2] == pytest.approx(np.linalg.norm(xyz[0] - xyz[2]))


@pytest.mark.parametrize("sequence", ["", "MA", "ACD!", "A" * 513])
def test_reject_invalid_sequences(model, sequence):
    with pytest.raises(ValueError):
        predict(model, sequence, [])


def test_reject_test_leakage():
    train = Chain("AAAA:A", "ACDEFGHIKLMNPQRSTVWY", np.ones((20, 3)))
    for name, seq in [
        ("AAAA:B", "A" * 20),
        ("BBBB:A", train.sequence),
        ("CCCC:A", train.sequence[:-1] + "A"),
    ]:
        with pytest.raises(ValueError):
            check_split([train], [Chain(name, seq, train.coords)])


def test_attention_mask_removes_padding_effects():
    torch.manual_seed(1)
    baseline = Original().eval()
    tokens = encode("AHFGXA").unsqueeze(0)
    padded = torch.nn.functional.pad(tokens, (0, 8), value=20)
    valid = torch.arange(padded.shape[1]) < tokens.shape[1]
    pred = baseline(padded, key_mask=valid[None, None, None, :])
    torch.testing.assert_close(pred[:, valid], baseline(tokens))
    assert not torch.allclose(baseline(padded)[:, valid], baseline(tokens))


def test_original_cohorts_stay_fixed_after_library_expansion():
    rows = [
        {
            "method": "minifold",
            "target": "A",
            "base_hit": 1,
            "available_templates": "T1",
            "rmsd": 1.0,
            "lddt": 0.9,
            "drmsd": 1.0,
            "bond_mae": 0.01,
        },
        {
            "method": "minifold",
            "target": "B",
            "base_hit": 0,
            "available_templates": "T2",
            "rmsd": 3.0,
            "lddt": 0.7,
            "drmsd": 3.0,
            "bond_mae": 0.01,
        },
    ]
    means = summarize(rows)
    assert means["base_hit/minifold"]["rmsd"] == 1.0
    assert means["base_miss/minifold"]["rmsd"] == 3.0
    assert means["all/minifold"]["rmsd"] == 2.0


def test_offline_prediction_and_ablation(model):
    target = next(c for c in load(Path("data/test.json")) if c.name == "1LZ1:A")
    pred, hits = predict(model, target.sequence, load(Path("data/train.json")))
    assert hits[0].name == "1LYZ:A"
    metrics = score(target, pred)
    assert metrics["rmsd"] < 2.0
    assert metrics["lddt"] > 0.8
    assert metrics["bond_mae"] < 0.1
    fallback, hits = predict(model, target.sequence, [])
    assert not hits and np.isfinite(fallback).all()
    assert score(target, fallback)["bond_mae"] < 0.1
    assert score(target, fallback)["rmsd"] > metrics["rmsd"]
