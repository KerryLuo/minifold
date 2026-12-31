import json
from pathlib import Path

import gemmi
import pytest

from minifold.__main__ import main
from minifold.data import load, save


def test_end_to_end_on_small_panel(tmp_path):
    library = tmp_path / "tiny.json"
    test = tmp_path / "test.json"
    save(load(Path("data/train.json"))[:1], library)
    save(load(Path("data/test.json"))[:1], test)
    output = tmp_path / "results"
    main(
        [
            "benchmark",
            "--library",
            str(library),
            "--test",
            str(test),
            "--output",
            str(output),
            "--epochs",
            "1",
            "--baseline-epochs",
            "1",
            "--seeds",
            "7",
        ]
    )
    means = json.loads((output / "summary.json").read_text())["means"]
    assert means["all/minifold"]["chains"] == 1
    assert "base_hit/transfer" in means
    assert "all/masked" in means
    assert "base_miss/minifold" not in means
    fasta = tmp_path / "input.fa"
    fasta.write_text(">example\nACDEFG\nHIKLMN\n")
    pdb = tmp_path / "prediction.pdb"
    main(
        [
            "predict",
            "--fasta",
            str(fasta),
            "--weights",
            str(output / "minifold-7.pt"),
            "--no-templates",
            "--output",
            str(pdb),
        ]
    )
    chain = gemmi.read_structure(str(pdb))[0][0]
    assert len(chain) == 12
    assert chain[0].name == "ALA"
    assert all(len(res) == 1 and res[0].name == "CA" for res in chain)


def test_target_requires_held_out_sequence_even_without_templates():
    with pytest.raises(SystemExit):
        main(["predict", "--test", "data/train.json", "--target", "1LYZ:A", "--no-templates"])


def test_template_leakage_check_applies_to_custom_snapshots():
    with pytest.raises(ValueError, match="overlaps"):
        main(["predict", "--target", "1LZ1:A", "--extra-templates", "data/test.json"])
