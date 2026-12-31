import json
from pathlib import Path

import gemmi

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
    assert "hit/transfer" in means
    assert "no_hit/minifold" not in means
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
