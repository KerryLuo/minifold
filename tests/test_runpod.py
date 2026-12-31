import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

import train_runpod
from minifold.__main__ import main as predict_cli
from minifold.data import load, save
from minifold.model import MiniFold, checkpoint_data


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    library = tmp_path / "library.json"
    chains = load(Path("data/train.json"))
    save([c for c in chains if len(c.sequence) < 75][:6], library)
    run = tmp_path / "interrupted"
    reference = tmp_path / "reference"
    args = ["--device", "cpu", "--library", str(library), "--epochs", "3", "--run-dir"]
    train_runpod.main([*args, str(reference)])

    original_save = train_runpod.atomic_save

    def interrupt(payload, path):
        original_save(payload, path)
        if path.name == "last.pt" and payload["epoch"] == 1:
            raise KeyboardInterrupt

    with monkeypatch.context() as ctx:
        ctx.setattr(train_runpod, "atomic_save", interrupt)
        with pytest.raises(KeyboardInterrupt):
            train_runpod.main([*args, str(run)])
    assert read(run / "last.pt")["epoch"] == 1
    with pytest.raises(FileExistsError):
        train_runpod.main([*args, str(run)])
    with pytest.raises(ValueError, match="Resume requires"):
        train_runpod.main([*args, str(run), "--resume", "--seed", "123"])
    train_runpod.main([*args, str(run), "--resume"])
    for checkpoint in ("best.pt", "last.pt"):
        actual, expected = read(run / checkpoint), read(reference / checkpoint)
        assert actual["epoch"] == expected["epoch"]
        for name, weights in actual["weights"].items():
            torch.testing.assert_close(weights, expected["weights"][name], atol=0, rtol=0)
    assert read(run / "best.pt")["val_loss"] == min(
        row["val_loss"] for row in read(run / "last.pt")["history"]
    )
    settings = json.loads((run / "settings.json").read_text())
    assert set(settings["train"]).isdisjoint(settings["validation"])
    assert len(settings["train"]) + len(settings["validation"]) == 6
    with ZipFile(run / "minifold.zip") as archive:
        assert archive.testzip() is None
        assert archive.read("best.pt") == (run / "best.pt").read_bytes()
        assert "last.pt" in archive.namelist()


def test_cpu_checkpoints_do_not_change_with_model():
    model = MiniFold()
    state = checkpoint_data(model, [])
    before = model.embedding.weight.detach().clone()
    with torch.no_grad():
        model.embedding.weight.zero_()
    torch.testing.assert_close(state["weights"]["embedding.weight"], before)


@pytest.mark.parametrize("size", ["tiny", "medium"])
def test_smoke_export_and_prediction(tmp_path, size):
    train_runpod.main(["--device", "cpu", "--size", size, "--smoke", "--run-dir", str(tmp_path)])
    path = tmp_path / "best.pt"
    assert read(path)["size"] == size
    output = tmp_path / "pred.pdb"
    predict_cli(
        [
            "predict",
            "--sequence",
            "ACDEFGHIK",
            "--no-templates",
            "--weights",
            str(path),
            "--output",
            str(output),
        ]
    )
    assert output.read_text().count("ATOM  ") == 9


def test_no_silent_cpu_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        train_runpod.main(["--run-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_training_cpu_inference(tmp_path):
    train_runpod.main(["--smoke", "--run-dir", str(tmp_path)])
    state = read(tmp_path / "best.pt")
    assert all(v.device.type == "cpu" for v in state["weights"].values())
    assert (tmp_path / "check.pdb").is_file()
