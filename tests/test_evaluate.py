import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import pytest
import torch
from test_loader import make_fake_dataset
import evaluate
import train


def test_size_groups():
    assert evaluate.size_group(9.9) == "under 15 cm"
    assert evaluate.size_group(15.0) == "15 to 25 cm"
    assert evaluate.size_group(44.9) == "35 to 45 cm"
    assert evaluate.size_group(60.0) == "45 cm and over"


def test_breakdown_numbers():
    # pine trees off by +1 and -3 cm, one birch off by +5 cm; guessing 20 cm for every tree
    rows = [{"species": "pine", "true_dbh_cm": 10.0, "error_cm": 1.0},
            {"species": "pine", "true_dbh_cm": 30.0, "error_cm": -3.0},
            {"species": "birch", "true_dbh_cm": 26.0, "error_cm": 5.0}]
    b = evaluate.breakdown(rows, guess_cm=20.0)
    pine = b["by_species"]["pine"]
    assert pine["trees"] == 2
    assert math.isclose(pine["dbh_mae_cm"], 2.0, rel_tol=1e-6)
    assert math.isclose(pine["bias_cm"], -1.0, rel_tol=1e-6)  # too thin on average
    assert math.isclose(pine["dbh_within_3cm_pct"], 100.0, rel_tol=1e-6)
    assert math.isclose(pine["guess_mae_cm"], 10.0, rel_tol=1e-6)
    assert list(b["by_species"]) == ["pine", "birch"]  # most trees first
    assert list(b["by_size"]) == ["under 15 cm", "25 to 35 cm"]  # size order, empty groups left out
    assert b["all"]["trees"] == 3


def test_refuses_to_run_without_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        evaluate.main(["--run", str(tmp_path), "--data-root", str(tmp_path),
                       "--npz", "x.npz", "--split", "x.json"])


def test_evaluation_matches_training(tmp_path):
    root = str(tmp_path)
    npz, split = make_fake_dataset(root)
    summary = train.main(["--data-root", root, "--npz", npz, "--split", split,
                          "--runs", os.path.join(root, "runs"), "--model", "tiny",
                          "--epochs", "1", "--batch-size", "2"])
    run_dir = os.path.join(root, "runs", os.listdir(os.path.join(root, "runs"))[0])
    evaluate.main(["--run", run_dir, "--data-root", root, "--npz", npz, "--split", split, "--allow-cpu"])

    for s in ["test", "val"]:
        with open(os.path.join(run_dir, f"breakdown_{s}.json")) as f:
            b = json.load(f)
        assert b["model"] == "tiny"  # read from summary.json
        # the same model on the same trees gives the number training reported
        assert math.isclose(b["all"]["dbh_mae_cm"], summary[s]["dbh_mae_cm"], rel_tol=1e-4)
        assert b["by_species"]["fake"]["trees"] == 1
        with open(os.path.join(run_dir, f"predictions_{s}.csv")) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1 and rows[0]["species"] == "fake"
        assert math.isclose(float(rows[0]["error_cm"]),
                            float(rows[0]["pred_dbh_cm"]) - float(rows[0]["true_dbh_cm"]), abs_tol=2e-3)
