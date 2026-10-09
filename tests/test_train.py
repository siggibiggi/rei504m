import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import torch
from data.dummy import make_dummy_batch
from metrics import batch_errors, dbh_from_circles
from test_loader import make_fake_dataset
import train


def test_dbh_from_circles_matches_contract():
    b = make_dummy_batch(batch_size=3, seed=0)
    assert torch.allclose(dbh_from_circles(b["circles"]), b["dbh"])


def test_perfect_prediction_has_zero_error():
    b = make_dummy_batch(batch_size=2, seed=0)
    for value in batch_errors(b["circles"], b).values():
        assert torch.allclose(value, torch.zeros(2), atol=1e-5)


def test_tiny_model_output_matches_contract():
    b = make_dummy_batch(batch_size=2, seed=0)
    b["view_mask"][0, 3:] = False
    assert train.TinyCircleModel()(b["views"], b["view_mask"]).shape == (2, 64, 7)


def test_training_run_saves_results(tmp_path):
    root = str(tmp_path)
    npz, split = make_fake_dataset(root)
    summary = train.main(["--data-root", root, "--npz", npz, "--split", split,
                          "--runs", os.path.join(root, "runs"), "--model", "tiny",
                          "--epochs", "2", "--batch-size", "2"])
    run_dir = os.path.join(root, "runs", os.listdir(os.path.join(root, "runs"))[0])
    assert sorted(os.listdir(run_dir)) == ["best.pt", "history.json", "summary.json"]
    with open(os.path.join(run_dir, "history.json")) as f:
        assert len(json.load(f)) == 2
    assert summary["test"]["trees"] == 1
    assert math.isfinite(summary["test"]["dbh_mae_cm"])
