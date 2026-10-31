import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import torch
from data.dummy import make_dummy_batch
from metrics import batch_errors, dbh_from_circles, guess_average, summarise
from test_loader import make_fake_dataset
import train


def test_dbh_from_circles_matches_contract():
    b = make_dummy_batch(batch_size=3, seed=0)
    assert torch.allclose(dbh_from_circles(b["circles"]), b["dbh"])


def test_perfect_prediction_has_zero_error():
    b = make_dummy_batch(batch_size=2, seed=0)
    for value in batch_errors(b["circles"], b).values():
        assert torch.allclose(value, torch.zeros(2), atol=1e-5)


def test_summary_numbers():
    # three trees off by 1, 2 and 5 cm
    zeros = [torch.zeros(3)]
    s = summarise({"dbh_error_cm": [torch.tensor([1.0, 2.0, 5.0])],
                   "radius_error_cm": zeros, "centre_error_cm": zeros})
    assert math.isclose(s["dbh_mae_cm"], 8 / 3, rel_tol=1e-6)
    assert math.isclose(s["dbh_rmse_cm"], math.sqrt(30 / 3), rel_tol=1e-6)
    assert math.isclose(s["dbh_within_3cm_pct"], 200 / 3, rel_tol=1e-6)


def test_guess_average():
    # training trees 10 and 30 cm -> always guess 20 cm; test trees 18 and 25 cm are off by 2 and 5 cm
    g = guess_average(torch.tensor([0.10, 0.30]), torch.tensor([0.18, 0.25]))
    assert math.isclose(g["guess_dbh_cm"], 20, rel_tol=1e-5)
    assert math.isclose(g["dbh_mae_cm"], 3.5, rel_tol=1e-5)
    assert math.isclose(g["dbh_within_3cm_pct"], 50, rel_tol=1e-5)


def test_radius_weight_only_adds_to_the_loss():
    b = make_dummy_batch(batch_size=2, seed=0)
    assert train.loss_fn(b["circles"], b, radius_weight=5.0).item() == 0  # perfect prediction
    wrong = b["circles"].clone()
    wrong[..., 6] += 0.02  # every radius 2 cm too big
    plain = train.loss_fn(wrong, b).item()
    assert plain == train.loss_fn(wrong, b, radius_weight=0.0).item()  # 0 = today's baseline
    assert train.loss_fn(wrong, b, radius_weight=5.0).item() > plain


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
    assert 0 <= summary["test"]["dbh_within_3cm_pct"] <= 100
    assert summary["radius_weight"] == 0.0
    assert summary["overlap_weight"] == 0.0
    assert summary["guess_average"]["test"]["trees"] == 1


def test_overlap_weight_only_adds_to_the_loss():
    b = make_dummy_batch(batch_size=2, seed=0)
    assert train.loss_fn(b["circles"], b, overlap_weight=5.0).item() == 0
    wrong = b["circles"].clone()
    wrong[:, 10:, 0] += 5.0
    plain = train.loss_fn(wrong, b, overlap_weight=0.0).item()
    assert plain == train.loss_fn(wrong, b).item()
    assert train.loss_fn(wrong, b, overlap_weight=1.0).item() > plain

