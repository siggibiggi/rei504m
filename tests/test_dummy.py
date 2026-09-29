import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from data.dummy import make_dummy_batch, K, V, H, W


def test_shapes_match_contract():
    b = make_dummy_batch(batch_size=3, seed=0)
    assert b["views"].shape == (3, V, 3, H, W)
    assert b["view_mask"].shape == (3, V)
    assert b["poses"].shape == (3, V, 7)
    assert b["circles"].shape == (3, K, 7)
    assert b["dbh"].shape == (3,)
    assert len(b["tree_id"]) == 3


def test_types_match_contract():
    b = make_dummy_batch(seed=0)
    for key in ["views", "poses", "circles", "dbh"]:
        assert b[key].dtype == torch.float32
    assert b["view_mask"].dtype == torch.bool


def test_dbh_matches_circles():
    b = make_dummy_batch(seed=0)
    near_breast_height = b["circles"][:, :, 1].abs().argmin(dim=1)
    radius = b["circles"][torch.arange(2), near_breast_height, 6]
    assert torch.allclose(b["dbh"], 2 * radius)


def test_same_seed_same_batch():
    a = make_dummy_batch(seed=1)
    b = make_dummy_batch(seed=1)
    assert torch.equal(a["circles"], b["circles"])