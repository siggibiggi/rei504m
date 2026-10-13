import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from data.dummy import make_dummy_batch
from data.augment import augment_batch


def gen(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def test_shapes_unchanged():
    b = make_dummy_batch(2, seed=0)
    a = augment_batch(b, generator=gen(0))
    for key in ["views", "view_mask", "poses", "circles", "dbh"]:
        assert a[key].shape == b[key].shape


def test_targets_untouched():
    b = make_dummy_batch(2, seed=0)
    a = augment_batch(b, generator=gen(0))
    assert torch.equal(a["circles"], b["circles"])
    assert torch.equal(a["dbh"], b["dbh"])


def test_original_batch_not_modified():
    b = make_dummy_batch(2, seed=0)
    before = b["views"].clone()
    augment_batch(b, generator=gen(0))
    assert torch.equal(b["views"], before)


def test_keeps_4_to_7_views_and_dropped_views_are_zero():
    b = make_dummy_batch(4, seed=0)
    a = augment_batch(b, generator=gen(1))
    kept = a["view_mask"].sum(dim=1)
    assert ((kept >= 4) & (kept <= 7)).all()
    assert (a["views"][~a["view_mask"]] == 0).all()


def test_rotations_stay_valid():
    b = make_dummy_batch(2, seed=0)
    a = augment_batch(b, generator=gen(0))
    lengths = a["poses"][..., 3:].norm(dim=-1)
    assert torch.allclose(lengths, torch.ones_like(lengths), atol=1e-5)