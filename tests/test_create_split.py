import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from create_split import create_split, find_multi_stem

K = 64


def make_npz(path, n_trees=20, multi=("tree_3",)):
    """Fake processed file: straight trunks, plus trees that zigzag between two stems."""
    ids = [f"tree_{i}" for i in range(n_trees)]
    circles = np.zeros((n_trees, K, 7), dtype=np.float32)
    circles[:, :, 1] = np.linspace(-1.3, 1.3, K)
    circles[:, :, 4] = 1.0
    circles[:, :, 6] = 0.2
    for t in multi:
        circles[ids.index(t), 1::2, 0] = 2.3
    np.savez(path, tree_id=np.array(ids), circles=circles)
    return path


def test_multi_stem_trees_are_found(tmp_path):
    npz = make_npz(str(tmp_path / "p.npz"), multi=("tree_3", "tree_7"))
    d = np.load(npz)
    assert find_multi_stem(d["circles"], d["tree_id"]) == {"tree_3", "tree_7"}


def test_split_is_by_tree_without_multi_stem(tmp_path):
    npz = make_npz(str(tmp_path / "p.npz"))
    split = create_split(npz, str(tmp_path / "split.json"))
    ids = split["train"] + split["val"] + split["test"]
    assert len(ids) == len(set(ids)) == 19
    assert "tree_3" not in ids
    assert (len(split["train"]), len(split["val"]), len(split["test"])) == (15, 2, 2)
    with open(tmp_path / "split.json") as f:
        assert json.load(f) == split


def test_same_seed_gives_the_same_split(tmp_path):
    npz = make_npz(str(tmp_path / "p.npz"))
    a = create_split(npz, str(tmp_path / "a.json"), seed=42)
    b = create_split(npz, str(tmp_path / "b.json"), seed=42)
    c = create_split(npz, str(tmp_path / "c.json"), seed=7)
    assert a == b and a != c
