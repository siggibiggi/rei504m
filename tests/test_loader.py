import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from PIL import Image
from data.loader import TreeDataset, make_loader, H, W

K = 64


def make_fake_dataset(root, n_trees=4):
    """A tiny dataset in the format of DATA_CONTRACT.md, section 3."""
    os.makedirs(os.path.join(root, "images"), exist_ok=True)
    rng = np.random.default_rng(0)
    paths = []
    for t in range(n_trees):
        row = []
        for v in range(7):
            rel = f"images/tree_{t}_view_{v}.png"
            pixels = rng.integers(0, 256, (72, 128, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(os.path.join(root, rel))
            row.append(rel)
        paths.append(row)
    np.savez(os.path.join(root, "sample.npz"),
             tree_id=np.array([f"tree_{t}" for t in range(n_trees)]),
             species=np.array(["fake"] * n_trees),
             dbh=rng.random(n_trees).astype(np.float32),
             ground_level=np.full(n_trees, -1.3, dtype=np.float32),
             circles=rng.random((n_trees, K, 7)).astype(np.float32),
             poses=rng.random((n_trees, 7, 7)).astype(np.float32),
             image_paths=np.array(paths))
    split = {"train": ["tree_0", "tree_1"], "val": ["tree_2"], "test": ["tree_3"]}
    with open(os.path.join(root, "split.json"), "w") as f:
        json.dump(split, f)
    return os.path.join(root, "sample.npz"), os.path.join(root, "split.json")


def test_batch_matches_contract(tmp_path):
    npz, split_file = make_fake_dataset(str(tmp_path))
    batch = next(iter(make_loader(str(tmp_path), npz, split_file, "val", batch_size=1)))
    assert batch["views"].shape == (1, 7, 3, H, W)
    assert batch["view_mask"].shape == (1, 7)
    assert batch["poses"].shape == (1, 7, 7)
    assert batch["circles"].shape == (1, K, 7)
    assert batch["dbh"].shape == (1,)
    assert batch["views"].dtype == torch.float32


def test_split_keeps_the_right_trees(tmp_path):
    npz, split_file = make_fake_dataset(str(tmp_path))
    ids = {}
    for s in ["train", "val", "test"]:
        loader = make_loader(str(tmp_path), npz, split_file, s, batch_size=2)
        ids[s] = [t for batch in loader for t in batch["tree_id"]]
    assert sorted(ids["train"]) == ["tree_0", "tree_1"]
    assert ids["val"] == ["tree_2"]
    assert ids["test"] == ["tree_3"]


def test_parallel_loading_gives_the_same_trees(tmp_path):
    npz, split_file = make_fake_dataset(str(tmp_path))
    root = str(tmp_path)
    for s in ["train", "val"]:
        batches = list(make_loader(root, npz, split_file, s, batch_size=1, num_workers=2))
        one_by_one = list(make_loader(root, npz, split_file, s, batch_size=1))
        assert sorted(t for b in batches for t in b["tree_id"]) == sorted(t for b in one_by_one for t in b["tree_id"])
        assert batches[0]["views"].shape == (1, 7, 3, H, W)
    # val is never augmented, so parallel and one-by-one loading give the same pixels
    val = next(iter(make_loader(root, npz, split_file, "val", batch_size=1, num_workers=2)))
    assert torch.equal(val["views"][0], TreeDataset(root, npz, split_file, "val")[0]["views"])


def test_only_training_is_augmented(tmp_path):
    npz, split_file = make_fake_dataset(str(tmp_path))
    root = str(tmp_path)
    val = next(iter(make_loader(root, npz, split_file, "val", batch_size=1)))
    raw_val = TreeDataset(root, npz, split_file, "val")[0]
    assert torch.equal(val["views"][0], raw_val["views"])

    train = next(iter(make_loader(root, npz, split_file, "train", batch_size=2)))
    raw_train = TreeDataset(root, npz, split_file, "train")
    i = raw_train.tree_id.index(train["tree_id"][0])
    assert not torch.equal(train["views"][0], raw_train[i]["views"])
