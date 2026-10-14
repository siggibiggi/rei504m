import argparse
import json
import os

import numpy as np


def find_multi_stem(circles, tree_ids, max_jump=0.3):
    """Trees whose circle list jumps sideways between two stems (like tree_8 in the sample).

    A real trunk moves at most a few cm sideways from one circle to the next. If the
    biggest sideways (X-Z) jump is larger than max_jump metres, the list mixes stems.
    """
    jumps = np.linalg.norm(np.diff(circles[:, :, [0, 2]], axis=1), axis=2).max(axis=1)
    return set(np.asarray(tree_ids)[jumps > max_jump].tolist())


def create_split(npz_path, out_path, seed=42, train=0.8, val=0.1, max_jump=0.3):
    """Split by tree into train / val / test, leaving out multi-stem trees. Returns the split."""
    data = np.load(npz_path, allow_pickle=False)
    tree_ids = data["tree_id"].tolist()
    multi = find_multi_stem(data["circles"], tree_ids, max_jump)

    keep = [t for t in tree_ids if t not in multi]
    rng = np.random.default_rng(seed)
    rng.shuffle(keep)
    a, b = int(train * len(keep)), int((train + val) * len(keep))
    split = {"train": keep[:a], "val": keep[a:b], "test": keep[b:]}

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(split, f)

    print(f"Saved split to {out_path}")
    print(f"Left out {len(multi)} multi-stem trees (sideways jump > {max_jump} m)")
    for name, ids in split.items():
        print(f"{name}: {len(ids)} trees")
    return split


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split the processed trees by tree into train, val and test.")
    parser.add_argument("--npz", default="processed/sample_v2.npz", help="Processed npz from data_parser.py")
    parser.add_argument("--out", default="processed/split_v2.json", help="Where to save the split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=0.8, help="Share of trees for training")
    parser.add_argument("--val", type=float, default=0.1, help="Share of trees for validation, the rest is test")
    parser.add_argument("--max-jump", type=float, default=0.3, help="Sideways jump in metres that marks a multi-stem tree")
    args = parser.parse_args()
    create_split(args.npz, args.out, args.seed, args.train, args.val, args.max_jump)
