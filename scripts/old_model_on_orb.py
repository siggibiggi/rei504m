"""Prepares Orb's packed new dataset for the Sprint 2 model, so both models are measured on the same test trees.

The Sprint 2 model (run 910922, trained on the old dataset) reads an npz file in the old data contract format
and photos from a folder. This script makes, from a pack (scripts/pack_orb.py):
  <out>/orb_<name>_v2.npz          every tree in the old format, circles within ±1.3 m of breast height,
                                    64 circles (the parser of src/data_parser.py, as for run 910922)
  <out>/orb_<name>_split.json      the pack's groups, with the two-stem trees left out (as in Sprint 2)
  <photos>/images/...png           the photos of the test trees, taken out of Orb's .tar (only those)
Then scripts/evaluate.py measures the old model on exactly the test trees the mask model was measured on.

On a login node, a few minutes:
  python scripts/old_model_on_orb.py --pack $GROUP_DIR/processed/orb_oct21_640 \
      --out $GROUP_DIR/processed --photos $GROUP_DIR/raw/orb_oct21
"""
import argparse
import contextlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from data.orb import TarIndex
from data_parser import parse_xyz, resample_circles


def old_format(records, names, max_height=1.3):
    """The old data contract arrays for the given Trees.json entries (one row per tree)."""
    circles, poses, paths = [], [], []
    for r, name in zip(records, names):
        with contextlib.redirect_stdout(io.StringIO()):  # the parser prints a line per tree it double-checks
            circles.append(resample_circles(r["Circles"], r["GroundLevel"], r["DBH"], name, num_circles=64,
                                            max_height=max_height))
        poses.append([parse_xyz(v["CameraLocation"]) + [v["RotationQuaternionW"], v["RotationQuaternionX"],
                                                         v["RotationQuaternionY"], v["RotationQuaternionZ"]]
                      for v in r["Views"]])
        paths.append([v["Image"] for v in r["Views"]])
    return {"tree_id": np.array(names, dtype=str),
            "species": np.array([r["Species"] for r in records], dtype=str),
            "dbh": np.array([r["DBH"] for r in records], dtype=np.float32),
            "ground_level": np.array([r["GroundLevel"] for r in records], dtype=np.float32),
            "circles": np.array(circles, dtype=np.float32),
            "poses": np.array(poses, dtype=np.float32),
            "image_paths": np.array(paths, dtype=str)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pack", required=True, help="folder made by scripts/pack_orb.py")
    p.add_argument("--out", required=True, help="folder for the npz and split files")
    p.add_argument("--photos", required=True, help="folder the test photos are taken out to (images/ inside)")
    p.add_argument("--name", default=None, help="name in the file names (default: from the pack folder)")
    args = p.parse_args(argv)

    with open(os.path.join(args.pack, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(args.pack, "trees.json")) as f:
        records = json.load(f)
    name = args.name or os.path.basename(os.path.normpath(args.pack)).rsplit("_", 1)[0]  # orb_oct21_640 -> orb_oct21
    trees = meta["trees"]
    data = old_format([records[t["n"]] for t in trees], [t["name"] for t in trees])
    os.makedirs(args.out, exist_ok=True)
    npz = os.path.join(args.out, f"{name}_v2.npz")
    np.savez(npz, **data)
    split = {g: [t["name"] for t in trees if t["split"] == g and not t["multi_stem"]] for g in ("train", "val", "test")}
    split_path = os.path.join(args.out, f"{name}_split.json")
    with open(split_path, "w") as f:
        json.dump(split, f)

    index = TarIndex(meta["tar"], os.path.join(args.pack, "tar_index.json"))
    test = [t for t in trees if t["name"] in set(split["test"])]
    os.makedirs(os.path.join(args.photos, "images"), exist_ok=True)
    for t in test:
        for v in records[t["n"]]["Views"]:
            target = os.path.join(args.photos, v["Image"])
            if not os.path.exists(target):
                with open(target, "wb") as f:
                    f.write(index.read(v["Image"]))
    print(f"wrote {npz} ({len(trees)} trees), {split_path} "
          f"(train {len(split['train'])}, val {len(split['val'])}, test {len(split['test'])}, two-stem trees left out), "
          f"and the {7 * len(test)} test photos to {os.path.join(args.photos, 'images')}")
    return npz, split_path


if __name__ == "__main__":
    main()
