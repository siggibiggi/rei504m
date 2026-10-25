"""Packs one of Orb's .tar datasets into two fast files for training (US5, Sprint 3).

Reads every photo and trunk mask straight from the .tar (nothing is unpacked), makes them smaller,
and writes, in --out:
  images.npy   uint8 [rows, H, W, 3], one row per photo, the 7 photos of a tree one after the other
  masks.npy    uint8 [rows, H, W], 0 to 255: the share of each pixel that is trunk, so the trunk edge
               stays finer than one pixel after shrinking
  meta.json    per tree: Orb's tree name, its place in Trees.json, species, DBH, two stems or not,
               empty masks, its group (train / val / test) and its first row
  trees.json   the Trees.json entries (circles and cameras), for measuring the DBH by geometry
  split.json   the tree names per group. The group comes from the tree's name alone, so it never
               changes when Orb adds trees (see src/data/orb.py)
Training then reads these with numpy's memory mapping: no PNG decoding during training.

Run on DEEP through sbatch (scripts/deep_pack_orb.sbatch), about 2 minutes for 860 trees:
  python scripts/pack_orb.py --tar /p/project1/training2654/orb/dataset_oct21.tar \
      --out $GROUP_DIR/processed/orb_oct21_640
"""
import argparse
import io
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from PIL import Image
from data.orb import TarIndex, fingerprint, is_multi_stem, split_of, tree_name

_index = None  # one per worker process


def _start(tar, cache):
    global _index
    _index = TarIndex(tar, cache)


def mask_from_png(data):
    """Orb's mask as 0/255, whatever way it is stored (0/1, 0/255 or in colour)."""
    arr = np.array(Image.open(io.BytesIO(data)))
    if arr.ndim == 3:
        arr = arr[..., :3].max(axis=2)
    return ((arr > arr.max() / 2) * 255).astype(np.uint8) if arr.max() > 0 else np.zeros(arr.shape, np.uint8)


def load_tree(job):
    """Photos and masks of one tree, made smaller: (n, photos [7,H,W,3], masks [7,H,W], empty masks)."""
    n, views, (w, h) = job
    photos, masks, empty = [], [], 0
    for v in views:
        photo = Image.open(io.BytesIO(_index.read(v["Image"]))).convert("RGB")
        photos.append(np.asarray(photo.resize((w, h), Image.BILINEAR, reducing_gap=2.0)))
        m = mask_from_png(_index.read(v["TrunkMask"])) if _index.has(v["TrunkMask"]) else None
        if m is None or not m.any():
            empty += 1
            masks.append(np.zeros((h, w), np.uint8))
        else:
            masks.append(np.asarray(Image.fromarray(m).resize((w, h), Image.BOX)))  # BOX: share of trunk per pixel
    return n, np.stack(photos), np.stack(masks), empty


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tar", required=True, help="Orb's .tar file")
    p.add_argument("--out", required=True, help="folder for images.npy, masks.npy, meta.json, split.json")
    p.add_argument("--size", type=int, nargs=2, default=[640, 360], help="width and height of the packed photos")
    p.add_argument("--workers", type=int, default=16, help="CPU cores that decode photos at the same time")
    p.add_argument("--first", type=int, default=None, help="only the first N trees (for tests)")
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    cache = os.path.join(args.out, "tar_index.json")
    start = time.time()

    index = TarIndex(args.tar, cache)
    records = index.trees_json()
    if args.first:
        records = records[:args.first]
    views_per_tree = {len(r["Views"]) for r in records}
    assert views_per_tree == {7}, f"expected 7 views per tree, got {views_per_tree}"
    w, h = args.size
    rows = 7 * len(records)
    images = np.lib.format.open_memmap(os.path.join(args.out, "images.npy"), "w+", np.uint8, (rows, h, w, 3))
    masks = np.lib.format.open_memmap(os.path.join(args.out, "masks.npy"), "w+", np.uint8, (rows, h, w))

    # the same tree under two numbers goes to the group of its lowest number, so it is never in train and test
    prints = [fingerprint(r) for r in records]
    first = {}
    for n in sorted(range(len(records)), key=lambda i: int(tree_name(records[i]).split("_")[-1])):
        first.setdefault(prints[n], tree_name(records[n]))
    trees = []
    for n, r in enumerate(records):
        name, owner = tree_name(r), first[prints[n]]
        trees.append({"n": n, "name": name, "species": r["Species"], "dbh_cm": 100 * r["DBH"],
                      "multi_stem": is_multi_stem(r), "split": split_of(owner),
                      "duplicate_of": owner if owner != name else "", "row": 7 * n})
    jobs = [(n, r["Views"], (w, h)) for n, r in enumerate(records)]
    if args.workers > 0:
        pool = Pool(args.workers, initializer=_start, initargs=(args.tar, cache))
        results = pool.imap(load_tree, jobs, chunksize=4)
    else:
        _start(args.tar, cache)
        pool, results = None, map(load_tree, jobs)
    for n, ph, ms, empty in results:
        images[7 * n:7 * n + 7] = ph
        masks[7 * n:7 * n + 7] = ms
        trees[n]["empty_masks"] = empty
        if (n + 1) % 100 == 0:
            print(f"  {n + 1} of {len(records)} trees packed ({time.time() - start:.0f} s)", flush=True)
    if pool:
        pool.close()
        pool.join()
    images.flush()
    masks.flush()

    with open(os.path.join(args.out, "trees.json"), "w") as f:  # Orb's Trees.json entries, for the geometry
        json.dump(records, f)
    meta = {"tar": os.path.abspath(args.tar), "size": [w, h],
            "full_size": [int(2 * records[0]["Views"][0]["cx"]), int(2 * records[0]["Views"][0]["cy"])],
            "trees": trees}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    split = {g: [t["name"] for t in trees if t["split"] == g] for g in ("train", "val", "test")}
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump(split, f)
    counts = {k: len(v) for k, v in split.items()}
    print(f"packed {len(trees)} trees ({rows} photos at {w} x {h}) in {time.time() - start:.0f} s: "
          f"{counts}, {sum(t['multi_stem'] for t in trees)} with two stems, "
          f"{sum(t['empty_masks'] > 0 for t in trees)} with empty masks, "
          f"{sum(bool(t['duplicate_of']) for t in trees)} duplicates of another tree. Files in {args.out}", flush=True)
    return meta


if __name__ == "__main__":
    main()
