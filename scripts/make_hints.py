"""Hints for the second mask model: where the trunk is in each photo according to all 7 photos and the cameras.

Jón (Orb, 26 October) suggested learning the mask from all the photos and the camera information together,
not only from one photo. This does it in two passes:
  1. a trained mask model (scripts/train_seg.py) draws the trunk in each of the 7 photos;
  2. the geometry turns the 7 masks and the cameras into a 3D trunk (circles at 5 heights, then a straight
     trunk that may lean and taper, scripts/mask_geometry.py), and that trunk is drawn back into every photo.
The drawing is the hint: a 4th input channel for a second model (train_seg.py --hints), which can then
correct a photo where the trunk is unclear with what the other photos show. Only the model's masks, the
cameras and the ground level are used; the true circles of Trees.json never are, for any tree.

On DEEP through sbatch (scripts/deep_make_hints.sbatch), a few minutes on one GPU:
  python scripts/make_hints.py --pack $GROUP_DIR/processed/orb_oct21_640 --run $GROUP_DIR/runs/seg_911486_seed0
Writes <pack>/hints_<run>.npy (one hint per photo, like masks.npy) and hints_<run>.json (how good the hints are).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from check_projection import Tree, rings, silhouette
from mask_geometry import camera_for, trunk_circles, trunk_from_masks
from seg_model import TrunkSegNet
from train_seg import Measurer


def hint_for_tree(tree, conv, ground, shape, scale):
    """The 3D trunk from tree.masks and the cameras, drawn into the 7 photos (bool arrays of `shape`; the
    photos' own size times `scale`). Returns (hints, trunk); without a trunk the hints are empty."""
    trunk = trunk_from_masks(tree, conv, ground)
    if trunk is None:
        return [np.zeros(shape, dtype=bool) for _ in tree.views], None
    centres, normals, radii = trunk_circles(trunk, ground)
    points = rings(centres, normals, radii)
    return [silhouette(points, view, conv, shape, scale=scale) for view in tree.views], trunk


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pack", required=True, help="folder made by scripts/pack_orb.py")
    p.add_argument("--run", required=True, help="run folder of the first mask model (its best.pt)")
    p.add_argument("--out", default=None, help="default: <pack>/hints_<run name>.npy")
    p.add_argument("--allow-cpu", action="store_true", help="only for small local tests")
    args = p.parse_args(argv)
    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("No GPU found. Submit scripts/deep_make_hints.sbatch instead of running this on a login node.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(args.pack, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(args.pack, "trees.json")) as f:
        records = json.load(f)
    run = args.run.rstrip("/\\")
    out = args.out or os.path.join(args.pack, f"hints_{os.path.basename(run)}.npy")
    model = TrunkSegNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=device))
    model.eval()
    measure = Measurer(args.pack, meta, records, device, guess_cm=0.0)  # only its drawing of the masks is used

    rows, height, width = measure.images.shape[:3]
    scale = width / meta["full_size"][0]  # the geometry works in Orb's full photo size
    if abs(height / meta["full_size"][1] - scale) > 0.01:
        sys.exit("the packed photos are not shrunk by the same factor in both directions, so the hints would not fit")
    hints = np.lib.format.open_memmap(out + ".part", mode="w+", dtype=np.uint8, shape=(rows, height, width))
    per_tree, start = [], time.time()
    for i, t in enumerate(meta["trees"]):
        record = records[t["n"]]
        small, full = measure.predict(model, t["row"])
        tree = Tree(t["n"], record)
        tree.masks = [m if m.any() else None for m in full]
        try:
            drawn, trunk = hint_for_tree(tree, camera_for(tree), record["GroundLevel"], (height, width), scale)
            how = trunk["how"] if trunk else "none"
        except Exception as e:  # one strange tree must not stop the run: it gets an empty hint
            print(f"  hint error on {t['name']}: {e!r}", flush=True)
            drawn, trunk, how = [np.zeros((height, width), dtype=bool) for _ in range(7)], None, "error"
        hints[t["row"]:t["row"] + 7] = np.stack(drawn).astype(np.uint8) * 255
        orb = np.asarray(measure.masks[t["row"]:t["row"] + 7]) >= 128
        hint_iou = [iou(d, o) for d, o in zip(drawn, orb) if o.any()]
        model_iou = [iou(s, o) for s, o in zip(small, orb) if o.any()]
        per_tree.append({"tree_id": t["name"], "split": t["split"], "multi_stem": t["multi_stem"],
                         "how": how, "circles": trunk["circles"] if trunk else 0,
                         "hint_iou": float(np.mean(hint_iou)) if hint_iou else None,
                         "model_iou": float(np.mean(model_iou)) if model_iou else None})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} of {len(meta['trees'])} trees ({time.time() - start:.0f} s)", flush=True)
    hints.flush()
    del hints
    os.replace(out + ".part", out)  # only a finished file gets the real name

    summary = {"run": run, "pack": args.pack, "hints": out, "seconds": round(time.time() - start, 1),
               "how": {k: sum(r["how"] == k for r in per_tree) for k in ("line", "one circle", "fallback", "none", "error")}}
    print(f"\nHints for {len(per_tree)} trees in {out}. 3D trunk found by: {summary['how']}")
    print("Overlap with Orb's masks (IoU, one-stem trees): the hint (a straight trunk) against the first model's mask")
    for split in ("train", "val", "test"):
        one = [r for r in per_tree if r["split"] == split and not r["multi_stem"] and r["hint_iou"] is not None]
        summary[split] = {"trees": len(one), "hint_iou": float(np.mean([r["hint_iou"] for r in one])) if one else None,
                          "model_iou": float(np.mean([r["model_iou"] for r in one])) if one else None}
        if one:
            print(f"  {split}: hint {summary[split]['hint_iou']:.3f}, model {summary[split]['model_iou']:.3f} "
                  f"({len(one)} trees)")
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump({**summary, "trees": per_tree}, f, indent=1)
    return summary


if __name__ == "__main__":
    main()
