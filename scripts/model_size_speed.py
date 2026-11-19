"""Model size and speed, as a first answer to 'can it run on a phone?' (US19, Sprint 3).

For the trunk mask model (new) and the multi-view DBH model (Sprint 2): the number of weights, the file
size in full and half precision, and the time on this computer's CPU (no GPU) for one photo and for one
tree (7 photos). For the mask model also the geometry step that turns 7 masks into a DBH.
A phone's CPU is slower than a laptop's, but phones also have AI chips; this gives the order of size.

Runs anywhere, no data needed:
  python scripts/model_size_speed.py --threads 4 --out model_size_speed.json
"""
import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
from model import TreeDBHModel
from seg_model import TrunkSegNet


def timed(fn, runs, warmup=2):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return float(np.median(times))


def size(model):
    n = sum(p.numel() for p in model.parameters())
    return {"numbers": n, "mb_full_precision": 4 * n / 1e6, "mb_half_precision": 2 * n / 1e6, "mb_8bit": n / 1e6}


def geometry_seconds(runs):
    """Time to turn 7 full-size masks into a DBH (a fake tree with Orb's camera layout)."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))
    import mask_geometry as mg
    from test_check_projection import as_tree, fake_tree
    record, masks = fake_tree(0, mg.ORB_CAMERA, circles=300, size=(1280, 720), sideways=True)
    tree = as_tree(0, record, masks)
    return timed(lambda: mg.measure_dbh(tree, mg.ORB_CAMERA, 0.0), runs)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, nargs=2, default=[640, 360], help="photo width and height given to the models")
    p.add_argument("--strip", type=int, default=96, help="width in pixels of the breast-height strip (US22)")
    p.add_argument("--threads", type=int, default=4, help="CPU cores to use (a phone has about 4 fast ones)")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--out", default="model_size_speed.json")
    args = p.parse_args(argv)
    torch.set_num_threads(args.threads)
    w, h = args.size
    sw = min(args.strip, w if w >= h else h)
    strip_hw = (h, sw) if w >= h else (sw, w)

    seg = TrunkSegNet(pretrained=False, arch="resnet18").eval()
    light = TrunkSegNet(pretrained=False, arch="light").eval()
    old = TreeDBHModel(num_circles=64, pretrained=False).eval()
    photo, tree7 = torch.randn(1, 3, h, w), torch.randn(7, 3, h, w)
    photo_strip, tree7_strip = torch.randn(1, 3, *strip_hw), torch.randn(7, 3, *strip_hw)
    n_tree_runs = max(3, args.runs // 3)
    with torch.no_grad():
        seg_photo = timed(lambda: seg(photo), args.runs)
        seg_tree = timed(lambda: seg(tree7), n_tree_runs)
        seg_strip_photo = timed(lambda: seg(photo_strip), args.runs)
        seg_strip_tree = timed(lambda: seg(tree7_strip), n_tree_runs)
        light_photo = timed(lambda: light(photo), args.runs)
        light_tree = timed(lambda: light(tree7), n_tree_runs)
        light_strip_photo = timed(lambda: light(photo_strip), args.runs)
        light_strip_tree = timed(lambda: light(tree7_strip), n_tree_runs)
        old_tree = timed(lambda: old(tree7[None], torch.ones(1, 7, dtype=torch.bool)), n_tree_runs)
    geo = geometry_seconds(args.runs)

    result = {
        "computer": f"{platform.system()} {platform.machine()} {platform.processor()}".strip(),
        "threads": args.threads, "photo_size": [w, h], "strip_width": sw, "strip_size": [strip_hw[1], strip_hw[0]],
        "torch": torch.__version__,
        "trunk_mask_model": {**size(seg), "seconds_per_photo": seg_photo, "seconds_per_tree_7_photos": seg_tree,
                             "geometry_seconds_per_tree": geo, "seconds_per_tree_total": seg_tree + geo},
        "trunk_mask_strip": {**size(seg), "strip_width": sw, "seconds_per_photo": seg_strip_photo,
                             "seconds_per_tree_7_photos": seg_strip_tree,
                             "geometry_seconds_per_tree": geo, "seconds_per_tree_total": seg_strip_tree + geo},
        "light_mask_model": {**size(light), "seconds_per_photo": light_photo, "seconds_per_tree_7_photos": light_tree,
                             "geometry_seconds_per_tree": geo, "seconds_per_tree_total": light_tree + geo},
        "light_mask_strip": {**size(light), "strip_width": sw, "seconds_per_photo": light_strip_photo,
                             "seconds_per_tree_7_photos": light_strip_tree,
                             "geometry_seconds_per_tree": geo, "seconds_per_tree_total": light_strip_tree + geo},
        "sprint2_dbh_model": {**size(old), "seconds_per_tree_7_photos": old_tree},
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    s, ss = result["trunk_mask_model"], result["trunk_mask_strip"]
    lm, ls, o = result["light_mask_model"], result["light_mask_strip"], result["sprint2_dbh_model"]
    print(f"{result['computer']}, {args.threads} CPU threads, photos {w} x {h}, strip {strip_hw[1]} x {strip_hw[0]}")
    print(f"Trunk mask model (resnet18, full): {s['numbers'] / 1e6:.1f}M params, {s['mb_half_precision']:.1f} MB FP16; "
          f"{s['seconds_per_photo']:.2f} s/photo, {s['seconds_per_tree_total']:.2f} s/tree (incl. {1000 * geo:.0f} ms geometry)")
    print(f"Trunk mask model (resnet18, strip {sw} px): {ss['seconds_per_photo']:.2f} s/photo, "
          f"{ss['seconds_per_tree_total']:.2f} s/tree ({s['seconds_per_tree_total'] / max(ss['seconds_per_tree_total'], 1e-6):.1f}x faster)")
    print(f"Light mask model (light, full): {lm['numbers'] / 1e6:.1f}M params, {lm['mb_half_precision']:.1f} MB FP16 "
          f"({lm['mb_8bit']:.1f} MB 8-bit); {lm['seconds_per_photo']:.2f} s/photo, {lm['seconds_per_tree_total']:.2f} s/tree")
    print(f"Light mask model (light, strip {sw} px): {ls['seconds_per_photo']:.2f} s/photo, "
          f"{ls['seconds_per_tree_total']:.2f} s/tree ({s['seconds_per_tree_total'] / max(ls['seconds_per_tree_total'], 1e-6):.1f}x faster)")
    print(f"Sprint 2 DBH model: {o['numbers'] / 1e6:.1f}M params, {o['mb_full_precision']:.0f} MB; "
          f"{o['seconds_per_tree_7_photos']:.2f} s/tree")
    print(f"Saved in {args.out}")
    return result


if __name__ == "__main__":
    main()
