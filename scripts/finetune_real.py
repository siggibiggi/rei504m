"""Distance model adapted to Orb's real trees, tested fairly with 5-fold cross-validation by tree.

The distance model trained on synthetic photos (train_distance.py, run dist_15823396_seed0) gets the real
distance 0.61x to 1.25x wrong, with a bias that depends on the species. Here it is adapted on real photos:
in each fold it is trained on the real trees of 4 folds and measures the trees of the 5th, which it never saw.
Every tree is measured once, by a model that did not see it.

Labels: only views 0 and 1 have a camera pose, so only they have a known distance (camera to Orb's circle at
breast height). View 2 is used for measuring only. All choices below were fixed before the run.

Run on a GPU node (modules as for train_distance.py), for example:
  python scripts/finetune_real.py --start $GROUP_DIR/runs/dist_<job>_seed0 --real ~/haukadalur
Writes finetune_real.csv (one row per tree) and finetune_real_views.csv into the --real folder.
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_distance import (CROP, FX, DistNet, breast_centre, centre_crop, edges_angle, fmt, parse_xyz,  # noqa: E402
                            save_csv, stats, to_input)

HERE = os.path.expanduser("~/haukadalur")  # set by --real
START = None                                # set by --start
MASKS = "masks_seg15751364.npz"
FOLDS, EPOCHS, BATCH, LR, SEED = 5, 40, 16, 1e-4, 0
TRAINABLE = ("enc4", "head")  # the rest stays as trained on the synthetic photos


def load_photos():
    """Every real photo, resized to the synthetic lens: image, mask, edge angle, known distance (or None)."""
    records = json.load(open(os.path.join(HERE, "Trees.json")))["Elements"]
    masks = dict(np.load(os.path.join(HERE, MASKS)))
    trees = []
    for n, rec in enumerate(records):
        centre = breast_centre(rec)
        photos = []
        for k, v in enumerate(rec["Views"]):
            fx, fy, cx, cy = (float(v[q]) for q in ("fx", "fy", "cx", "cy"))
            m = masks[v["Image"].split("/")[-1]].astype(np.uint8)
            a = edges_angle(m, fx, fy, cx, cy)
            img = cv2.cvtColor(cv2.imread(os.path.join(HERE, v["Image"])), cv2.COLOR_BGR2RGB)
            s = FX / ((fx + fy) / 2)
            size = (round(img.shape[1] * s), round(img.shape[0] * s))
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
            dist = float(np.linalg.norm(parse_xyz(v["CameraLocation"]) - centre)) if "CameraLocation" in v else None
            photos.append({"view": k, "img": img, "mask": m, "angle": a, "dist": dist})
        trees.append({"n": n, "species": rec.get("Species", ""), "dbh_cm": 100 * rec["DBH"], "photos": photos})
    return trees


def augmented(p):
    img, mask = p["img"].astype(np.float32), p["mask"]
    img = (img - img.mean()) * random.uniform(0.7, 1.3) + img.mean() + random.uniform(-25, 25)
    img = np.clip(img * np.random.uniform(0.85, 1.15, 3), 0, 255).astype(np.uint8)
    if random.random() < 0.5:
        img, mask = img[::-1], mask[::-1]
    top = random.randint(0, img.shape[0] - CROP[0])
    left = random.randint(0, img.shape[1] - CROP[1])
    return to_input(img, mask, top, left)


def train_fold(start_state, train_photos, dev):
    model = DistNet().to(dev)
    model.load_state_dict(start_state)
    for name, prm in model.named_parameters():
        prm.requires_grad = name.split(".")[0] in TRAINABLE
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=LR, weight_decay=1e-3)
    for _ in range(EPOCHS):
        model.train()
        for mod in (model.stem, model.enc1, model.enc2, model.enc3):
            mod.eval()  # frozen parts keep their batch-norm statistics from the synthetic training
        random.shuffle(train_photos)
        for i in range(0, len(train_photos), BATCH):
            batch = train_photos[i:i + BATCH]
            x = torch.stack([augmented(p) for p in batch]).to(dev)
            y = torch.tensor([np.log(p["dist"]) for p in batch], dtype=torch.float32, device=dev)
            loss = F.smooth_l1_loss(model(x), y, beta=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def measure(model, tree, dev):
    use = [p for p in tree["photos"] if p["angle"] is not None
           and p["img"].shape[0] >= CROP[0] and p["img"].shape[1] >= CROP[1]]
    if not use:
        return None, []
    x = torch.stack([to_input(p["img"], p["mask"], *centre_crop(p["img"].shape)) for p in use]).to(dev)
    d = torch.exp(model(x)).cpu().numpy()
    per = 200 * d * np.sin(np.array([p["angle"] for p in use]) / 2)
    return float(np.median(per)), [(p["view"], float(dk), p["dist"], float(pk)) for p, dk, pk in zip(use, d, per)]


def main(argv=None):
    global HERE, START
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True, help="run folder of train_distance.py (its best.pt is adapted)")
    p.add_argument("--real", default=HERE, help="folder with Orb's real trees: Trees.json, images/, masks file")
    p.add_argument("--masks", default=MASKS, help="trunk masks of the real photos, from the mask model")
    args = p.parse_args(argv)
    HERE, START = os.path.expanduser(args.real), os.path.join(args.start, "best.pt")
    globals()["MASKS"] = args.masks
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, flush=True)
    start = torch.load(START, map_location="cpu")
    trees = load_photos()
    order = list(range(len(trees)))
    random.Random(SEED).shuffle(order)
    fold_of = {n: i % FOLDS for i, n in enumerate(order)}
    base = DistNet().to(dev)
    base.load_state_dict(start)
    base.eval()
    rows, views = [], []
    for f in range(FOLDS):
        train_photos = [p for t in trees if fold_of[t["n"]] != f for p in t["photos"]
                        if p["dist"] is not None and p["img"].shape[0] >= CROP[0] and p["img"].shape[1] >= CROP[1]]
        model = train_fold(start, list(train_photos), dev)
        test = [t for t in trees if fold_of[t["n"]] == f]
        print(f"fold {f + 1}: trained on {len(train_photos)} real photos, measuring {len(test)} unseen trees", flush=True)
        for t in test:
            after, per_after = measure(model, t, dev)
            before, _ = measure(base, t, dev)
            rows.append({"tree": f"tree_{t['n']}", "species": t["species"], "fold": f + 1, "orb_dbh_cm": round(t["dbh_cm"], 2),
                         "before_dbh_cm": "" if before is None else round(before, 2),
                         "after_dbh_cm": "" if after is None else round(after, 2),
                         "before_error_cm": "" if before is None else round(before - t["dbh_cm"], 2),
                         "after_error_cm": "" if after is None else round(after - t["dbh_cm"], 2)})
            for k, d, td, dbh in per_after:
                views.append({"tree": f"tree_{t['n']}", "view": k, "dist_m": round(d, 3),
                              "true_dist_m": "" if td is None else round(td, 3), "dbh_cm": round(dbh, 2)})
    save_csv(os.path.join(HERE, "finetune_real.csv"), rows)
    save_csv(os.path.join(HERE, "finetune_real_views.csv"), views)

    ratios = [v["dist_m"] / v["true_dist_m"] for v in views if v["true_dist_m"] != ""]
    print(f"\ndistance after / true (unseen trees, posed photos): median {np.median(ratios):.3f}, "
          f"middle half {np.percentile(ratios, 25):.3f} to {np.percentile(ratios, 75):.3f}")
    print("DBH on trees the adapted model never saw (5-fold cross-validation):")
    for label, keep in (("all trees", lambda r: True), ("10 cm and over", lambda r: r["orb_dbh_cm"] >= 10),
                        ("under 10 cm", lambda r: r["orb_dbh_cm"] < 10)):
        sel = [r for r in rows if keep(r)]
        print(f" {label} ({len(sel)}):")
        print(f"   before (synthetic only): {fmt(stats([r['before_error_cm'] for r in sel if r['before_error_cm'] != '']))}")
        print(f"   after (adapted on real): {fmt(stats([r['after_error_cm'] for r in sel if r['after_error_cm'] != '']))}")
    print("   for comparison, edges-only geometry with the phone poses: 39 trees MAE 3.85 cm, median 2.84, 56% within 3 cm")
    print("bias by species, after:")
    for sp in sorted({r["species"] for r in rows}):
        e = [r["after_error_cm"] for r in rows if r["species"] == sp and r["after_error_cm"] != ""]
        if e:
            print(f"   {sp or '-':10s} {len(e):2d} trees  bias {np.mean(e):+.2f} cm  MAE {np.mean(np.abs(e)):.2f}")
    print("saved finetune_real.csv and finetune_real_views.csv")


if __name__ == "__main__":
    main()
