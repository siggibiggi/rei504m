"""DBH of Orb's real trees (Orb Vision photos), with everything we learned on the Haukadalur trees.

Per tree, two estimates, then combined:
  geometry   trunk edges in the photos that have a camera pose + the poses, circle fit (scripts/mask_geometry.py,
             with at least 2 photos; on Haukadalur only views 0 and 1 have a pose)
  distance   per photo: distance to the trunk from the distance model (scripts/train_distance.py) and the angle
             between the trunk edges in the mask; DBH = 2 D sin(a / 2); median over the photos whose mask passes
             the mask check (all photos if none passes)
  combined   geometric mean of the two; one of them alone if the other has no answer

Mask check (per photo): the trunk's width is measured straight across it at 9 places along the trunk (20% to
80% of its length in the photo). A real trunk keeps about the same width; a mask that spills into branches does
not. A photo fails if its widest place is more than MAX_WIDTH_RATIO times the median width.
Limit: the trunk's direction comes from the whole mask, so if branches cover more of the photo than the trunk,
the check can miss them (tests/test_measure_real.py shows this case).

The rules (mask check threshold, geometric mean) were fixed on 8 Nov 2026 before this script was run. On
Haukadalur, the per-photo error split showed that the distance, not the mask, is the main error (25 of 35 photos
off by more than 1.5x), and that geometry and distance model make partly different mistakes.

Needs OpenCV (on JURECA: Stages/2025 OpenCV/4.11.0-contrib + PyTorch). Run on a GPU node, for example:
  python scripts/measure_real.py --real ~/haukadalur --dist-run $GROUP_DIR/runs/dist_15824994_seed0
Writes measure_real.csv (one row per tree) and measure_real_views.csv into the --real folder.
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_distance import (CROP, FX, DistNet, breast_centre, centre_crop, edges_angle, fmt, parse_xyz,  # noqa: E402
                            save_csv, stats, to_input)
import mask_geometry as mg  # noqa: E402  (after train_distance, which sets up the Pillow stand-in)
from data_parser import parse_xyz as parse_view_xyz  # noqa: E402

MAX_WIDTH_RATIO = 1.5  # mask check: widest place / median width along the trunk
POSITIONS = np.linspace(0.2, 0.8, 9)
FLOATS = ("fx", "fy", "cx", "cy", "RotationQuaternionW", "RotationQuaternionX", "RotationQuaternionY",
          "RotationQuaternionZ")


def trunk(mask):
    """The biggest connected piece of the mask (True/False), or None."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def width_ratio(mask):
    """Widest place / median width of the trunk, straight across it at 9 places along it (None: no trunk)."""
    part = trunk(mask)
    if part is None:
        return None
    ys, xs = np.nonzero(part)
    pts = np.stack([xs, ys], 1).astype(float)
    mean = pts.mean(0)
    w, v = np.linalg.eigh(np.cov((pts - mean).T))
    axis = v[:, np.argmax(w)]
    across = np.array([-axis[1], axis[0]])
    along = (pts - mean) @ axis
    widths = []
    for q in POSITIONS:
        p0 = mean + np.quantile(along, q) * axis
        t = np.arange(-2000, 2000.5, 1.0)
        line = p0[None] + t[:, None] * across[None]
        c, r = np.round(line[:, 0]).astype(int), np.round(line[:, 1]).astype(int)
        inside = (c >= 0) & (c < part.shape[1]) & (r >= 0) & (r < part.shape[0])
        on = np.zeros(len(t), bool)
        on[inside] = part[r[inside], c[inside]]
        if not on.any():
            continue
        idx = np.flatnonzero(on)
        k = idx[np.argmin(np.abs(t[idx]))]  # the stretch of mask through (or nearest) the trunk's middle line
        a = b = k
        while a - 1 >= 0 and on[a - 1]:
            a -= 1
        while b + 1 < len(t) and on[b + 1]:
            b += 1
        widths.append(b - a + 1)
    if len(widths) < 3:
        return None
    return float(max(widths) / np.median(widths))


class RealTree:
    """The photos of one real tree that have a camera pose, with their masks (what mask_geometry needs)."""

    def __init__(self, record, masks):
        self.views, self.masks = [], []
        for v in record["Views"]:
            if "CameraLocation" in v:
                view = {k: float(v[k]) for k in FLOATS}
                view["position"] = np.array(parse_view_xyz(v["CameraLocation"]), dtype=float)
                self.views.append(view)
                self.masks.append(masks[v["Image"].split("/")[-1]])


def geometry_dbh(record, masks):
    """DBH (cm) from the posed photos by the circle fit (fallback if the fit fails), or None."""
    tree = RealTree(record, masks)
    if len(tree.views) < 2:
        return None, "fewer than 2 posed photos"
    old = mg.MIN_VIEWS
    mg.MIN_VIEWS = 2
    try:
        dbh, how = mg.measure_dbh(tree, mg.camera_for(tree), record["GroundLevel"] + 1.3)
    finally:
        mg.MIN_VIEWS = old
    return dbh, how or "no DBH"


@torch.no_grad()
def distance_dbh(model, folder, record, masks, dev):
    """Per photo: DBH from the distance model and the mask, and the mask check. Returns (tree DBH or None, rows)."""
    centre = breast_centre(record)
    rows, xs, keep = [], [], []
    for k, v in enumerate(record["Views"]):
        fx, fy, cx, cy = (float(v[q]) for q in ("fx", "fy", "cx", "cy"))
        m = masks[v["Image"].split("/")[-1]].astype(np.uint8)
        a, ratio = edges_angle(m, fx, fy, cx, cy), width_ratio(m)
        row = {"view": k, "width_ratio": "" if ratio is None else round(ratio, 2),
               "mask_ok": ratio is not None and ratio <= MAX_WIDTH_RATIO,
               "true_dist_m": round(float(np.linalg.norm(parse_xyz(v["CameraLocation"]) - centre)), 3)
               if "CameraLocation" in v else ""}
        if a is None:
            row["problem"] = "no trunk edges"
            rows.append(row)
            continue
        img = cv2.cvtColor(cv2.imread(os.path.join(folder, v["Image"])), cv2.COLOR_BGR2RGB)
        s = FX / ((fx + fy) / 2)
        size = (round(img.shape[1] * s), round(img.shape[0] * s))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
        if img.shape[0] < CROP[0] or img.shape[1] < CROP[1]:
            row["problem"] = "photo too small"
            rows.append(row)
            continue
        xs.append(to_input(img, m, *centre_crop(img.shape)))
        row["angle"] = a
        rows.append(row)
        keep.append(len(rows) - 1)
    if not xs:
        return None, rows
    model.eval()
    d = torch.exp(model(torch.stack(xs).to(dev))).float().cpu().numpy()
    for i, dk in zip(keep, d):
        rows[i]["dist_m"] = round(float(dk), 3)
        rows[i]["dbh_cm"] = round(float(200 * dk * np.sin(rows[i].pop("angle") / 2)), 2)
    measured = [rows[i] for i in keep]
    good = [r["dbh_cm"] for r in measured if r["mask_ok"]]
    use = good if good else [r["dbh_cm"] for r in measured]
    return float(np.median(use)), rows


class Ensemble(torch.nn.Module):
    """Several distance models: the mean of their log distances (= geometric mean of the distances)."""

    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x):
        return torch.stack([m(x) for m in self.models]).mean(0)


def combine(geometry, distance):
    if geometry is not None and distance is not None and geometry > 0 and distance > 0:
        return float(np.sqrt(geometry * distance)), "both"
    if distance is not None:
        return distance, "distance only"
    if geometry is not None:
        return geometry, "geometry only"
    return None, "none"


def main(argv=None):
    global MAX_WIDTH_RATIO
    p = argparse.ArgumentParser()
    p.add_argument("--real", required=True, help="folder with Trees.json, images/ and the masks file")
    p.add_argument("--masks", default="masks_seg15751364.npz", help="trunk masks of the photos (mask model)")
    p.add_argument("--dist-run", required=True, nargs="+",
                   help="run folder(s) of scripts/train_distance.py; several: their distances are averaged "
                        "(geometric mean)")
    p.add_argument("--max-width-ratio", type=float, default=MAX_WIDTH_RATIO,
                   help="mask check threshold; 0 = no mask check (every photo counts)")
    p.add_argument("--allow-cpu", action="store_true")
    args = p.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not args.allow_cpu:
        sys.exit("No GPU found: run this on a GPU node.")
    folder = os.path.expanduser(args.real)
    records = json.load(open(os.path.join(folder, "Trees.json")))["Elements"]
    masks = dict(np.load(os.path.join(folder, args.masks)))
    MAX_WIDTH_RATIO = args.max_width_ratio if args.max_width_ratio > 0 else float("inf")
    models = []
    for run in args.dist_run:
        m = DistNet().to(dev)
        m.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=dev))
        models.append(m.eval())
    model = Ensemble(models)

    trees, views = [], []
    for n, rec in enumerate(records):
        geo, how = geometry_dbh(rec, masks)
        dist, rows = distance_dbh(model, folder, rec, masks, dev)
        comb, used = combine(geo, dist)
        true_cm = 100 * rec["DBH"]
        row = {"tree": f"tree_{n}", "species": rec.get("Species", ""), "orb_dbh_cm": round(true_cm, 2),
               "geometry_dbh_cm": "" if geo is None else round(geo, 2), "geometry_how": how,
               "distance_dbh_cm": "" if dist is None else round(dist, 2),
               "photos_mask_ok": sum(r["mask_ok"] for r in rows), "photos": len(rows),
               "combined_dbh_cm": "" if comb is None else round(comb, 2), "combined_from": used}
        for key in ("geometry", "distance", "combined"):
            v = row[f"{key}_dbh_cm"]
            row[f"{key}_error_cm"] = "" if v == "" else round(v - true_cm, 2)
        trees.append(row)
        views += [{"tree": f"tree_{n}", **r} for r in rows]
    save_csv(os.path.join(folder, "measure_real.csv"), trees)
    save_csv(os.path.join(folder, "measure_real_views.csv"), views)

    checked = [v for v in views if v["width_ratio"] != ""]
    print(f"mask check: {sum(v['mask_ok'] for v in views)} of {len(views)} photos pass "
          f"(widest / median width <= {MAX_WIDTH_RATIO}); trees with no passing photo: "
          f"{sum(t['photos_mask_ok'] == 0 for t in trees)}; width ratio measured on {len(checked)} photos")
    for label, keep in (("all trees", lambda r: True), ("10 cm and over", lambda r: r["orb_dbh_cm"] >= 10),
                        ("under 10 cm", lambda r: r["orb_dbh_cm"] < 10)):
        sel = [r for r in trees if keep(r)]
        print(f"{label} ({len(sel)}):")
        for key in ("geometry", "distance", "combined"):
            print(f"   {key:9s} {fmt(stats([r[f'{key}_error_cm'] for r in sel if r[f'{key}_error_cm'] != '']))}")
    print("saved measure_real.csv and measure_real_views.csv in", folder)


if __name__ == "__main__":
    main()
