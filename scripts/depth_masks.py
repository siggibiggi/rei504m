"""True trunk masks for Orb's older datasets, made from their depth images (they have no mask files).

A pixel is trunk if its 3D point (from the depth image and the lens) lies on the trunk surface described by
the circles in Trees.json: at the point's height, its distance from the trunk's centre line is the radius
there. Orb's camera noise moves all points of a photo together (and tilts them a little), so the centre line
is first shifted to fit the photo's own points near the trunk (a shift that may change linearly with height).
Leaves or branches in front of the trunk have another depth, so they are correctly left out. Trees with two
stems are skipped (their circle list mixes the stems).

Check on a dataset (for example the 30-tree sample): masks from depth, then the DBH from them by geometry,
next to the DBH in Trees.json. Good masks give an error like Orb's own masks on dataset_oct21 (0.24 cm):
  python scripts/depth_masks.py --data-root <folder with Trees.json and images/> --first 30 --pictures pics
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from check_projection import Tree, save_picture
from data.orb import is_multi_stem
from depth_check import points_3d, read_depth_cm
from mask_geometry import ORB_CAMERA, measure_dbh

NEAR = 0.08   # metres around the trunk surface used to fit the shift
TOL = 0.012   # a point within this of the trunk surface (or 10 percent of the radius, if more) is trunk


def trunk_at(y, centres, radii):
    """Centre (x, z) and radius of the trunk at heights y, from the circles in Trees.json."""
    order = np.argsort(centres[:, 1])
    cy = centres[order, 1]
    cx = np.interp(y, cy, centres[order, 0])
    cz = np.interp(y, cy, centres[order, 2])
    r = np.interp(y, cy, radii[order])
    return cx, cz, r, (y >= cy[0]) & (y <= cy[-1])


def fit_shift(p, cx, cz, r, rounds=8):
    """Shift (a + b * height) of the trunk centre line that best fits the points p [n, 3] near the surface."""
    params = np.zeros(4)  # x offset, z offset, x per metre of height, z per metre of height
    h = p[:, 1] - np.median(p[:, 1])
    for _ in range(rounds):
        dx = p[:, 0] - (cx + params[0] + params[2] * h)
        dz = p[:, 2] - (cz + params[1] + params[3] * h)
        dist = np.hypot(dx, dz) + 1e-9
        miss = dist - r
        ux, uz = dx / dist, dz / dist  # d(miss)/d(offset) = -u
        J = -np.column_stack([ux, uz, ux * h, uz * h])
        step, *_ = np.linalg.lstsq(J, -miss, rcond=None)
        params += step
        if np.abs(step).max() < 1e-5:
            break
    return params, h


def depth_mask(depth_cm, view, centres, radii, conv=ORB_CAMERA):
    """Boolean trunk mask (same size as the depth image), or None if too few trunk points are seen."""
    pts, ok = points_3d(depth_cm, view, conv)
    y = pts[..., 1]
    cx, cz, r, inside = trunk_at(y, centres, radii)
    dist = np.hypot(pts[..., 0] - cx, pts[..., 2] - cz)
    near = ok & inside & (np.abs(dist - r) < NEAR)
    if near.sum() < 200:
        return None
    params, _ = fit_shift(pts[near], cx[near], cz[near], r[near])
    h = y - np.median(y[near])
    dist = np.hypot(pts[..., 0] - (cx + params[0] + params[2] * h), pts[..., 2] - (cz + params[1] + params[3] * h))
    return ok & inside & (np.abs(dist - r) < np.maximum(TOL, 0.1 * r))


def tree_masks(record, data_root):
    """The 7 depth masks of a tree (None for a view without one), and the Tree."""
    t = Tree(0, record)
    masks = []
    for view in t.views:
        name = view.get("Depth[mm]") or view["Image"].replace(".png", "-Depth.exr")
        path = os.path.join(data_root, name)
        masks.append(depth_mask(read_depth_cm(path), view, t.centres, t.radii) if os.path.exists(path) else None)
    return masks, t


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--trees", default=None)
    p.add_argument("--first", type=int, default=30)
    p.add_argument("--pictures", default="", help="folder for pictures of the first 3 trees ('' = none)")
    args = p.parse_args(argv)
    with open(args.trees or os.path.join(args.data_root, "Trees.json")) as f:
        records = json.load(f)["Elements"][:args.first]
    errors, skipped = [], 0
    for n, record in enumerate(records):
        if is_multi_stem(record):
            skipped += 1
            continue
        masks, t = tree_masks(record, args.data_root)
        t.number = n
        t.masks = masks
        dbh, how = measure_dbh(t, ORB_CAMERA, record["GroundLevel"] + 1.3)
        true_cm = 100 * record["DBH"]
        cover = [f"{100 * m.mean():.0f}%" if m is not None else "none" for m in masks]
        print(f"tree_{n:<4} {record['Species']:<26} DBH {true_cm:6.2f} cm  from depth masks "
              f"{'' if dbh is None else f'{dbh:6.2f} cm ({how})'}  masks cover {', '.join(cover)}", flush=True)
        if dbh is not None:
            errors.append(dbh - true_cm)
        if args.pictures and n < 3:
            os.makedirs(args.pictures, exist_ok=True)
            from PIL import Image
            t.photos = [Image.open(os.path.join(args.data_root, v["Image"])) for v in record["Views"]]
            t.masks = [m if m is not None else np.zeros(read_depth_cm(os.path.join(
                args.data_root, v["Depth[mm]"])).shape, bool) for m, v in zip(masks, record["Views"])]
            save_picture(t, ORB_CAMERA, os.path.join(args.pictures, f"depth_mask_tree_{n}.png"))
    e = np.abs(np.array(errors))
    print(f"\n{len(errors)} trees measured from depth masks ({skipped} with two stems skipped): DBH MAE {e.mean():.2f} cm, "
          f"median {np.median(e):.2f} cm, within 3 cm {100 * (e <= 3).mean():.0f}%, bias {np.mean(errors):+.2f} cm")
    return errors


if __name__ == "__main__":
    main()
