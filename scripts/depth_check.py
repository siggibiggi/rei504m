"""Is the rendered trunk as thick as its circle in Trees.json? A check from Orb's depth images (old datasets).

Orb's older datasets (the 30-tree sample, 5k_unique) have a depth image per photo: for every pixel, how far
the surface is from the camera (in centimetres, although the field is called 'Depth[mm]'). With the lens,
every pixel becomes a 3D point. The trunk's points at breast height lie on a circle; fitting that circle
in one photo gives the radius of the trunk as rendered. All points of a photo come from the same camera,
so Orb's deliberate camera noise moves them together and cannot change the fitted radius.
No model and no masks are used. Trees.json is used only to find the trunk, and to compare at the end.

Ratio = rendered diameter / DBH in Trees.json. About 1.00 means the photos and Trees.json agree.

Needs the OpenEXR package (pip install --user OpenEXR). Light enough for a login node:
  python scripts/depth_check.py --data-root /p/scratch/joaiml/orb/datasets/5k_unique \
      --split $GROUP_DIR/processed/orb5k_split.json --which test --first 100
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from check_projection import Tree
from mask_geometry import ORB_CAMERA

BAND = 0.03       # metres above and below breast height
FAR = 60000.0     # depth values this large are sky
CLEAN_MM = 3.0    # a photo counts only if its trunk points lie on a circle within this (branches and leaves spoil it)


def search_radius(r):
    """How far from the circle centre in Trees.json trunk points are looked for: room for a trunk 60 percent
    thicker than its label and for the camera noise (a few cm), but not for the branches around it."""
    return max(1.6 * r, r + 0.08)


def read_depth_cm(path):
    import OpenEXR
    channels = OpenEXR.File(path).channels()
    arr = np.asarray(next(iter(channels.values())).pixels, dtype=np.float64)
    return arr[..., 0] if arr.ndim == 3 else arr


def points_3d(depth_cm, view, conv=ORB_CAMERA):
    """World points of every pixel. Unreal's depth is measured along the camera's viewing direction."""
    h, w = depth_cm.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d = depth_cm / 100.0
    cam = (d[..., None] * (conv.f + ((u - view["cx"]) / view["fx"])[..., None] * conv.r
                           + ((v - view["cy"]) / view["fy"])[..., None] * conv.d))
    return cam @ conv.rotation(view).T + view["position"], depth_cm < FAR


def fit_circle(xz):
    """Least-squares circle through points on the ground plane: (centre x, centre z, radius, rms miss)."""
    A = np.column_stack([2 * xz[:, 0], 2 * xz[:, 1], np.ones(len(xz))])
    b = (xz ** 2).sum(1)
    (cx, cz, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    r = np.sqrt(max(c + cx ** 2 + cz ** 2, 0.0))
    miss = np.abs(np.hypot(xz[:, 0] - cx, xz[:, 1] - cz) - r)
    return cx, cz, r, float(np.sqrt((miss ** 2).mean()))


def view_radius(depth_cm, view, centre, radius, height):
    """Radius of the rendered trunk at breast height in one photo, from its depth image (None if too few points)."""
    pts, ok = points_3d(depth_cm, view)
    near = ok & (np.abs(pts[..., 1] - height) < BAND) & \
        (np.hypot(pts[..., 0] - centre[0], pts[..., 2] - centre[2]) < search_radius(radius))
    xz = pts[near][:, [0, 2]]
    if len(xz) < 30:
        return None
    for _ in range(3):  # drop points far from the circle (leaves, branches, the ground), fit again
        cx, cz, r, rms = fit_circle(xz)
        keep = np.abs(np.hypot(xz[:, 0] - cx, xz[:, 1] - cz) - r) < max(3 * rms, 0.003)
        if keep.sum() < 30:
            return None
        xz = xz[keep]
    cx, cz, r, rms = fit_circle(xz)
    return {"r": r, "rms_mm": 1000 * rms, "points": len(xz)}


def check_tree(n, record, data_root):
    t = Tree(n, record)
    height = record["GroundLevel"] + 1.3
    k = int(np.argmin(np.abs(t.centres[:, 1] - height)))
    radii, tried = [], 0
    for view in t.views:
        name = view.get("Depth[mm]") or view["Image"].replace(".png", "-Depth.exr")
        path = os.path.join(data_root, name)
        if not os.path.exists(path):
            continue
        tried += 1
        res = view_radius(read_depth_cm(path), view, t.centres[k], t.radii[k], height)
        if res is not None and res["rms_mm"] < CLEAN_MM:
            radii.append(res["r"])
    if not radii:
        return None
    rendered = 200 * float(np.median(radii))
    return {"tree_id": f"tree_{n}", "species": record["Species"], "dbh_cm": round(100 * record["DBH"], 3),
            "rendered_dbh_cm": round(rendered, 3), "ratio": round(rendered / (100 * record["DBH"]), 4),
            "clean_views": len(radii), "views": tried, "spread_cm": round(200 * float(np.std(radii)), 3)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True, help="dataset folder with Trees.json and images/ (with -Depth.exr)")
    p.add_argument("--trees", default=None, help="Trees.json (default: <data-root>/Trees.json)")
    p.add_argument("--split", default=None, help="a split file; with --which, only those trees")
    p.add_argument("--which", default="test")
    p.add_argument("--first", type=int, default=None, help="only the first N trees")
    p.add_argument("--out", default="depth_check.csv")
    args = p.parse_args(argv)

    with open(args.trees or os.path.join(args.data_root, "Trees.json")) as f:
        records = json.load(f)["Elements"]
    numbers = list(range(len(records)))
    if args.split:
        with open(args.split) as f:
            numbers = [int(x.split("_")[-1]) for x in json.load(f)[args.which]]
    numbers = numbers[:args.first] if args.first else numbers
    rows = []
    for i, n in enumerate(numbers):
        row = check_tree(n, records[n], args.data_root)
        if row:
            rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1} of {len(numbers)} trees", flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ratios = np.array([r["ratio"] for r in rows])
    print(f"\n{len(rows)} of {len(numbers)} trees have at least one photo where the trunk points form a clean circle "
          f"(within {CLEAN_MM:.0f} mm)")
    print(f"Rendered diameter / DBH in Trees.json: median {np.median(ratios):.3f}, "
          f"middle half {np.percentile(ratios, 25):.3f} to {np.percentile(ratios, 75):.3f}")
    by = {}
    for r in rows:
        by.setdefault(r["species"], []).append(r["ratio"])
    for sp, v in sorted(by.items(), key=lambda kv: -np.median(kv[1])):
        print(f"  {sp:<28} {np.median(v):.3f}  ({len(v)} trees)")
    print(f"Saved in {args.out}")
    return rows


if __name__ == "__main__":
    main()
