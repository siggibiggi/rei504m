"""How good can a DBH from Orb's trunk masks be? (Orb's new dataset, 22 October 2026)

For every tree, at breast height, in each of the 7 photos:
  1. width: how wide Orb's mask is, against the true trunk drawn with the camera (ratio 1.00 = same),
  2. shift: how far the mask's middle is from the drawn trunk's middle, in cm at the trunk
     (Trees.json has slightly wrong camera positions on purpose, the photos were made with the true ones),
  3. DBH from the masks alone, by geometry: in each photo the two trunk edges at breast height are two
     lines from the camera that just touch the trunk; the one circle that touches all 14 lines is the trunk.
     No training and no true circles are used for this; the true DBH only scores it.
Also which way the top of the photos points (Orb's photos are turned about 90 degrees).

Only the masks are read (about 20 KB each), so all trees take a few minutes on a login node:
  python scripts/mask_geometry.py --tar /p/project1/training2654/orb/dataset_oct21.tar \
      --trees $GROUP_DIR/raw/orb_oct21/Saved/dataset_oct21/Trees.json
Results in ~/mask_geometry (one row per tree in mask_geometry.csv, the summary in mask_geometry.json).
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from check_projection import Convention, Tree, load_mask, read_files, tar_index

X, Y, Z = np.eye(3)
# how Orb's camera numbers must be read, found by scripts/check_projection.py on 22 October 2026
# (trees 0, 1, 2: IoU 0.97, 0.82, 0.84, clear winner): an OpenGL camera with the quaternion's x and y swapped
ORB_CAMERA = Convention(((1, 0, 2), (-1, -1, 1)), (-Z, X, -Y))
SIZE_EDGES_CM = (15, 25, 35, 45)  # the same DBH groups as scripts/evaluate.py


def size_group(dbh_cm, edges=SIZE_EDGES_CM):
    if dbh_cm < edges[0]:
        return f"under {edges[0]} cm"
    for low, high in zip(edges, edges[1:]):
        if dbh_cm < high:
            return f"{low} to {high} cm"
    return f"{edges[-1]} cm and over"


def pixel(conv, view, point):
    u, v, depth = conv.project(np.asarray(point, dtype=float)[None], view)
    return np.array([u[0], v[0]]), depth[0]


def across(conv, view, point):
    """Unit direction in the photo across the trunk at `point` (the trunk is taken as upright in the world)."""
    a, _ = pixel(conv, view, point)
    b, _ = pixel(conv, view, np.asarray(point) + 0.05 * Y)
    along = (b - a) / np.linalg.norm(b - a)
    return np.array([-along[1], along[0]])


def mask_run(mask, start, direction, half_len=1500, step=0.5):
    """The stretch of mask on the line through `start` along `direction`: the one containing start, else the nearest.

    Returns (from, to) in pixels along the line (0 = start), or None. Stretches that touch the edge of the
    photo are returned too, with clipped=True, because their width is not trustworthy.
    """
    t = np.arange(-half_len, half_len + step, step)
    pts = start[None] + t[:, None] * direction[None]
    h, w = mask.shape
    cols, rows = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    inside = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    on = np.zeros(len(t), dtype=bool)
    on[inside] = mask[rows[inside], cols[inside]]
    if not on.any():
        return None
    idx = np.flatnonzero(on)
    cut = np.flatnonzero(np.diff(idx) > 1)
    starts, ends = np.r_[idx[0], idx[cut + 1]], np.r_[idx[cut], idx[-1]]
    zero = len(t) // 2
    gap = np.where((starts <= zero) & (ends >= zero), 0, np.minimum(abs(starts - zero), abs(ends - zero)))
    k = int(np.argmin(gap))
    clipped = not (inside[max(starts[k] - 2, 0)] and inside[min(ends[k] + 2, len(t) - 1)])
    return t[starts[k]] - step / 2, t[ends[k]] + step / 2, clipped


def ray(conv, view, px):
    """World direction from the camera through a pixel."""
    cam = conv.f + (px[0] - view["cx"]) / view["fx"] * conv.r + (px[1] - view["cy"]) / view["fy"] * conv.d
    d = conv.rotation(view) @ cam
    return d / np.linalg.norm(d)


def fit_circle(lines):
    """Circle (centre x, centre z, radius) touching tangent lines on the ground plane.

    lines: (camera x,z, direction x,z, side), side = +1 or -1 for the side of the line the trunk is on.
    Each line gives n . c - side * r = n . p, with n the line's normal; solved by least squares.
    """
    A, b = [], []
    for p, d, side in lines:
        n = np.array([-d[1], d[0]])
        A.append([n[0], n[1], -side])
        b.append(n @ p)
    (cx, cz, r), *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
    return cx, cz, r


def dbh_from_masks(tree, conv, height, rounds=3):
    """Estimated trunk circle at `height` from the masks and cameras only. Returns (cx, cz, r, views used)."""
    c = np.array([0.0, height, 0.0])  # Orb puts the trees near the middle of the scene
    r, used = None, 0
    for _ in range(rounds):
        lines = []
        for view, mask in zip(tree.views, tree.masks):
            start, depth = pixel(conv, view, c)
            if depth <= 0.05:
                continue
            p = across(conv, view, c)
            run = mask_run(mask, start, p)
            if run is None or run[2]:
                continue
            e1, e2 = start + run[0] * p, start + run[1] * p
            cam = view["position"][[0, 2]]
            d1, d2 = ray(conv, view, e1)[[0, 2]], ray(conv, view, e2)[[0, 2]]
            d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
            inside = cam + (d1 + d2) / np.linalg.norm(d1 + d2)  # a point between the two lines, on the trunk side
            for d in (d1, d2):
                n = np.array([-d[1], d[0]])
                lines.append((cam, d, np.sign(n @ (inside - cam))))
        if len(lines) < 4:
            return None
        cx, cz, r = fit_circle(lines)
        c = np.array([cx, height, cz])
        used = len(lines) // 2
    return c[0], c[2], r, used


def width_and_shift(tree, conv, height):
    """Per view: mask width / true width, and the shift of the mask's middle from the true middle (cm at the trunk)."""
    k = int(np.argmin(np.abs(tree.centres[:, 1] - height)))
    centre, ring = tree.centres[k], tree.rings[k]
    out = []
    for view, mask in zip(tree.views, tree.masks):
        start, depth = pixel(conv, view, centre)
        if depth <= 0.05:
            continue
        p = across(conv, view, centre)
        u, v, _ = conv.project(ring, view)
        along = (np.stack([u, v], axis=1) - start) @ p
        true_from, true_to = along.min(), along.max()
        run = mask_run(mask, start, p)
        if run is None or run[2]:
            continue
        cm_per_px = 100 * depth / view["fx"]
        out.append({"width_ratio": (run[1] - run[0]) / (true_to - true_from),
                    "shift_cm": ((run[0] + run[1]) / 2 - (true_from + true_to) / 2) * cm_per_px})
    return out


def top_of_photo(tree, conv):
    """Where world 'up' points in the photos: 'top', 'left', 'right' or 'bottom' (the most common over the views)."""
    names = []
    for view in tree.views:
        p = across(conv, view, tree.centres[int(np.argmin(np.abs(tree.centres[:, 1])))])
        up = np.array([p[1], -p[0]])  # across turned back: the image direction of world up
        names.append(["right", "bottom", "left", "top"][int(np.round(np.arctan2(up[1], up[0]) / (np.pi / 2))) % 4])
    return max(set(names), key=names.count)


def stats(errors):
    e = np.abs(np.asarray(errors))
    return {"trees": len(e), "mae_cm": float(e.mean()), "rmse_cm": float(np.sqrt((e ** 2).mean())),
            "within_3cm_pct": float(100 * (e <= 3).mean()), "bias_cm": float(np.mean(errors))}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tar", required=True, help="Orb's .tar file")
    p.add_argument("--trees", required=True, help="Trees.json taken out of the .tar")
    p.add_argument("--first", type=int, default=None, help="only the first N trees (default: all)")
    p.add_argument("--out", default=os.path.expanduser("~/mask_geometry"))
    p.add_argument("--index", default=None, help="the .tar index (default: the one check_projection.py saved)")
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    with open(args.trees) as f:
        elements = json.load(f)["Elements"]
    numbers = range(len(elements) if args.first is None else min(args.first, len(elements)))
    cache = args.index or os.path.join(os.path.expanduser("~/projection_check"), os.path.basename(args.tar) + ".index.json")
    index = tar_index(args.tar, cache)

    rows, ratios, shifts, tops = [], [], [], {}
    for n in numbers:
        tree = Tree(n, elements[n])
        files = read_files(args.tar, index, [v["TrunkMask"] for v in tree.views])
        tree.masks = [load_mask(files[v["TrunkMask"]], v) for v in tree.views]
        height = elements[n]["GroundLevel"] + 1.3  # breast height
        ws = width_and_shift(tree, ORB_CAMERA, height)
        top = top_of_photo(tree, ORB_CAMERA)
        tops[top] = tops.get(top, 0) + 1
        fit = dbh_from_masks(tree, ORB_CAMERA, height)
        true_cm = 100 * elements[n]["DBH"]
        row = {"tree_id": f"tree_{n}", "species": elements[n]["Species"], "true_dbh_cm": round(true_cm, 2),
               "mask_dbh_cm": round(200 * fit[2], 2) if fit else "", "error_cm": round(200 * fit[2] - true_cm, 2) if fit else "",
               "views_used": fit[3] if fit else 0,
               "width_ratio": round(float(np.median([w["width_ratio"] for w in ws])), 3) if ws else "",
               "shift_cm": round(float(np.median([abs(w["shift_cm"]) for w in ws])), 2) if ws else "",
               "top_of_photo_points": top}
        rows.append(row)
        ratios += [w["width_ratio"] for w in ws]
        shifts += [abs(w["shift_cm"]) for w in ws]
        if n % 100 == 0:
            print(f"  {n + 1} of {len(numbers)} trees done", flush=True)

    if not ratios:
        sys.exit("no mask could be measured; check the camera reading with scripts/check_projection.py")
    with open(os.path.join(args.out, "mask_geometry.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fitted = [r for r in rows if r["error_cm"] != ""]
    groups = {}
    for r in fitted:
        groups.setdefault(size_group(r["true_dbh_cm"]), []).append(r)
    order = [size_group(x) for x in (0, 20, 30, 40, 50)]
    ratio_by_size = {}
    for r in rows:
        if r["width_ratio"] != "":
            ratio_by_size.setdefault(size_group(r["true_dbh_cm"]), []).append(r["width_ratio"])
    guess = float(np.mean([r["true_dbh_cm"] for r in fitted])) if fitted else 0.0
    summary = {
        "trees": len(rows), "trees_fitted": len(fitted),
        "top_of_photo_points": tops,
        "width_ratio": {"median": float(np.median(ratios)), "p10": float(np.percentile(ratios, 10)),
                        "p90": float(np.percentile(ratios, 90)), "views": len(ratios)},
        "width_ratio_by_size": {g: float(np.median(ratio_by_size[g])) for g in order if g in ratio_by_size},
        "shift_cm": {"median": float(np.median(shifts)), "p90": float(np.percentile(shifts, 90))},
        "dbh_from_masks": stats([r["error_cm"] for r in fitted]),
        "dbh_from_masks_by_size": {g: stats([r["error_cm"] for r in groups[g]]) for g in order if g in groups},
        "guess_average": {"guess_dbh_cm": guess, **stats([guess - r["true_dbh_cm"] for r in fitted])},
    }
    with open(os.path.join(args.out, "mask_geometry.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"\n{len(rows)} trees, {len(fitted)} measured from their masks.")
    print("Top of the photos points to: " + ", ".join(f"{k} {v} trees" for k, v in tops.items()))
    wr = summary["width_ratio"]
    print(f"Mask width / true trunk width at breast height: median {wr['median']:.3f} "
          f"(10% of views below {wr['p10']:.3f}, 10% above {wr['p90']:.3f}; {wr['views']} views)")
    print("  by tree size: " + ", ".join(f"{g} {v:.3f}" for g, v in summary["width_ratio_by_size"].items()))
    print(f"Shift of the mask from the drawn trunk: median {summary['shift_cm']['median']:.1f} cm, "
          f"90% of views below {summary['shift_cm']['p90']:.1f} cm (camera noise)")
    d, g = summary["dbh_from_masks"], summary["guess_average"]
    print(f"\nDBH from the masks by geometry: MAE {d['mae_cm']:.2f} cm, RMSE {d['rmse_cm']:.2f} cm, "
          f"within 3 cm {d['within_3cm_pct']:.0f}%, bias {d['bias_cm']:+.2f} cm")
    print(f"Guessing the average ({g['guess_dbh_cm']:.1f} cm): MAE {g['mae_cm']:.2f} cm, within 3 cm {g['within_3cm_pct']:.0f}%")
    for name, s in summary["dbh_from_masks_by_size"].items():
        print(f"  {name:<16} {s['trees']:>4} trees  MAE {s['mae_cm']:5.2f} cm  within 3 cm {s['within_3cm_pct']:3.0f}%  "
              f"bias {s['bias_cm']:+.2f} cm")
    print(f"\nResults in {args.out}")
    return summary


if __name__ == "__main__":
    main()
