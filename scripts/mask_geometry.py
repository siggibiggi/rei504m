"""How good can a DBH from Orb's trunk masks be? (Orb's new dataset, 22 October 2026)

For every tree, at breast height, in each of the 7 photos:
  1. width: how wide Orb's mask is, against the true trunk drawn with the camera (ratio 1.00 = same),
  2. shift: how far the mask's middle is from the drawn trunk's middle, in cm at the trunk
     (Trees.json has slightly wrong camera positions on purpose, the photos were made with the true ones),
  3. DBH from the masks alone, by geometry: in each photo the two trunk edges at breast height are two
     lines from the camera that just touch the trunk; the one circle that touches all of them is the trunk.
     No training and no true circles are used for this; the true DBH only scores it. The fit gives the whole
     circle at breast height, so its centre is scored too (how far from the true centre, next to the point
     where the cameras look); Jón suggested on 26 October to learn the 3D circle, not only the diameter.
  4. the same DBH, but with the trunk's true position given. This is only a check: it shows how much of
     the error in 3 comes from the masks and how much from the camera noise, because the 7 photos span
     only about 30 degrees, so distance and thickness are hard to tell apart.
Also which way the top of the photos points (Orb's photos are turned about 90 degrees).
Trees with two stems are marked and left out of the main numbers, as in the training split.

Only the masks are read (about 20 KB each), so all trees take a few minutes on a login node:
  python scripts/mask_geometry.py --tar /p/project1/training2654/orb/dataset_oct21.tar \
      --trees $GROUP_DIR/raw/orb_oct21/Saved/dataset_oct21/Trees.json
Results in ~/mask_geometry: one row per tree in mask_geometry.csv (written as it goes), the summary in
mask_geometry.json. A tree that cannot be read is noted in the 'problem' column and the run goes on.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from check_projection import Convention, Tree, load_mask, read_files, rings, tar_index

X, Y, Z = np.eye(3)
# How Orb's camera numbers must be read, found by scripts/check_projection.py on 22 October 2026 (trees 0, 1, 2:
# IoU 0.97, 0.82, 0.84, clear winner; printed as "quaternion x,y,z read as yxz with signs --+").
# In words: an OpenGL camera (looks along its -Z, X right, Y up); the quaternion (W, -Y, -X, Z) is the
# camera-to-world rotation, which is the same as (W, Y, X, -Z) read as world-to-camera.
ORB_CAMERA = Convention(((1, 0, 2), (-1, -1, 1)), (-Z, X, -Y))
# Orb's dataset_5nov (Sprint 4) also has trees photographed in landscape, and their cameras are written another
# way: ORB_CAMERA stays right for the portrait (sideways) photos, but on landscape photos the quaternion read as
# written with the sign of x flipped fits (check_projection.py per kind of photo, 3 trees each: portrait IoU 0.973
# with ORB_CAMERA, landscape IoU 0.942 and 0.941 with this one; DBH from Orb's masks, 60 trees per kind: portrait
# 0.20 cm, landscape 0.15 and 0.25 cm, see the Sprint 4 evidence). The reading is chosen per tree: camera_for().
LANDSCAPE_CAMERA = Convention(((0, 1, 2), (-1, 1, 1)), (-Z, X, -Y))
SIZE_EDGES_CM = (15, 25, 35, 45)  # the same DBH groups as scripts/evaluate.py
MULTI_STEM_JUMP = 0.3  # metres sideways between neighbouring circles; the same rule as src/create_split.py
MIN_VIEWS = 4          # fewer photos with a usable mask: no DBH
MAX_RESIDUAL_CM = 3.0  # a photo whose edge lines miss the fitted circle by more than this is dropped (one at a time)


def size_group(dbh_cm, edges=SIZE_EDGES_CM):
    if dbh_cm < edges[0]:
        return f"under {edges[0]} cm"
    for low, high in zip(edges, edges[1:]):
        if dbh_cm < high:
            return f"{low} to {high} cm"
    return f"{edges[-1]} cm and over"


def check_camera_reading(path):
    """Warns if check_projection.py found a different camera reading than ORB_CAMERA (for example on new data)."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        best = json.load(f).get("best")
    if best and best != ORB_CAMERA.describe():
        print(f"WARNING: check_projection.py found another camera reading:\n  {best}\n"
              f"this script uses:\n  {ORB_CAMERA.describe()}\n", flush=True)


def upright_scores(views):
    """How well each reading turns the cameras upright, 1.0 = perfectly: (portrait, landscape).

    Portrait trees read with ORB_CAMERA have image right pointing straight down in the world; landscape trees read
    with LANDSCAPE_CAMERA have image down pointing straight down. Read the other way, both score about 0.
    """
    portrait = float(np.mean([-(ORB_CAMERA.rotation(v) @ ORB_CAMERA.r)[1] for v in views]))
    landscape = float(np.mean([-(LANDSCAPE_CAMERA.rotation(v) @ LANDSCAPE_CAMERA.d)[1] for v in views]))
    return portrait, landscape


def camera_for(tree):
    """The camera reading for one tree: ORB_CAMERA for a portrait tree, LANDSCAPE_CAMERA for a landscape tree.

    `tree` is a Tree or a Trees.json element. All of Orb's datasets before dataset_5nov are portrait, so for them
    this is always ORB_CAMERA, as before.
    """
    views = tree.views if hasattr(tree, "views") else tree["Views"]
    portrait, landscape = upright_scores(views)
    return ORB_CAMERA if portrait >= landscape else LANDSCAPE_CAMERA


def is_multi_stem(tree):
    jumps = np.linalg.norm(np.diff(tree.centres[:, [0, 2]], axis=0), axis=1)
    return bool(len(jumps) and jumps.max() > MULTI_STEM_JUMP)


def pixel(conv, view, point):
    u, v, depth = conv.project(np.asarray(point, dtype=float)[None], view)
    return np.array([u[0], v[0]]), depth[0]


def across(conv, view, point):
    """Unit direction in the photo across the trunk at `point` (the trunk is taken as upright in the world)."""
    a, _ = pixel(conv, view, point)
    b, _ = pixel(conv, view, np.asarray(point) + 0.05 * Y)
    along = (b - a) / np.linalg.norm(b - a)
    return np.array([-along[1], along[0]])


def mask_run(mask, start, direction, half_len=1500, step=0.5, max_gap_px=2):
    """The stretch of mask on the line through `start` along `direction`: the one containing start, else the nearest.

    Holes of up to max_gap_px pixels inside the mask are closed. Returns (from, to, clipped) in pixels along the
    line (0 = start), or None. clipped=True if the stretch touches the edge of the photo or of the line.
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
    cut = np.flatnonzero(np.diff(idx) > 1 + max_gap_px / step)
    starts, ends = np.r_[idx[0], idx[cut + 1]], np.r_[idx[cut], idx[-1]]
    zero = len(t) // 2
    gap = np.where((starts <= zero) & (ends >= zero), 0, np.minimum(abs(starts - zero), abs(ends - zero)))
    k = int(np.argmin(gap))
    a, b = starts[k], ends[k]
    clipped = a == 0 or b == len(t) - 1 or not (inside[max(a - 2, 0)] and inside[min(b + 2, len(t) - 1)])
    return t[a] - step / 2, t[b] + step / 2, bool(clipped)


def ray(conv, view, px):
    """World direction from the camera through a pixel."""
    cam = conv.f + (px[0] - view["cx"]) / view["fx"] * conv.r + (px[1] - view["cy"]) / view["fy"] * conv.d
    d = conv.rotation(view) @ cam
    return d / np.linalg.norm(d)


def edge_lines(conv, view, mask, point):
    """The two trunk edges at `point` in one photo, as lines on the ground plane: (camera x,z, direction x,z) twice."""
    start, depth = pixel(conv, view, point)
    if depth <= 0.05:
        return None
    p = across(conv, view, point)
    run = mask_run(mask, start, p)
    if run is None or run[2]:
        return None
    cam = view["position"][[0, 2]]
    out = []
    for e in (start + run[0] * p, start + run[1] * p):
        d = ray(conv, view, e)[[0, 2]]
        out.append((cam, d / np.linalg.norm(d)))
    return out


def fit_circle(lines):
    """Circle (centre x, centre z, radius) touching tangent lines on the ground plane, by least squares.

    lines: (camera x,z, direction x,z, side), side = +1 or -1 for the side of the line the trunk is on.
    Each line gives n . c - side * r = n . p, with n the line's normal. Also returns each line's miss (m).
    """
    A = np.array([[-d[1], d[0], -side] for p, d, side in lines])
    b = np.array([np.array([-d[1], d[0]]) @ p for p, d, side in lines])
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return sol[0], sol[1], sol[2], A @ sol - b


def start_point(tree, conv, height):
    """Where the cameras' viewing directions cross on the ground plane: a first guess of the trunk position."""
    A, b = np.zeros((2, 2)), np.zeros(2)
    for view in tree.views:
        d = (conv.rotation(view) @ conv.f)[[0, 2]]
        d /= np.linalg.norm(d)
        P = np.eye(2) - np.outer(d, d)
        A += P
        b += P @ view["position"][[0, 2]]
    try:
        x = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        x = np.zeros(2)
    return np.array([x[0], height, x[1]]) if np.all(np.isfinite(x)) else np.array([0.0, height, 0.0])


def breast_strip_box(view, conv, point, small_hw, full_hw, strip_width):
    """(r0, r1, c0, c1) box in a `small_hw = (H, W)` photo around breast height `point`, from camera geometry only."""
    from seg_model import strip_box
    h, w = small_hw
    h_full, w_full = full_hw
    px, depth = pixel(conv, view, point)
    p = across(conv, view, point)
    sideways = bool(abs(p[1]) >= abs(p[0]))
    if depth <= 0.05 or not np.all(np.isfinite(px)):
        return strip_box(h, w, strip_width, center=None, sideways=sideways)
    center = px[0] * (w / w_full) if sideways else px[1] * (h / h_full)
    return strip_box(h, w, strip_width, center=center, sideways=sideways)


def tree_strip_boxes(tree, conv, height, small_hw, full_hw, strip_width):
    """Breast-height strip boxes for all 7 views of `tree`, using only where the cameras look (`start_point`)."""
    point = start_point(tree, conv, height)
    return [breast_strip_box(v, conv, point, small_hw, full_hw, strip_width) for v in tree.views]


def dbh_from_masks(tree, conv, height, rounds=3):
    """Trunk circle at `height` from the masks and cameras only.

    Returns {cx, cz, r, views, dropped, residual_cm}, or {"failed": reason} when fewer than MIN_VIEWS photos
    give two trunk edges or the fit gives no positive radius (stems of about 1 cm, smaller than the camera
    noise). In each round the edges are measured where the trunk was found in the round before.
    """
    c, result = start_point(tree, conv, height), None
    for _ in range(rounds):
        per_view = {}
        for k, (view, mask) in enumerate(zip(tree.views, tree.masks)):
            if mask is None:
                continue
            pair = edge_lines(conv, view, mask, c)
            if pair is None:
                continue
            (p, d1), (_, d2) = pair
            # the trunk is between the two lines; for each line, the side the other line's direction points to
            per_view[k] = [(p, d1, np.sign(np.array([-d1[1], d1[0]]) @ d2)),
                           (p, d2, np.sign(np.array([-d2[1], d2[0]]) @ d1))]
        dropped = 0
        while len(per_view) >= MIN_VIEWS:
            cx, cz, r, miss = fit_circle([line for pair in per_view.values() for line in pair])
            worst = {k: max(abs(miss[2 * i]), abs(miss[2 * i + 1])) for i, k in enumerate(per_view)}
            k_worst = max(worst, key=worst.get)
            if 100 * worst[k_worst] <= MAX_RESIDUAL_CM or len(per_view) == MIN_VIEWS:
                break
            del per_view[k_worst]
            dropped += 1
        if len(per_view) < MIN_VIEWS:
            return {"failed": f"no DBH: only {len(per_view)} photos give two trunk edges (need {MIN_VIEWS})"}
        if not r > 0:
            return {"failed": "no DBH: the fit gives no positive radius"}
        c = np.array([cx, height, cz])
        result = {"cx": cx, "cz": cz, "r": r, "views": len(per_view), "dropped": dropped,
                  "residual_cm": float(100 * np.sqrt(np.mean(miss ** 2)))}
    return result


def fallback_dbh(tree, conv, height):
    """DBH when the circle fit fails (stems of about 1 cm, smaller than the camera noise).

    Seen from the point where the cameras look, the trunk's edges in each photo make an angle; a circle
    seen under that angle from that distance has r = distance x sin(angle / 2). Median over the photos,
    in metres, or None if no photo shows two edges.
    """
    c = start_point(tree, conv, height)
    radii = []
    for view, mask in zip(tree.views, tree.masks):
        if mask is None:
            continue
        pair = edge_lines(conv, view, mask, c)
        if pair is None:
            continue
        (p, d1), (_, d2) = pair
        angle = np.arccos(np.clip(d1 @ d2, -1, 1))
        radii.append(np.linalg.norm(c[[0, 2]] - p) * np.sin(angle / 2))
    return float(np.median(radii)) if radii else None


def measure_circle(tree, conv, height):
    """The trunk circle at `height` from the masks: (dbh_cm or None, 'fit' / 'fallback' / '', centre x, z in m).

    The DBH comes from the circle fit, else the fallback. The centre comes from the circle fit; when the fit
    fails it is the point where the cameras look (where the fit starts), so every tree gets a centre.
    """
    fit = dbh_from_masks(tree, conv, height)
    if "failed" not in fit:
        return 200 * fit["r"], "fit", np.array([fit["cx"], fit["cz"]])
    aim = start_point(tree, conv, height)[[0, 2]]
    r = fallback_dbh(tree, conv, height)
    return (200 * r, "fallback", aim) if r is not None else (None, "", aim)


def measure_dbh(tree, conv, height):
    """DBH in cm from the masks: the circle fit, else the fallback. Returns (dbh_cm or None, 'fit' / 'fallback' / '')."""
    dbh, how, _ = measure_circle(tree, conv, height)
    return dbh, how


TRUNK_HEIGHTS = (0.7, 1.0, 1.3, 1.6, 1.9)  # metres above the ground where the 3D trunk is measured


def trunk_from_masks(tree, conv, ground, heights=TRUNK_HEIGHTS):
    """The 3D trunk from the masks and cameras only: a straight trunk that may lean and taper.

    A circle is fitted at each height (as for the DBH); circles whose radius is far from the others are left
    out, then a line through the rest gives the centre and the radius at any height. With one circle the trunk
    is upright and even; with none, the fallback radius at breast height around the point where the cameras
    look. Returns {centre: (x, z) at breast height, lean: (dx, dz) per metre up, r, taper: dr per metre up,
    circles, how: 'line' / 'one circle' / 'fallback'} or None. The true circles of Trees.json are never used.
    """
    breast = ground + 1.3
    found = []
    for h in heights:
        fit = dbh_from_masks(tree, conv, ground + h)
        if "failed" not in fit:
            found.append((ground + h, fit["cx"], fit["cz"], fit["r"]))
    if found:
        r_mid = float(np.median([f[3] for f in found]))
        found = [f for f in found if abs(f[3] - r_mid) <= 0.3 * r_mid + 0.01]  # a branch or a wrong edge
    if len(found) >= 2:
        f = np.array(found)
        A = np.stack([np.ones(len(f)), f[:, 0] - breast], axis=1)
        (x0, dx), (z0, dz), (r0, dr) = (np.linalg.lstsq(A, f[:, k], rcond=None)[0] for k in (1, 2, 3))
        # circles only 1.2 m apart: keep the lean and the taper within what trunks do, for the drawing far away
        # (a trunk gets thinner going up, at most a little wider where it meets the roots)
        dx, dz, dr = np.clip(dx, -0.5, 0.5), np.clip(dz, -0.5, 0.5), np.clip(dr, -0.05, 0.01)
        return {"centre": (x0, z0), "lean": (dx, dz), "r": r0, "taper": dr, "circles": len(f), "how": "line"}
    if len(found) == 1:
        _, x0, z0, r0 = found[0]
        return {"centre": (x0, z0), "lean": (0.0, 0.0), "r": r0, "taper": 0.0, "circles": 1, "how": "one circle"}
    r0 = fallback_dbh(tree, conv, breast)
    if r0 is None:
        return None
    aim = start_point(tree, conv, breast)
    return {"centre": (aim[0], aim[2]), "lean": (0.0, 0.0), "r": r0, "taper": 0.0, "circles": 0, "how": "fallback"}


def trunk_circles(trunk, ground, low=-0.5, high=4.0, step=0.1):
    """Centres, normals and radii of the 3D trunk from trunk_from_masks, every `step` metres between the heights."""
    breast = ground + 1.3
    ys = ground + np.arange(low, high + step / 2, step)
    (x0, z0), (dx, dz) = trunk["centre"], trunk["lean"]
    centres = np.stack([x0 + dx * (ys - breast), ys, z0 + dz * (ys - breast)], axis=1)
    axis = np.array([dx, 1.0, dz]) / np.linalg.norm([dx, 1.0, dz])
    radii = np.clip(trunk["r"] + trunk["taper"] * (ys - breast), 0.002, None)
    return centres, np.tile(axis, (len(ys), 1)), radii


def true_centre(tree, height):
    """The true trunk centre (x, z) at `height`, between the two nearest circles of Trees.json."""
    order = np.argsort(tree.centres[:, 1])
    y = tree.centres[order, 1]
    return np.array([np.interp(height, y, tree.centres[order, 0]), np.interp(height, y, tree.centres[order, 2])])


def centre_error_cm(tree, centre, height):
    """How far a found centre (x, z) is from the true trunk centre at `height`, in cm on the ground plane."""
    return float(100 * np.linalg.norm(np.asarray(centre, dtype=float) - true_centre(tree, height)))


def measure_views(tree, conv, height):
    """Per photo, at the true breast-height circle: mask width / true width, shift of the mask's middle (cm),
    and the radius the mask gives when the trunk's true position is known (the check in point 4)."""
    k = int(np.argmin(np.abs(tree.centres[:, 1] - height)))
    centre = tree.centres[k]
    ring = rings(centre[None], tree.normals[k][None], tree.radii[k:k + 1], n=360)[0]  # dense: exact width
    out = []
    for view, mask in zip(tree.views, tree.masks):
        if mask is None:
            continue
        start, depth = pixel(conv, view, centre)
        if depth <= 0.05:
            continue
        p = across(conv, view, centre)
        u, v, _ = conv.project(ring, view)
        along = (np.stack([u, v], axis=1) - start) @ p
        run = mask_run(mask, start, p)
        if run is None or run[2]:
            continue
        cam = view["position"][[0, 2]]
        d1, d2 = (ray(conv, view, start + s * p)[[0, 2]] for s in run[:2])
        angle = np.arccos(np.clip(d1 @ d2 / np.linalg.norm(d1) / np.linalg.norm(d2), -1, 1))
        out.append({"width_ratio": (run[1] - run[0]) / (along.max() - along.min()),
                    "shift_cm": ((run[0] + run[1]) / 2 - (along.min() + along.max()) / 2) * 100 * depth / view["fx"],
                    "oracle_r": np.linalg.norm(centre[[0, 2]] - cam) * np.sin(angle / 2)})
    return out


def top_of_photo(tree, conv, height):
    """Where world 'up' points in the photos: 'top', 'left', 'right' or 'bottom' (the most common over the views)."""
    point = tree.centres[int(np.argmin(np.abs(tree.centres[:, 1] - height)))]
    names = []
    for view in tree.views:
        p = across(conv, view, point)
        up = np.array([p[1], -p[0]])  # 'across' turned back: the image direction of world up (image y points down)
        names.append(["right", "bottom", "left", "top"][int(np.round(np.arctan2(up[1], up[0]) / (np.pi / 2))) % 4])
    return max(sorted(set(names)), key=names.count)


def stats(errors):
    if not len(errors):
        return {"trees": 0}
    e = np.asarray(errors, dtype=float)
    a = np.abs(e)
    return {"trees": len(e), "mae_cm": float(a.mean()), "median_abs_cm": float(np.median(a)),
            "rmse_cm": float(np.sqrt((a ** 2).mean())), "within_3cm_pct": float(100 * (a <= 3).mean()),
            "bias_cm": float(e.mean())}


def distance_stats(distances):
    """Numbers for distances (never below 0), such as how far a found trunk centre is from the true one."""
    d = np.asarray(distances, dtype=float)
    if not len(d):
        return {"trees": 0}
    return {"trees": len(d), "mean_cm": float(d.mean()), "median_cm": float(np.median(d)),
            "p90_cm": float(np.percentile(d, 90)), "within_3cm_pct": float(100 * (d <= 3).mean())}


FIELDS = ["tree_id", "species", "true_dbh_cm", "multi_stem", "views_with_mask", "views_without_mask",
          "mask_dbh_cm", "error_cm", "centre_error_cm", "aim_centre_error_cm",
          "views_used", "views_dropped", "fit_residual_cm", "oracle_dbh_cm", "oracle_error_cm", "width_ratio",
          "shift_cm", "top_of_photo_points", "problem"]


def measure_tree(n, record, tar, index):
    tree = Tree(n, record)
    names = [v["TrunkMask"] for v in tree.views]
    files = read_files(tar, index, names, missing_ok=True)
    tree.masks = [load_mask(files[nm], v, strict=False) if nm in files else None for nm, v in zip(names, tree.views)]
    height = record["GroundLevel"] + 1.3  # breast height
    cam = camera_for(tree)
    true_cm = 100 * record["DBH"]
    row = {"tree_id": f"tree_{n}", "species": record["Species"], "true_dbh_cm": round(true_cm, 2),
           "multi_stem": is_multi_stem(tree), "views_with_mask": sum(m is not None for m in tree.masks),
           "views_without_mask": sum(m is None for m in tree.masks),
           "top_of_photo_points": top_of_photo(tree, cam, height), "problem": ""}
    one_stem = not row["multi_stem"]  # a two-stem tree's circles mix both stems, so it has no true centre
    if one_stem:  # where the cameras look, without any mask: what the centre from the masks must beat
        row["aim_centre_error_cm"] = round(centre_error_cm(tree, start_point(tree, cam, height)[[0, 2]], height), 2)
    fit = dbh_from_masks(tree, cam, height)
    if "failed" not in fit:
        row.update(mask_dbh_cm=round(200 * fit["r"], 2), error_cm=round(200 * fit["r"] - true_cm, 2),
                   views_used=fit["views"], views_dropped=fit["dropped"], fit_residual_cm=round(fit["residual_cm"], 2))
        if one_stem:
            row["centre_error_cm"] = round(centre_error_cm(tree, (fit["cx"], fit["cz"]), height), 2)
    else:
        row["problem"] = fit["failed"]
    views = measure_views(tree, cam, height)
    if views:
        oracle = 200 * float(np.median([v["oracle_r"] for v in views]))
        row.update(oracle_dbh_cm=round(oracle, 2), oracle_error_cm=round(oracle - true_cm, 2),
                   width_ratio=round(float(np.median([v["width_ratio"] for v in views])), 3),
                   shift_cm=round(float(np.median([abs(v["shift_cm"]) for v in views])), 2))
    return row, views


def summarise(rows, ratios, shifts):
    single = [r for r in rows if not r.get("multi_stem") and r.get("error_cm", "") != ""]
    multi = [r for r in rows if r.get("multi_stem") and r.get("error_cm", "") != ""]
    order = [size_group(x) for x in (0, 20, 30, 40, 50)]
    by_size, ratio_by_size = {}, {}
    for r in single:
        by_size.setdefault(size_group(r["true_dbh_cm"]), []).append(r)
    for r in rows:
        if not r.get("multi_stem") and r.get("width_ratio", "") != "":
            ratio_by_size.setdefault(size_group(r["true_dbh_cm"]), []).append(r["width_ratio"])
    guess = float(np.mean([r["true_dbh_cm"] for r in single])) if single else 0.0
    oracle = [r["oracle_error_cm"] for r in single if r.get("oracle_error_cm", "") != ""]
    return {
        "trees": len(rows), "single_stem_measured": len(single), "multi_stem_measured": len(multi),
        "problems": sum(1 for r in rows if r.get("problem")),
        "photos_without_mask": sum(r.get("views_without_mask", 0) for r in rows),
        "trees_with_empty_or_missing_masks": [r["tree_id"] for r in rows if r.get("views_without_mask")],
        "top_of_photo_points": {k: sum(1 for r in rows if r.get("top_of_photo_points") == k)
                                for k in sorted({r.get("top_of_photo_points") for r in rows} - {None, ""})},
        "width_ratio": {"median": float(np.median(ratios)), "p10": float(np.percentile(ratios, 10)),
                        "p90": float(np.percentile(ratios, 90)), "views": len(ratios)} if ratios else {},
        "width_ratio_by_size": {g: float(np.median(ratio_by_size[g])) for g in order if g in ratio_by_size},
        "shift_cm": {"median": float(np.median(shifts)), "p90": float(np.percentile(shifts, 90))} if shifts else {},
        "dbh_from_masks": stats([r["error_cm"] for r in single]),
        "dbh_from_masks_by_size": {g: stats([r["error_cm"] for r in by_size[g]]) for g in order if g in by_size},
        "dbh_with_true_position": stats(oracle),
        # the same trees as dbh_from_masks, so the two centres are compared on the same trees
        "centre_from_masks": distance_stats([r["centre_error_cm"] for r in single]),
        "centre_where_cameras_look": distance_stats([r["aim_centre_error_cm"] for r in single]),
        "multi_stem_dbh_from_masks": stats([r["error_cm"] for r in multi]),
        "guess_average": {"guess_dbh_cm": guess, **stats([guess - r["true_dbh_cm"] for r in single])},
    }


def report(s, out):
    print(f"\n{s['trees']} trees: {s['single_stem_measured']} one-stem trees measured from their masks, "
          f"{s['multi_stem_measured']} two-stem trees kept apart, {s['problems']} with a problem (see the CSV).")
    bad = s["trees_with_empty_or_missing_masks"]
    if bad:
        print(f"Photos with an empty or missing mask: {s['photos_without_mask']}, in {len(bad)} trees: "
              + ", ".join(bad[:15]) + (" ..." if len(bad) > 15 else ""))
    print("Top of the photos points to: " + ", ".join(f"{k} ({v} trees)" for k, v in s["top_of_photo_points"].items()))
    if s["width_ratio"]:
        w = s["width_ratio"]
        print(f"Mask width / true trunk width at breast height: median {w['median']:.3f} "
              f"(10% of photos below {w['p10']:.3f}, 10% above {w['p90']:.3f}; {w['views']} photos)")
        print("  by tree size: " + ", ".join(f"{g} {v:.3f}" for g, v in s["width_ratio_by_size"].items()))
        print(f"Shift of the mask from the drawn trunk: median {s['shift_cm']['median']:.1f} cm, "
              f"90% of photos below {s['shift_cm']['p90']:.1f} cm (camera noise)")

    def line(name, x):
        if not x.get("trees"):
            return f"{name}: no trees"
        return (f"{name}: MAE {x['mae_cm']:.2f} cm (median {x['median_abs_cm']:.2f}), RMSE {x['rmse_cm']:.2f} cm, "
                f"within 3 cm {x['within_3cm_pct']:.0f}%, bias {x['bias_cm']:+.2f} cm ({x['trees']} trees)")
    print("\n" + line("DBH from the masks by geometry", s["dbh_from_masks"]))
    for g, x in s["dbh_from_masks_by_size"].items():
        print("  " + line(g, x))
    print(line("Same, but with the true trunk position (check only)", s["dbh_with_true_position"]))
    for name, x in (("Trunk centre at breast height from the masks", s["centre_from_masks"]),
                    ("  where the cameras look (no masks, to compare)", s["centre_where_cameras_look"])):
        if x.get("trees"):
            print(f"{name}: {x['median_cm']:.2f} cm from the true centre (median; mean {x['mean_cm']:.2f}, "
                  f"90% below {x['p90_cm']:.2f}), within 3 cm {x['within_3cm_pct']:.0f}% ({x['trees']} trees)")
    print(line("Two-stem trees, from the masks", s["multi_stem_dbh_from_masks"]))
    g = s["guess_average"]
    if g.get("trees"):
        print(f"Guessing the average ({g['guess_dbh_cm']:.1f} cm): MAE {g['mae_cm']:.2f} cm, within 3 cm {g['within_3cm_pct']:.0f}%")
    print(f"\nResults in {out}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tar", required=True, help="Orb's .tar file")
    p.add_argument("--trees", required=True, help="Trees.json taken out of the .tar")
    p.add_argument("--first", type=int, default=None, help="only the first N trees (default: all)")
    p.add_argument("--out", default=os.path.expanduser("~/mask_geometry"))
    p.add_argument("--index", default=None, help="the .tar index (default: the one check_projection.py saved)")
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    check_dir = os.path.expanduser("~/projection_check")
    check_camera_reading(os.path.join(check_dir, "projection_check.json"))

    with open(args.trees) as f:
        elements = json.load(f)["Elements"]
    count = len(elements) if args.first is None else min(args.first, len(elements))
    index = tar_index(args.tar, args.index or os.path.join(check_dir, os.path.basename(args.tar) + ".index.json"))

    rows, ratios, shifts = [], [], []
    with open(os.path.join(args.out, "mask_geometry.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for n in range(count):
            try:
                row, views = measure_tree(n, elements[n], args.tar, index)
            except (Exception, SystemExit) as e:  # one bad tree must not stop the other 859
                row, views = {"tree_id": f"tree_{n}", "species": elements[n].get("Species", ""),
                              "true_dbh_cm": round(100 * elements[n].get("DBH", 0), 2), "problem": repr(e)}, []
            writer.writerow(row)
            f.flush()
            rows.append(row)
            if not row.get("multi_stem"):
                ratios += [v["width_ratio"] for v in views]
                shifts += [abs(v["shift_cm"]) for v in views]
            if (n + 1) % 100 == 0:
                print(f"  {n + 1} of {count} trees done", flush=True)

    summary = summarise(rows, ratios, shifts)
    with open(os.path.join(args.out, "mask_geometry.json"), "w") as f:
        json.dump(summary, f, indent=1)
    report(summary, args.out)
    return summary


if __name__ == "__main__":
    main()
