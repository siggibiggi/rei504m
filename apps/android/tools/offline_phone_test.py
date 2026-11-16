"""The phone app's measuring steps, run on a PC on real photos with known DBH (Orb's Haukadalur trees).

Uses the app's own ONNX models and copies its Kotlin steps:
  strip    TrunkAnalyzer.analyze: photo scaled to fx 320, the 96 px strip at the centre column, trunk run nearest the
           centre row in the 17 middle columns, sub-pixel edges, runs off the median dropped, >= 5 runs, angle a
  quick    DistanceEstimator.distance: photo scaled to fx 320, centred and padded to 448 x 336, whole-photo trunk
           mask, distance D; DBH = 2 D sin(a/2)
The walk-around circle cannot be tested here (Haukadalur has only 2 posed photos per tree, a few degrees apart).
Per tree: median of the photos that give a number (the app takes the median of its last estimates).

Usage: python tools/offline_phone_test.py <folder with Trees.json and images/> <assets folder> [out folder]
"""
import csv
import json
import math
import os
import statistics
import sys

import cv2
import numpy as np
import onnxruntime as ort

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
STRIP, TRAINED_FX = 96, 320.0
H, W = 336, 448


def norm(img):
    return ((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def trunk_run(col, near):
    """TrunkMath.trunkRun on one column (bool array): the run containing `near`, else the nearest; None if it
    touches the photo's edge."""
    best, best_gap, r, h = None, 1 << 30, 0, len(col)
    while r < h:
        if not col[r]:
            r += 1
            continue
        start = r
        while r < h and col[r]:
            r += 1
        gap = 0 if start <= near < r else (start - near if near < start else near - (r - 1))
        if gap < best_gap:
            best_gap, best = gap, (start, r)
    if best is None or best[0] == 0 or best[1] == h:
        return None
    return best


def sub_pixel(logit_col, run):
    def cross(o, i):
        lo, li = float(logit_col[o]), float(logit_col[i])
        f = min(max(-lo / (li - lo), 0.0), 1.0) if li != lo else 0.5
        return o + 0.5 + f * (i - o)
    top, bottom = run
    return cross(top - 1, top), cross(bottom, bottom - 1)


def strip_angle(sess, img, fx, fy, cx, cy):
    """TrunkAnalyzer.analyze up to the angle. Returns (angle, message, strip mask, c0, scale)."""
    scale = TRAINED_FX / fx
    h, w = img.shape[:2]
    sw, sh = round(w * scale), round(h * scale)
    c0 = min(max(round(cx * scale) - STRIP // 2, 0), sw - STRIP)
    ys = np.clip(((np.arange(sh) + 0.5) / scale).astype(int), 0, h - 1)
    xs = np.clip(((c0 + np.arange(STRIP) + 0.5) / scale).astype(int), 0, w - 1)
    logits = sess.run(None, {"photo": norm(img[ys][:, xs])})[0][0, 0]
    mask = logits > 0
    near = round(cy * scale)
    runs = []
    for col in range(STRIP // 2 - 8, STRIP // 2 + 9):
        run = trunk_run(mask[:, col], near)
        if run:
            runs.append(sub_pixel(logits[:, col], run))
    if len(runs) >= 3:  # consistentRuns
        mid = statistics.median([(a + b) / 2 for a, b in runs])
        runs = [r for r in runs if abs((r[0] + r[1]) / 2 - mid) <= 4.0]
    if len(runs) < 5:
        return None, ("edge outside" if mask.any() else "no trunk"), mask, c0, scale
    top = statistics.median([r[0] for r in runs]) / scale
    bottom = statistics.median([r[1] for r in runs]) / scale
    u = (c0 + STRIP / 2) / scale
    a = np.array([(u - cx) / fx, (top - cy) / fy, 1.0])
    b = np.array([(u - cx) / fx, (bottom - cy) / fy, 1.0])
    angle = math.acos(min(1.0, float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))))
    if angle > math.radians(60):
        return None, "too wide", mask, c0, scale
    return angle, "", mask, c0, scale


def quick_distance(seg, dist, img, fx, fy):
    scale = TRAINED_FX / ((fx + fy) / 2)
    h, w = img.shape[:2]
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    canvas = np.zeros((1, 3, H, W), np.float32)
    vis = np.zeros((H, W), bool)
    # centre the scaled photo on the 448 x 336 canvas: cut if bigger, pad (0 = mean colour) if smaller
    ty, tx = (H - sh) // 2, (W - sw) // 2
    sy0, sx0 = max(0, -ty), max(0, -tx)
    dy0, dx0 = max(0, ty), max(0, tx)
    hh, ww = min(sh - sy0, H - dy0), min(sw - sx0, W - dx0)
    canvas[:, :, dy0:dy0 + hh, dx0:dx0 + ww] = norm(small[sy0:sy0 + hh, sx0:sx0 + ww])
    vis[dy0:dy0 + hh, dx0:dx0 + ww] = True
    logits = seg.run(None, {"photo": canvas})[0][0, 0]
    mask = ((logits > 0) & vis).astype(np.float32)
    if mask.mean() < 0.01:
        return float("nan"), mask
    x = np.concatenate([canvas, mask[None, None]], 1).astype(np.float32)
    return float(np.exp(dist.run(None, {"photo_mask": x})[0][0])), mask


def stats(errs):
    a = [abs(e) for e in errs]
    if not a:
        return "no trees"
    return (f"{len(a)} trees  MAE {statistics.mean(a):.2f} cm  median {statistics.median(a):.2f}  "
            f"within 3 cm {100 * sum(x <= 3 for x in a) / len(a):.0f}%  bias {statistics.mean(errs):+.2f}")


def main(folder, assets, out):
    os.makedirs(out, exist_ok=True)
    opts = ort.SessionOptions()
    strip = ort.InferenceSession(os.path.join(assets, "trunk_strip_light.onnx"), opts)
    seg = ort.InferenceSession(os.path.join(assets, "trunk_full.onnx"), opts)
    dist = ort.InferenceSession(os.path.join(assets, "trunk_distance.onnx"), opts)
    trees = json.load(open(os.path.join(folder, "Trees.json")))["Elements"]
    rows, views = [], []
    for n, rec in enumerate(trees):
        true_cm = 100 * rec["DBH"]
        per = []
        for k, v in enumerate(rec["Views"]):
            fx, fy, cx, cy = (float(v[q]) for q in ("fx", "fy", "cx", "cy"))
            img = cv2.cvtColor(cv2.imread(os.path.join(folder, v["Image"])), cv2.COLOR_BGR2RGB)
            angle, why, smask, c0, scale = strip_angle(strip, img, fx, fy, cx, cy)
            d, fmask = quick_distance(seg, dist, img, fx, fy)
            dbh = 200 * d * math.sin(angle / 2) if angle is not None and d == d else float("nan")
            views.append({"tree": n, "view": k, "orb_dbh_cm": round(true_cm, 2), "angle_deg": "" if angle is None
                          else round(math.degrees(angle), 2), "strip": why or "ok", "dist_m": round(d, 3),
                          "dbh_cm": "" if dbh != dbh else round(dbh, 2)})
            if dbh == dbh:
                per.append(dbh)
            if n < 6 and k == 0:  # pictures: the photo with the strip mask and the whole-photo mask
                over = img.copy()
                sm = cv2.resize(smask.astype(np.uint8), (round(STRIP / scale), img.shape[0]),
                                interpolation=cv2.INTER_NEAREST).astype(bool)
                x0 = round(c0 / scale)
                region = over[:, x0:x0 + sm.shape[1]]
                region[sm[:, :region.shape[1]]] = (0.5 * region[sm[:, :region.shape[1]]] + [0, 0, 127]).astype(np.uint8)
                cv2.rectangle(over, (x0, 0), (x0 + sm.shape[1], img.shape[0] - 1), (255, 255, 255), 2)
                fm = (cv2.resize(fmask, (W, H)) * 255).astype(np.uint8)
                cv2.imwrite(os.path.join(out, f"tree_{n}_view_0_strip.jpg"), cv2.cvtColor(over, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(out, f"tree_{n}_view_0_fullmask.png"), fm)
        dbh = statistics.median(per) if per else float("nan")
        rows.append({"tree": n, "species": rec.get("Species", ""), "orb_dbh_cm": round(true_cm, 2),
                     "phone_quick_dbh_cm": "" if dbh != dbh else round(dbh, 2), "photos": len(per),
                     "error_cm": "" if dbh != dbh else round(dbh - true_cm, 2)})
    for name, data in (("trees", rows), ("views", views)):
        with open(os.path.join(out, f"phone_offline_{name}.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    errs = [r["error_cm"] for r in rows if r["error_cm"] != ""]
    big = [r["error_cm"] for r in rows if r["error_cm"] != "" and r["orb_dbh_cm"] >= 10]
    strip_ok = sum(v["strip"] == "ok" for v in views)
    print(f"strip edges found on {strip_ok} of {len(views)} photos "
          f"({', '.join(f'{w} {sum(v[chr(115)+chr(116)+chr(114)+chr(105)+chr(112)] == w for v in views)}' for w in ('no trunk', 'edge outside', 'too wide'))})")
    print(f"trees with a number: {len(errs)} of {len(rows)}")
    print(f"phone quick estimate, all trees:   {stats(errs)}")
    print(f"phone quick estimate, >= 10 cm:    {stats(big)}")
    guess = statistics.mean(r["orb_dbh_cm"] for r in rows)
    print(f"guessing the mean ({guess:.1f} cm):    {stats([guess - r['orb_dbh_cm'] for r in rows])}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "phone_offline")
