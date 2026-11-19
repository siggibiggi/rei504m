"""The phone app's models on 154 public real trees with tape DBH (Zenodo 10199711, CC BY 4.0: "A Trunk Diameter
Estimation Mobile App for the Masses", ARCore phones in Thailand, China, Canada; 480 x 360 photos + ARCore depth).

The photos are upright; the app's models read sideways photos (as the phone camera stores them), so each photo is
turned a quarter left. The data has no lens values: fx is taken as FX_SHARE x the photo width (a typical phone
camera, about 66 degrees wide), so all numbers here carry that assumption.
Per tree:
  edges    the app's strip model at the photo's centre column (TrunkAnalyzer steps): angle a between the edges
  depth    ARCore's depth on the trunk between the edges (the dataset's depth, used here only as a reference
           distance, never in the app): DBH = 2 D sin(a/2) with D = s / (1 - sin(a/2)): how good the edges are
  quick    the app's one-photo distance model instead of depth (DistanceEstimator steps)
Usage: python tools/offline_public_trees.py <dataset folder> <assets folder>
"""
import math
import os
import statistics
import sys

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offline_phone_test import quick_distance, stats, strip_angle  # noqa: E402

FX_SHARE = 0.77


def depth_grid(path):
    a = np.loadtxt(path, delimiter=",")
    w, h = int(a[:, 0].max()) + 1, int(a[:, 1].max()) + 1
    g = np.zeros((h, w), np.float32)
    g[a[:, 1].astype(int), a[:, 0].astype(int)] = a[:, 2]
    return g


def main(folder, assets):
    strip = ort.InferenceSession(os.path.join(assets, "trunk_strip_light.onnx"))
    seg = ort.InferenceSession(os.path.join(assets, "trunk_full.onnx"))
    dist = ort.InferenceSession(os.path.join(assets, "trunk_distance.onnx"))
    labels = pd.read_excel(os.path.join(folder, "data_label.xlsx"), sheet_name="DataLabel")
    e_depth, e_quick, why_none, ratio = [], [], {}, []
    rows = []
    for _, r in labels.iterrows():
        n, gt = int(r["Index"]), float(r["GT_D"])
        img = cv2.cvtColor(cv2.imread(os.path.join(folder, "rgb", f"{n}.jpg")), cv2.COLOR_BGR2RGB)
        depth = depth_grid(os.path.join(folder, "depthtxt", str(n)))
        side = np.ascontiguousarray(np.rot90(img, 1))          # upright -> sideways (sky on the left)
        dside = np.ascontiguousarray(np.rot90(depth, 1))
        h, w = side.shape[:2]
        fx = FX_SHARE * max(h, w)
        angle, why, _, c0, scale = strip_angle(strip, side, fx, fx, w / 2, h / 2)
        d_quick, _ = quick_distance(seg, dist, side, fx, fx)
        row = {"tree": n, "gt_cm": gt, "edges": why or "ok"}
        if angle is None:
            why_none[why] = why_none.get(why, 0) + 1
        else:
            # ARCore depth on the trunk front: the middle of the strip, between the edges
            dh, dw = dside.shape
            u = (c0 + 48) / scale
            col = int(u / w * dw)
            mid = int(h / 2 / h * dh)
            s_front = float(np.median(dside[max(0, mid - 2):mid + 3, max(0, col - 2):col + 3]))
            half = math.sin(angle / 2)
            if s_front > 0:
                centre = s_front / (1 - half)
                dbh_depth = 200 * centre * half
                e_depth.append(dbh_depth - gt)
                row["dbh_depth_cm"] = round(dbh_depth, 2)
                if d_quick == d_quick:
                    ratio.append(d_quick / centre)
            if d_quick == d_quick:
                dbh_quick = 200 * d_quick * half
                e_quick.append(dbh_quick - gt)
                row["dbh_quick_cm"] = round(dbh_quick, 2)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(folder, "phone_models_public_trees.csv"), index=False)
    print(f"{len(labels)} trees, DBH {labels.GT_D.min():.1f} to {labels.GT_D.max():.1f} cm (median {labels.GT_D.median():.1f})")
    print(f"edges found on {len(labels) - sum(why_none.values())} ({why_none})")
    print(f"edges + ARCore depth (reference):  {stats(e_depth)}")
    print(f"edges + quick distance (app):      {stats(e_quick)}")
    if ratio:
        q = np.percentile(ratio, [25, 50, 75])
        print(f"quick distance / depth distance: median {q[1]:.2f} (p25 {q[0]:.2f}, p75 {q[2]:.2f})")
    small = [e for e, (_, r) in zip(e_depth, labels.iterrows())]
    guess = labels.GT_D.mean()
    print(f"guessing the mean ({guess:.1f} cm):          {stats(list(guess - labels.GT_D))}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
