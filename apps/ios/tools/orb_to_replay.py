"""Orb's Trees.json (+ photos) -> the orb_replay folder that the app's "Test on Orb's real trees" reads.

The app's test is a port of the Android app's OrbReplay.kt: the app's own model and circle fit run on Orb's photos and
camera positions (no depth) and are compared with Orb's DBH. Soukaina's Haukadalur folder (with Orb's camera positions
corrected on 19 Nov) can be copied in as it is; this script makes the same folder from any Orb Trees.json, for example
the synthetic trees of Sprint 1, to check the iPhone port end to end.

Out: <out>/trees.json  {"trees": [{"name", "species", "orb_dbh_cm", "ground_y", "views": [{"image", "pos": [x, y, z],
                       "q": [x, y, z, w], "fx", "fy", "cx", "cy"}]}]}
     <out>/images/     the photos (copied as they are)

Camera: Orb's numbers read the way scripts/mask_geometry.py reads them (ORB_CAMERA: the quaternion (W, -Y, -X, Z) is
the camera-to-world rotation of a camera that looks along -Z, image x = +X, image y = -Y). That is the app's
convention (ARKit and ARCore), so pos = CameraLocation and q = (-Y, -X, Z, W) in (x, y, z, w) order. Trees whose
photos were taken in landscape (dataset_5nov has some) are left out: the phone app only measures upright photos.

Usage: python3 tools/orb_to_replay.py <Trees.json> <out folder> [--limit N]
Then copy <out folder> into the app as "orb_replay" (Finder: the iPhone, Files, TreeScan; or the Files app,
On My iPhone, TreeScan). No new build is needed.
"""
import json
import math
import os
import shutil
import sys


def xyz(text):
    parts = dict(p.split("=") for p in text.split())
    return [float(parts["X"]), float(parts["Y"]), float(parts["Z"])]


def matrix(w, x, y, z):
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def app_quaternion(v):
    """(x, y, z, w) of the camera-to-world rotation, from Orb's numbers read as ORB_CAMERA."""
    return [-v["RotationQuaternionY"], -v["RotationQuaternionX"], v["RotationQuaternionZ"], v["RotationQuaternionW"]]


def portrait(views):
    """True if the photos are upright-phone photos (stored sideways): image right points down in the world when read
    as ORB_CAMERA, as mask_geometry.upright_scores decides."""
    def score(v, landscape):
        w, x, y, z = v["RotationQuaternionW"], v["RotationQuaternionX"], v["RotationQuaternionY"], v["RotationQuaternionZ"]
        if landscape:
            r = matrix(w, -x, y, z)
            return r[1][1]       # image down (-Y of the camera) pointing down in the world
        r = matrix(w, -y, -x, z)
        return -r[1][0]          # image right (+X of the camera) pointing down in the world
    p = sum(score(v, False) for v in views) / len(views)
    q = sum(score(v, True) for v in views) / len(views)
    return p >= q


def project(v, point):
    """Pixel of a world point in one photo, in the app's convention (as TrunkMath.breastColumn): the check below."""
    qx, qy, qz, qw = app_quaternion(v)
    r = matrix(qw, qx, qy, qz)  # camera to world
    d = [point[i] - xyz(v["CameraLocation"])[i] for i in range(3)]
    c = [sum(r[j][i] * d[j] for j in range(3)) for i in range(3)]  # world to camera: R^T d
    if c[2] >= 0:
        return None
    return v["cx"] + v["fx"] * c[0] / -c[2], v["cy"] - v["fy"] * c[1] / -c[2]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    if limit is not None:
        args.remove(str(limit))
    if len(args) != 2:
        sys.exit(__doc__)
    src, out = args
    base = os.path.dirname(os.path.abspath(src))
    with open(src) as f:
        elements = json.load(f)["Elements"]
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    trees, skipped, inside = [], [], []
    for n, e in enumerate(elements):
        if limit is not None and len(trees) >= limit:
            break
        views = e.get("Views") or []
        if not views:
            continue
        if not portrait(views):
            skipped.append(f"tree_{n}")
            continue
        out_views = []
        for v in views:
            name = os.path.basename(v["Image"])
            shutil.copyfile(os.path.join(base, v["Image"]), os.path.join(out, "images", name))
            out_views.append({"image": "images/" + name, "pos": xyz(v["CameraLocation"]), "q": app_quaternion(v),
                              "fx": v["fx"], "fy": v["fy"], "cx": v["cx"], "cy": v["cy"]})
        trees.append({"name": f"tree_{n}", "species": e.get("Species", ""), "orb_dbh_cm": round(100 * e["DBH"], 3),
                      "ground_y": e["GroundLevel"], "views": out_views})
        # check: the true trunk centre at breast height (synthetic trees have the circles) lands near the photo's
        # middle row, inside the photo, in the app's convention
        circles = e.get("Circles") or []
        if circles:
            breast = e["GroundLevel"] + 1.3
            c = min(circles, key=lambda c: abs(xyz(c["Centre"])[1] - breast))
            for v in views:
                p = project(v, xyz(c["Centre"]))
                inside.append(p is not None and 0 <= p[0] <= 2 * v["cx"] and 0 <= p[1] <= 2 * v["cy"])
    with open(os.path.join(out, "trees.json"), "w") as f:
        json.dump({"trees": trees}, f, indent=1)
    print(f"{len(trees)} trees, {sum(len(t['views']) for t in trees)} photos -> {out}")
    if skipped:
        print(f"left out (landscape photos): {', '.join(skipped)}")
    if inside:
        print(f"check: trunk centre at breast height inside the photo in {sum(inside)} of {len(inside)} photos")


if __name__ == "__main__":
    main()
