"""Do Orb's camera numbers line up with the photos? (Orb's new dataset, 22 October 2026)

Takes one tree from Orb's .tar, draws its true trunk into each of the 7 photos using the camera
position, rotation and lens from Trees.json, and compares the drawing with Orb's trunk mask.
Unreal Engine has its own axis rules, so many ways of reading the camera rotation are tried.
The one where the drawn trunk matches the mask best wins. If it matches well, the lens and the
masks can be used to measure the trunk, by the model or by plain geometry.

Run on a DEEP or JURECA login node (one tree, about a minute, no GPU needed):
  python scripts/check_projection.py --tar /p/project1/training2654/orb/dataset_oct21.tar \
      --trees $GROUP_DIR/raw/orb_oct21/Saved/dataset_oct21/Trees.json --tree 0
The picture and the numbers are saved in ~/projection_check, so Jupyter can open them.
"""
import argparse
import io
import itertools
import json
import os
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from PIL import Image, ImageDraw
from data_parser import parse_xyz

AXES = [s * np.eye(3)[i] for i in range(3) for s in (1, -1)]
# camera frame: which local axis looks forward, which points to the image right, which to the image bottom
CAMERA_AXES = [(f, r, d) for f in AXES for r in AXES for d in AXES
               if abs(f @ r) < 0.5 and abs(f @ d) < 0.5 and abs(r @ d) < 0.5]
# the quaternion's x, y, z may be written in another axis order or sign than the positions
QUAT_VARIANTS = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]
RING = 32  # points per trunk circle


def axis_name(v):
    i = int(np.argmax(np.abs(v)))
    return ("+" if v[i] > 0 else "-") + "XYZ"[i]


def quat_to_matrix(w, x, y, z):
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Convention:
    """One way of reading Orb's camera rotation."""

    def __init__(self, quat, transpose, axes):
        self.perm, self.signs = quat
        self.transpose = transpose
        self.f, self.r, self.d = axes

    def rotation(self, view):
        """Camera-to-world rotation of one view."""
        v = np.array([view["RotationQuaternionX"], view["RotationQuaternionY"], view["RotationQuaternionZ"]])
        R = quat_to_matrix(view["RotationQuaternionW"], *(v[list(self.perm)] * self.signs))
        return R.T if self.transpose else R

    def project(self, points, view):
        """World points [..., 3] -> pixel columns, pixel rows and depth in front of the camera (m)."""
        cam = (points - view["position"]) @ self.rotation(view)  # world -> camera frame
        depth = cam @ self.f
        safe = np.where(depth > 1e-3, depth, np.nan)
        return view["fx"] * (cam @ self.r) / safe + view["cx"], view["fy"] * (cam @ self.d) / safe + view["cy"], depth

    def complexity(self):
        """Lower = fewer twists from reading the numbers as written; breaks ties between equal fits."""
        return int(self.perm != (0, 1, 2)) + sum(s < 0 for s in self.signs) + int(self.transpose)

    def describe(self):
        order = "xyz" if self.perm == (0, 1, 2) else "".join("xyz"[i] for i in self.perm)
        signs = "".join("+" if s > 0 else "-" for s in self.signs)
        return (f"rotation {'world-to-camera' if self.transpose else 'camera-to-world'}, quaternion x,y,z read as "
                f"{order} with signs {signs}; camera looks along {axis_name(self.f)}, image right is "
                f"{axis_name(self.r)}, image down is {axis_name(self.d)} (camera's own axes)")


ALL_CONVENTIONS = [Convention(q, t, a) for q in QUAT_VARIANTS for t in (False, True) for a in CAMERA_AXES]


def read_tree(record):
    """Trunk circles and the 7 cameras of one Trees.json element, as numbers."""
    centres = np.array([parse_xyz(c["Centre"]) for c in record["Circles"]])
    normals = np.array([parse_xyz(c["Normal"]) for c in record["Circles"]])
    radii = np.array([c["Radius"] for c in record["Circles"]])
    views = []
    for v in record["Views"]:
        views.append({**v, "position": np.array(parse_xyz(v["CameraLocation"]))})
    return centres, normals, radii, views


def rings(centres, normals, radii, n=RING):
    """Points on every trunk circle: [circles, n, 3]."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    out = []
    for c, nrm, rad in zip(centres, normals, radii):
        nrm = nrm / np.linalg.norm(nrm)
        a = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 0, 1.0])
        u = a - (a @ nrm) * nrm
        u /= np.linalg.norm(u)
        w = np.cross(nrm, u)
        out.append(c + rad * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w))
    return np.array(out)


def convex_hull(points):
    pts = sorted(set(map(tuple, points)))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def silhouette(ring_points, view, conv, shape, scale=1.0):
    """Where the true trunk lands in the photo: a filled shape, one piece between each pair of circles."""
    h, w = shape
    img = Image.new("1", (w, h), 0)
    draw = ImageDraw.Draw(img)
    u, v, depth = conv.project(ring_points, view)
    for i in range(len(ring_points) - 1):
        if (depth[i:i + 2] < 0.05).any():
            continue
        pts = np.stack([u[i:i + 2].ravel(), v[i:i + 2].ravel()], axis=1) * scale
        hull = convex_hull(np.clip(pts, -1e4, 1e4).round(1))
        if len(hull) >= 3:
            draw.polygon(hull, fill=1)
    return np.array(img, dtype=bool)


def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 0.0


def centre_score(centres, views, masks, conv, min_points=5):
    """Quick test: of the trunk centre points that land in the photo, the share on the mask.

    Read right, every visible centre point is on the mask. Most of a trunk is above the photo,
    so only the points inside the photo count, and at least min_points of them, so that one
    lucky point cannot win.
    """
    hits = []
    for view, mask in zip(views, masks):
        u, v, depth = conv.project(centres, view)
        h, w = mask.shape
        ok = (depth > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        on = mask[v[ok].astype(int), u[ok].astype(int)].sum()
        hits.append(on / max(ok.sum(), min_points))
    return float(np.mean(hits))


def upright(conv, views):
    """True if 'image down' points down in the world (y is up in Orb's files) for every view."""
    return all((conv.rotation(v) @ conv.d)[1] < 0 for v in views)


def search(centres, normals, radii, views, masks, keep=12, scale=0.5, max_full=96):
    """Tries every way of reading the camera; returns the best ones by IoU of drawn trunk and mask."""
    scored = sorted(((centre_score(centres, views, masks, c), c) for c in ALL_CONVENTIONS), key=lambda sc: -sc[0])
    cut = max(0.5, 0.9 * scored[0][0])  # only readings that put the trunk centre on the mask are drawn in full
    quick = [c for s, c in scored if s >= cut][:max_full] or [c for _, c in scored[:keep]]
    pts = rings(centres, normals, radii)
    small = [np.array(Image.fromarray(m).resize((int(m.shape[1] * scale), int(m.shape[0] * scale)), Image.NEAREST))
             for m in masks]
    results = []
    for conv in quick:
        per_view = [iou(silhouette(pts, v, conv, s.shape, scale), s) for v, s in zip(views, small)]
        results.append((float(np.mean(per_view)), conv, per_view))
    # equally good readings: prefer an upright camera, then the fewest twists
    results.sort(key=lambda r: (-round(r[0], 3), not upright(r[1], views), r[1].complexity()))
    return results[:keep], len(quick)


def read_from_tar(tar_path, wanted):
    """Reads a few files from the .tar by name ending, without unpacking it."""
    found = {}
    with tarfile.open(tar_path, "r:") as tf:
        for m in tf:
            for name in wanted:
                if name not in found and m.name.endswith("/" + name):
                    found[name] = tf.extractfile(m).read()
            if len(found) == len(wanted):
                break
    missing = [n for n in wanted if n not in found]
    if missing:
        sys.exit(f"not found in the .tar: {missing}")
    return found


def overlay(photo, mask, sil, ring_bh, view, conv, label):
    """Photo with Orb's mask in green, the drawn trunk outline in red and the breast-height circle in yellow."""
    img = np.asarray(photo.convert("RGB")).astype(float)
    img[mask] = 0.55 * img[mask] + 0.45 * np.array([0, 255, 0])
    inner = sil & np.roll(sil, 2, 0) & np.roll(sil, -2, 0) & np.roll(sil, 2, 1) & np.roll(sil, -2, 1)
    img[sil & ~inner] = [255, 0, 0]
    out = Image.fromarray(img.astype(np.uint8))
    draw = ImageDraw.Draw(out)
    u, v, depth = conv.project(ring_bh, view)
    for x, y, z in zip(u, v, depth):
        if z > 0.05:
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 220, 0))
    out = out.resize((640, 360))
    ImageDraw.Draw(out).rectangle([0, 0, 640, 22], fill=(0, 0, 0))
    ImageDraw.Draw(out).text((6, 5), label, fill=(255, 255, 255))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tar", required=True, help="Orb's .tar file")
    p.add_argument("--trees", required=True, help="Trees.json taken out of the .tar")
    p.add_argument("--tree", type=int, default=0, help="number of the tree to check (tree_<n>)")
    p.add_argument("--out", default=os.path.expanduser("~/projection_check"))
    args = p.parse_args(argv)

    with open(args.trees) as f:
        record = json.load(f)["Elements"][args.tree]
    centres, normals, radii, views = read_tree(record)
    names = [v["Image"] for v in views] + [v["TrunkMask"] for v in views]
    print(f"tree_{args.tree}: {record['Species']}, DBH {100 * record['DBH']:.1f} cm, {len(centres)} circles, "
          f"{len(views)} views. Reading its photos and masks from the .tar ...", flush=True)
    files = read_from_tar(args.tar, names)
    photos = [Image.open(io.BytesIO(files[v["Image"]])) for v in views]
    masks = [np.array(Image.open(io.BytesIO(files[v["TrunkMask"]])).convert("L")) > 127 for v in views]
    print(f"photo size {photos[0].size[0]} x {photos[0].size[1]}, mask covers "
          + ", ".join(f"{100 * m.mean():.1f}%" for m in masks) + " of each view", flush=True)

    top, drawn = search(centres, normals, radii, views, masks)
    print(f"\nTried {len(ALL_CONVENTIONS)} ways of reading the camera, {drawn} of them drawn in full. Best matches "
          "(IoU = overlap of drawn trunk and Orb's mask, 1.00 = perfect):")
    for i, (score, conv, per_view) in enumerate(top[:5], 1):
        print(f"  {i}. IoU {score:.3f}{'' if upright(conv, views) else ' (camera upside down)'}: {conv.describe()}")
    score, conv, _ = top[0]
    ties = sum(1 for s, _, _ in top if abs(s - score) < 0.005)
    print(f"  ({ties} of the best readings are equally good; they draw the same picture)")

    pts = rings(centres, normals, radii)
    bh = int(np.argmin(np.abs(centres[:, 1])))  # circle nearest breast height (y = 0)
    os.makedirs(args.out, exist_ok=True)
    tiles, full = [], []
    for k, (view, photo, mask) in enumerate(zip(views, photos, masks)):
        sil = silhouette(pts, view, conv, mask.shape)
        full.append(iou(sil, mask))
        tiles.append(overlay(photo, mask, sil, pts[bh], view, conv, f"view {k}   IoU {full[-1]:.2f}"))
    sheet = Image.new("RGB", (4 * 640, 2 * 360), (30, 30, 30))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 4) * 640, (k // 4) * 360))
    ImageDraw.Draw(sheet).text((3 * 640 + 10, 360 + 20), "green = Orb's trunk mask\nred = true trunk drawn with the camera"
                               "\nyellow = true circle at breast height", fill=(255, 255, 255))
    picture = os.path.join(args.out, f"tree_{args.tree}_projection.png")
    sheet.save(picture)
    print("\nFull-size IoU per view: " + ", ".join(f"{x:.2f}" for x in full) + f"  (mean {np.mean(full):.3f})")
    with open(os.path.join(args.out, f"tree_{args.tree}_projection.json"), "w") as f:
        json.dump({"tree": args.tree, "species": record["Species"], "dbh_cm": 100 * record["DBH"],
                   "best": top[0][1].describe(), "iou_per_view": full, "iou_mean": float(np.mean(full)),
                   "top5": [{"iou": s, "reading": c.describe()} for s, c, _ in top[:5]]}, f, indent=1)
    print(f"Picture: {picture}")


if __name__ == "__main__":
    main()
