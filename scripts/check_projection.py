"""Do Orb's camera numbers line up with the photos? (Orb's new dataset, 22 October 2026)

Takes a few trees from Orb's .tar, draws their true trunks into the 7 photos using the camera
position, rotation and lens from Trees.json, and compares the drawing with Orb's trunk masks.
Unreal Engine has its own axis rules, so every way of reading the camera rotation is tried.
Readings that draw the same picture are grouped, and every different picture is scored by how
well it covers the masks (IoU), over all the trees together, so camera noise averages out.

Run on a DEEP or JURECA login node (three trees, a few minutes, no GPU needed):
  python scripts/check_projection.py --tar /p/project1/training2654/orb/dataset_oct21.tar \
      --trees $GROUP_DIR/raw/orb_oct21/Saved/dataset_oct21/Trees.json --tree 0 1 2
The first run also saves an index of the .tar (where every file sits in it), so later runs read
the files directly. Pictures, numbers and the index are saved in ~/projection_check.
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
# the quaternion's x, y, z may come in another axis order or sign than the positions.
# (Flipping all three signs is the same as reading the rotation the other way round, so that is covered too.)
QUAT_VARIANTS = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]
RING = 32         # points per trunk circle
MAX_JUMP = 0.5    # metres; a bigger step between circles means two stems, which are not joined in the drawing
CLOSE = 0.01      # two different pictures closer than this in IoU cannot be told apart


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

    def __init__(self, quat, axes):
        self.perm, self.signs = quat
        self.f, self.r, self.d = axes

    def rotation(self, view):
        """Camera-to-world rotation of one view."""
        v = np.array([view["RotationQuaternionX"], view["RotationQuaternionY"], view["RotationQuaternionZ"]])
        return quat_to_matrix(view["RotationQuaternionW"], *(v[list(self.perm)] * self.signs))

    def project(self, points, view):
        """World points [..., 3] -> pixel columns, pixel rows and depth in front of the camera (m)."""
        cam = (points - view["position"]) @ self.rotation(view)  # world -> camera frame
        depth = cam @ self.f
        safe = np.where(depth > 1e-3, depth, np.nan)
        return view["fx"] * (cam @ self.r) / safe + view["cx"], view["fy"] * (cam @ self.d) / safe + view["cy"], depth

    def right_handed(self):
        """A normal camera: right x down = forward (in a right-handed world, as DATA_CONTRACT.md says)."""
        return bool(np.allclose(np.cross(self.r, self.d), self.f))

    def complexity(self):
        """Lower = fewer twists from reading the numbers as written; picks the name of a group."""
        return int(self.perm != (0, 1, 2)) + sum(s < 0 for s in self.signs)

    def describe(self):
        order = "xyz" if self.perm == (0, 1, 2) else "".join("xyz"[i] for i in self.perm)
        signs = "".join("+" if s > 0 else "-" for s in self.signs)
        return (f"quaternion x,y,z read as {order} with signs {signs}; camera looks along {axis_name(self.f)}, "
                f"image right is {axis_name(self.r)}, image down is {axis_name(self.d)} (camera's own axes)")


ALL_CONVENTIONS = [Convention(q, a) for q in QUAT_VARIANTS for a in CAMERA_AXES]


class Tree:
    """True trunk circles, the 7 cameras, and the masks of one tree."""

    def __init__(self, number, record):
        self.number, self.record = number, record
        self.centres = np.array([parse_xyz(c["Centre"]) for c in record["Circles"]])
        self.normals = np.array([parse_xyz(c["Normal"]) for c in record["Circles"]])
        self.radii = np.array([c["Radius"] for c in record["Circles"]])
        self.views = [{**v, "position": np.array(parse_xyz(v["CameraLocation"]))} for v in record["Views"]]
        self.rings = rings(self.centres, self.normals, self.radii)
        self.photos, self.masks = [], []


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


def silhouette(tree_rings, view, conv, shape, scale=1.0, centres=None):
    """Where the true trunk lands in the photo: a filled shape, one piece between each pair of circles."""
    h, w = shape
    img = Image.new("1", (w, h), 0)
    draw = ImageDraw.Draw(img)
    u, v, depth = conv.project(tree_rings, view)
    u, v = u * scale, v * scale
    for i in range(len(tree_rings) - 1):
        if (depth[i:i + 2] < 0.05).any():
            continue
        if centres is not None and np.linalg.norm(centres[i + 1] - centres[i]) > MAX_JUMP:
            continue  # two stems: do not draw a bridge between them
        uu, vv = u[i:i + 2].ravel(), v[i:i + 2].ravel()
        if uu.max() < 0 or uu.min() > w or vv.max() < 0 or vv.min() > h:
            continue  # this piece is outside the photo
        hull = convex_hull(np.clip(np.stack([uu, vv], axis=1), -1e4, 1e4).round(1))
        if len(hull) >= 3:
            draw.polygon(hull, fill=1)
    return np.array(img, dtype=bool)


def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 0.0


def centre_score(trees, conv, min_points=5):
    """Quick test: of the trunk centre points that land in a photo, the share on the mask.

    Read right, every visible centre point is on the mask. Most of a trunk is above the photo,
    so only points inside the photo count, and at least min_points, so one lucky point cannot win.
    """
    hits = []
    for t in trees:
        for view, mask in zip(t.views, t.masks):
            u, v, depth = conv.project(t.centres, view)
            h, w = mask.shape
            ok = (depth > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            hits.append(mask[v[ok].astype(int), u[ok].astype(int)].sum() / max(ok.sum(), min_points))
    return float(np.mean(hits))


def orientation(conv, trees):
    """Where the top of the photos points in the world (y is up in Orb's files), over all views.

    'right way up', 'upside down', or 'sideways' (the camera is turned about 90 degrees, like a phone
    held upright that stores landscape frames).
    """
    up = float(np.mean([-(conv.rotation(v) @ conv.d)[1] for t in trees for v in t.views]))  # height of 'image up'
    return "right way up" if up > 0.7 else "upside down" if up < -0.7 else "sideways"


def picture_key(conv, trees):
    """Readings that put a set of test points on the same pixels draw the same picture."""
    rng = np.random.default_rng(0)
    keys = []
    for t in trees:
        probe = t.centres[np.argmin(np.abs(t.centres[:, 1]))] + rng.uniform(-0.5, 0.5, (8, 3))
        for view in t.views:
            u, v, _ = conv.project(probe, view)
            keys.append(np.nan_to_num(np.round(np.stack([u, v]) / 2), nan=-1e9))
    return np.concatenate(keys, axis=None).tobytes()


def score(conv, trees, masks, scale):
    """IoU per tree (mean over its views) and over all trees."""
    per_tree = [float(np.mean([iou(silhouette(t.rings, v, conv, masks[t.number, k].shape, scale, t.centres),
                                   masks[t.number, k]) for k, v in enumerate(t.views)])) for t in trees]
    return float(np.mean(per_tree)), per_tree


def kind(r):
    return r["orientation"] + ", " + ("normal" if r["right_handed"] else "mirrored")


def search(trees, scale=0.5, final=8):
    """Scores every different picture the camera readings can draw; best first.

    All pictures are scored on half-size masks. The best `final` ones, and the best of each kind of camera,
    are scored again at full size, because half size squeezes the gaps between near-twins.
    """
    scored = [(centre_score(trees, c), c) for c in ALL_CONVENTIONS]
    cut = max(0.5, 0.9 * max(s for s, _ in scored))
    groups = {}
    for s, c in scored:
        if s >= cut:
            groups.setdefault(picture_key(c, trees), []).append(c)
    small = {(t.number, k): np.array(Image.fromarray(m).resize((int(m.shape[1] * scale), int(m.shape[0] * scale)),
                                                                Image.NEAREST))
             for t in trees for k, m in enumerate(t.masks)}
    first = []
    for members in groups.values():
        conv = min(members, key=lambda c: c.complexity())  # the plainest name for this picture
        first.append({"iou": score(conv, trees, small, scale)[0], "conv": conv, "readings": len(members),
                      "orientation": orientation(conv, trees), "right_handed": conv.right_handed()})
    first.sort(key=lambda r: -r["iou"])
    again, seen = first[:final], set()
    for r in first:
        if kind(r) not in seen:
            seen.add(kind(r))
            if r not in again:
                again.append(r)
    full = {(t.number, k): m for t in trees for k, m in enumerate(t.masks)}
    for r in again:
        r["iou"], r["per_tree"] = score(r["conv"], trees, full, 1.0)
    again.sort(key=lambda r: -r["iou"])
    return again, len(scored), len(groups)


def verdict(results):
    """Is the winner clear? And which kinds of camera (which way up, normal or mirrored) fit best?"""
    best = results[0]
    runner = results[1] if len(results) > 1 else None
    kinds = {}
    for r in results:
        kinds.setdefault(kind(r), r)
    clear = runner is None or best["iou"] - runner["iou"] >= CLOSE
    return clear, runner, kinds


def tar_index(tar_path, cache):
    """Where every file sits in the .tar (start, size). Built once (one pass over the headers), then reused."""
    st = os.stat(tar_path)
    if os.path.exists(cache):
        with open(cache) as f:
            idx = json.load(f)
        if idx["size"] == st.st_size and idx["mtime"] == int(st.st_mtime):
            return idx["files"]
    print("building the .tar index (only the first time) ...", flush=True)
    files = {}
    # unbuffered: read only the 512-byte headers and jump over the photos, not the whole 12 GB
    with open(tar_path, "rb", buffering=0) as raw, tarfile.open(fileobj=raw, mode="r:") as tf:
        for m in tf:
            if m.isfile():
                files[m.name] = [m.offset_data, m.size]
    with open(cache, "w") as f:
        json.dump({"tar": tar_path, "size": st.st_size, "mtime": int(st.st_mtime), "files": files}, f)
    return files


def read_files(tar_path, index, names, missing_ok=False):
    """Reads files from the .tar by their name inside the dataset folder, for example images/tree_0_view_0.png.

    missing_ok=True leaves missing files out instead of stopping.
    """
    prefixes = {k[:-len("Trees.json")] for k in index if k.endswith("Trees.json")} or {""}
    out = {}
    with open(tar_path, "rb", buffering=0) as f:
        for name in names:
            key = next((p + name for p in prefixes if p + name in index), None)
            if key is None:
                key = next((k for k in index if k == name or k.endswith("/" + name)), None)
            if key is None:
                if missing_ok:
                    continue
                sys.exit(f"not found in the .tar: {name}")
            start, size = index[key]
            f.seek(start)
            out[name] = f.read(size)
    return out


def load_mask(data, view, strict=True):
    """Orb's trunk mask as True/False. Works for 0/255, 0/1 and coloured masks.

    An empty mask stops the script, or gives None with strict=False.
    """
    arr = np.array(Image.open(io.BytesIO(data)))
    if arr.ndim == 3:
        arr = arr[..., :3].max(axis=2)
    if arr.max() == 0:
        if not strict:
            return None
        sys.exit(f"empty mask: {view['TrunkMask']}")
    mask = arr > arr.max() / 2
    if mask.shape != (round(2 * view["cy"]), round(2 * view["cx"])):
        print(f"  note: {view['TrunkMask']} is {mask.shape[1]} x {mask.shape[0]}, "
              f"the lens says {2 * view['cx']:.0f} x {2 * view['cy']:.0f}")
    return mask


def overlay(photo, mask, sil, ring_bh, view, conv, label):
    """Photo with Orb's mask in green, the drawn trunk outline in red and the breast-height circle in yellow."""
    photo = photo.convert("RGB")
    if photo.size != (mask.shape[1], mask.shape[0]):
        photo = photo.resize((mask.shape[1], mask.shape[0]))
    img = np.asarray(photo).astype(float)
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


def save_picture(tree, conv, path):
    tiles, ious = [], []
    bh = int(np.argmin(np.abs(tree.centres[:, 1])))  # circle nearest breast height (y = 0)
    for k, (view, photo, mask) in enumerate(zip(tree.views, tree.photos, tree.masks)):
        sil = silhouette(tree.rings, view, conv, mask.shape, centres=tree.centres)
        ious.append(iou(sil, mask))
        tiles.append(overlay(photo, mask, sil, tree.rings[bh], view, conv, f"tree_{tree.number} view {k}   IoU {ious[-1]:.2f}"))
    sheet = Image.new("RGB", (4 * 640, 2 * 360), (30, 30, 30))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 4) * 640, (k // 4) * 360))
    ImageDraw.Draw(sheet).text((3 * 640 + 10, 360 + 20), "green = Orb's trunk mask\nred = true trunk drawn with the camera"
                               "\nyellow = true circle at breast height", fill=(255, 255, 255))
    sheet.save(path)
    return ious


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tar", required=True, help="Orb's .tar file")
    p.add_argument("--trees", required=True, help="Trees.json taken out of the .tar")
    p.add_argument("--tree", type=int, nargs="+", default=[0, 1, 2], help="numbers of the trees to check (tree_<n>)")
    p.add_argument("--out", default=os.path.expanduser("~/projection_check"))
    args = p.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    with open(args.trees) as f:
        elements = json.load(f)["Elements"]
    trees = [Tree(n, elements[n]) for n in args.tree]
    index = tar_index(args.tar, os.path.join(args.out, os.path.basename(args.tar) + ".index.json"))
    for t in trees:
        files = read_files(args.tar, index, [v["Image"] for v in t.views] + [v["TrunkMask"] for v in t.views])
        t.photos = [Image.open(io.BytesIO(files[v["Image"]])) for v in t.views]
        t.masks = [load_mask(files[v["TrunkMask"]], v) for v in t.views]
        print(f"tree_{t.number}: {t.record['Species']}, DBH {100 * t.record['DBH']:.1f} cm, {len(t.centres)} circles, "
              f"photos {t.photos[0].size[0]} x {t.photos[0].size[1]}, mask covers "
              + ", ".join(f"{100 * m.mean():.0f}%" for m in t.masks), flush=True)

    results, tried, drawn = search(trees)
    print(f"\nTried {tried} ways of reading the camera; {drawn} different pictures were drawn, "
          f"the best {len(results)} again at full size.")
    print("Best pictures (IoU = overlap of drawn trunk and Orb's mask, 1.00 = perfect, mean over all trees):")
    for i, r in enumerate(results[:6], 1):
        trees_txt = ", ".join(f"{x:.3f}" for x in r["per_tree"])
        print(f"  {i}. IoU {r['iou']:.3f} (trees: {trees_txt}) [{kind(r)}]: {r['conv'].describe()}")
    clear, runner, kinds = verdict(results)
    print("\nBest of each kind of camera:")
    for name, r in kinds.items():
        print(f"  {name:<28} IoU {r['iou']:.3f}")
    best = results[0]
    if clear:
        gap = f", {best['iou'] - runner['iou']:.3f} ahead of the next picture" if runner else ""
        print(f"\nVERDICT: clear winner{gap}.")
    else:
        print(f"\nVERDICT: undetermined. The next different picture is only {best['iou'] - runner['iou']:.3f} behind;"
              " check more trees (--tree 0 1 2 3 4 5).")

    summary = {"trees": args.tree, "clear": clear, "best": best["conv"].describe(), "best_iou": best["iou"],
               "best_orientation": best["orientation"], "best_right_handed": best["right_handed"],
               "kinds": {k: r["iou"] for k, r in kinds.items()},
               "top": [{"iou": r["iou"], "per_tree": r["per_tree"], "orientation": r["orientation"],
                        "right_handed": r["right_handed"], "reading": r["conv"].describe()} for r in results[:6]]}
    for t in trees:
        path = os.path.join(args.out, f"tree_{t.number}_projection.png")
        ious = save_picture(t, best["conv"], path)
        summary[f"tree_{t.number}_iou_full_size"] = ious
        print(f"Picture: {path} (full-size IoU per view {', '.join(f'{x:.2f}' for x in ious)})")
    with open(os.path.join(args.out, "projection_check.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


if __name__ == "__main__":
    main()
