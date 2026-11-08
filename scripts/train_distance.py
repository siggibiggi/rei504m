"""Distance model: how far the trunk is from the camera, from ONE photo and its trunk mask.

Why: on Orb's real trees (Haukadalur) the trunk masks are good, but the trunk distance cannot be found from the
phone's two camera poses (2 to 17 degrees apart, poses that disagree with the photos), and off-the-shelf depth
models are 1.5 to 2.8 times off at this short range. Orb's synthetic photos cover the same range (median 0.63 m,
real 0.58 m) and give the exact distance for every photo, so the distance is learned from them.

Model: the encoder of our trained trunk mask model (TrunkSegNet, ResNet18), reading the photo + the trunk mask,
pooled over the whole photo and over the trunk, then a small head -> log(distance to the trunk centre at breast
height, metres). DBH from one photo: r = D sin(a / 2), with a the angle between the trunk's two edges in the mask.

Photos are compared at one lens: the packed synthetic photos have fx = 320 at 640 x 360; real photos are resized
by 320 / fx first. All photos are then cut to 448 x 336 around the centre (training: at a random place).

Several packs can be given (--pack A B): for example oct26 and dataset_5nov. Only portrait trees are used
(mask_geometry.camera_for): Orb Vision photos are portrait, and landscape photos show the trunk upright. Packed
photos whose lens differs (dataset_5nov: fx 613 to 669 at full size) are resized to fx 320 before the crop.

After training, the job measures the synthetic test trees and, with --real, Orb's real trees.
Needs OpenCV (on JURECA: Stages/2025 OpenCV/4.11.0-contrib + PyTorch). Run as a job: scripts/jureca_train_distance.sbatch.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
try:
    import PIL  # noqa: F401  (only needed by parts of check_projection.py that are not used here)
except ImportError:  # the Stages/2025 OpenCV module on JURECA comes without Pillow
    import types
    sys.modules["PIL"] = types.ModuleType("PIL")
    sys.modules["PIL"].Image = sys.modules["PIL"].ImageDraw = None
from mask_geometry import ORB_CAMERA, camera_for  # noqa: E402
from seg_model import TrunkSegNet  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FX = 320.0          # focal length of the packed synthetic photos (1280 x 720 with fx 640, packed at half size)
CROP = (336, 448)   # height, width of the part of the photo the model reads


def parse_xyz(s):
    return np.array([float(p.split("=")[1]) for p in s.split()])


def breast_centre(rec):
    breast = rec["GroundLevel"] + 1.3
    return min((parse_xyz(c["Centre"]) for c in rec["Circles"]), key=lambda c: abs(c[1] - breast))


class DistNet(nn.Module):
    def __init__(self, seg_state=None):
        super().__init__()
        seg = TrunkSegNet(pretrained=False, in_channels=4)
        if seg_state is not None:
            seg.load_weights(seg_state)
        self.stem, self.pool = seg.stem, seg.pool
        self.enc1, self.enc2, self.enc3, self.enc4 = seg.enc1, seg.enc2, seg.enc3, seg.enc4
        self.head = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, x):
        """x: [B, 4, H, W] (normalised photo + trunk mask 0/1) -> log distance in metres [B]."""
        f = self.enc4(self.enc3(self.enc2(self.enc1(self.pool(self.stem(x))))))
        m = F.adaptive_avg_pool2d(x[:, 3:4], f.shape[-2:])
        whole = f.mean((2, 3))
        trunk = (f * m).sum((2, 3)) / (m.sum((2, 3)) + 1e-3)
        return self.head(torch.cat([whole, trunk], 1))[:, 0]


def to_input(img, mask, top, left):
    """uint8 photo [H, W, 3] + mask [H, W] (any values, >0.5 of max = trunk) -> float [4, CROP] tensor."""
    h, w = CROP
    p = img[top:top + h, left:left + w].astype(np.float32) / 255
    m = mask[top:top + h, left:left + w].astype(np.float32)
    m = (m > 0.5 * max(float(m.max()), 1e-6)).astype(np.float32)
    x = np.concatenate([(p - MEAN) / STD, m[..., None]], 2)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def centre_crop(shape):
    return (shape[0] - CROP[0]) // 2, (shape[1] - CROP[1]) // 2


def same_lens(img, mask, scale):
    """Resizes a packed photo and its mask so that its lens matches fx = FX (scale = FX / its fx)."""
    if abs(scale - 1) < 0.005:
        return img, mask
    size = (round(img.shape[1] * scale), round(img.shape[0] * scale))
    return (cv2.resize(img, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR),
            cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR))


def messy(img):
    """--aug strong: makes a clean render look more like a phone photo (domain randomisation): gamma, sensor
    noise, sharpening or blur, JPEG compression, sometimes grey. The size of things in the photo never changes,
    because that is what the distance is read from."""
    img = img.astype(np.float32) / 255
    img = img ** random.uniform(0.7, 1.4)
    if random.random() < 0.5:
        img = img + np.random.normal(0, random.uniform(0.005, 0.03), img.shape)
    r = random.random()
    if r < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 2.0))
    elif r < 0.5:
        soft = cv2.GaussianBlur(img, (0, 0), 1.0)
        img = img + random.uniform(0.3, 1.0) * (img - soft)  # sharpened, like phone processing
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    if random.random() < 0.5:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(40, 95)])
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if random.random() < 0.1:
        img = np.repeat(img.mean(2, keepdims=True), 3, 2).astype(np.uint8)
    return img


class Photos(torch.utils.data.Dataset):
    def __init__(self, pack, rows, labels, scales, train, strong=False):
        self.pack, self.rows, self.labels, self.scales, self.train = pack, rows, labels, scales, train
        self.strong = strong
        self.images = self.masks = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(os.path.join(self.pack, "images.npy"), mmap_mode="r")
            self.masks = np.load(os.path.join(self.pack, "masks.npy"), mmap_mode="r")
        r = self.rows[i]
        img, mask = same_lens(np.array(self.images[r]), np.array(self.masks[r]), self.scales[i])
        if self.train:
            top, left = random.randint(0, img.shape[0] - CROP[0]), random.randint(0, img.shape[1] - CROP[1])
            img = img.astype(np.float32)
            img = (img - img.mean()) * random.uniform(0.7, 1.3) + img.mean() + random.uniform(-25, 25)
            img = img * np.random.uniform(0.85, 1.15, 3)
            if random.random() < 0.3:
                img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.5, 1.5))
            img = np.clip(img, 0, 255).astype(np.uint8)
            if self.strong:
                img = messy(img)
            if random.random() < 0.5:  # mirror along the trunk (the camera's left and right swap)
                img, mask = img[::-1], mask[::-1]
        else:
            top, left = centre_crop(img.shape)
        return to_input(img, mask, top, left), torch.tensor(np.log(self.labels[i]), dtype=torch.float32)


def edges_angle(mask, fx, fy, cx, cy):
    """Angle (rad) between the trunk's two edges, straight across the trunk near the photo centre, or None."""
    part = mask > 0.5 * max(float(mask.max()), 1e-6)
    n, lab, st, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    part = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(part)
    pts = np.stack([xs, ys], 1).astype(float)
    mean = pts.mean(0)
    w, v = np.linalg.eigh(np.cov((pts - mean).T))
    axis = v[:, np.argmax(w)]
    across = np.array([-axis[1], axis[0]])
    p0 = mean + ((np.array([cx, cy]) - mean) @ axis) * axis
    t = np.arange(-900, 900.5, 0.5)
    line = p0[None] + t[:, None] * across[None]
    c, r = np.round(line[:, 0]).astype(int), np.round(line[:, 1]).astype(int)
    inside = (c >= 0) & (c < part.shape[1]) & (r >= 0) & (r < part.shape[0])
    on = np.zeros(len(t), bool)
    on[inside] = part[r[inside], c[inside]]
    if not on.any():
        return None
    idx = np.flatnonzero(on)
    k = idx[np.argmin(np.abs(t[idx]))]
    a = b = k
    while a - 1 >= 0 and on[a - 1]:
        a -= 1
    while b + 1 < len(t) and on[b + 1]:
        b += 1
    if not (inside[max(a - 2, 0)] and inside[min(b + 2, len(t) - 1)]):
        return None  # an edge is outside the photo
    rays = [np.array([(p[0] - cx) / fx, (p[1] - cy) / fy, 1.0]) for p in (line[a], line[b])]
    rays = [q / np.linalg.norm(q) for q in rays]
    return float(np.arccos(np.clip(rays[0] @ rays[1], -1, 1)))


@torch.no_grad()
def predict(model, xs, dev):
    model.eval()
    out = []
    for i in range(0, len(xs), 64):
        out.append(torch.exp(model(torch.stack(xs[i:i + 64]).to(dev))).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def stats(err):
    a = np.abs(np.asarray(err, dtype=float))
    if not len(a):
        return {"trees": 0}
    return {"trees": int(len(a)), "mae_cm": round(float(a.mean()), 2), "median_abs_cm": round(float(np.median(a)), 2),
            "within_3cm_pct": round(float(100 * (a <= 3).mean()), 1), "bias_cm": round(float(np.mean(err)), 2)}


def fmt(s):
    if not s.get("trees"):
        return "no trees"
    return (f"{s['trees']} trees  MAE {s['mae_cm']:.2f} cm  median {s['median_abs_cm']:.2f}  within 3 cm "
            f"{s['within_3cm_pct']:.0f}%  bias {s['bias_cm']:+.2f}")


def measure_synthetic(model, pack, meta, records, trees, dev):
    """Per tree: DBH from each photo (distance from the model, edge angle from Orb's mask), median over photos."""
    images = np.load(os.path.join(pack, "images.npy"), mmap_mode="r")
    masks = np.load(os.path.join(pack, "masks.npy"), mmap_mode="r")
    sx = meta["size"][0] / meta["full_size"][0]
    rows, ratios = [], []
    for t in trees:
        rec = records[t["n"]]
        centre = breast_centre(rec)
        xs, angles, true_d = [], [], []
        for k, v in enumerate(rec["Views"]):
            r = t["row"] + k
            m = np.array(masks[r])
            a = edges_angle(m, float(v["fx"]) * sx, float(v["fy"]) * sx, float(v["cx"]) * sx, float(v["cy"]) * sx)
            if a is None:
                continue
            img, m2 = same_lens(np.array(images[r]), m, FX / (float(v["fx"]) * sx))
            xs.append(to_input(img, m2, *centre_crop(img.shape)))
            angles.append(a)
            true_d.append(np.linalg.norm(parse_xyz(v["CameraLocation"]) - centre))
        if not xs:
            rows.append({"tree": t["name"], "orb_dbh_cm": round(t["dbh_cm"], 2), "dbh_cm": "", "error_cm": ""})
            continue
        d = predict(model, xs, dev)
        ratios += list(d / np.array(true_d))
        dbh = float(np.median(200 * d * np.sin(np.array(angles) / 2)))
        rows.append({"tree": t["name"], "orb_dbh_cm": round(t["dbh_cm"], 2), "dbh_cm": round(dbh, 2),
                     "error_cm": round(dbh - t["dbh_cm"], 2), "photos": len(xs)})
    return rows, ratios


def measure_real(model, folder, masks_file, dev):
    """Orb's real trees: each photo resized to the synthetic lens, distance from the model, angle from our mask."""
    records = json.load(open(os.path.join(folder, "Trees.json")))["Elements"]
    masks = dict(np.load(os.path.join(folder, masks_file)))
    rows, views = [], []
    for n, rec in enumerate(records):
        true_cm = 100 * rec["DBH"]
        centre = breast_centre(rec)
        xs, angles, info = [], [], []
        for k, v in enumerate(rec["Views"]):
            fx, fy, cx, cy = (float(v[q]) for q in ("fx", "fy", "cx", "cy"))
            m = masks[v["Image"].split("/")[-1]].astype(np.uint8)
            a = edges_angle(m, fx, fy, cx, cy)
            if a is None:
                continue
            img = cv2.cvtColor(cv2.imread(os.path.join(folder, v["Image"])), cv2.COLOR_BGR2RGB)
            s = FX / ((fx + fy) / 2)
            size = (round(img.shape[1] * s), round(img.shape[0] * s))
            img, m = cv2.resize(img, size, interpolation=cv2.INTER_AREA), cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
            if img.shape[0] < CROP[0] or img.shape[1] < CROP[1]:
                continue
            xs.append(to_input(img, m, *centre_crop(img.shape)))
            angles.append(a)
            info.append((k, float(np.linalg.norm(parse_xyz(v["CameraLocation"]) - centre)) if "CameraLocation" in v else None))
        if not xs:
            rows.append({"tree": f"tree_{n}", "species": rec.get("Species", ""), "orb_dbh_cm": round(true_cm, 2),
                         "dbh_cm": "", "error_cm": "", "photos": 0})
            continue
        d = predict(model, xs, dev)
        per = 200 * d * np.sin(np.array(angles) / 2)
        for (k, td), dk, pk in zip(info, d, per):
            views.append({"tree": f"tree_{n}", "view": k, "dist_m": round(float(dk), 3),
                          "true_dist_m": "" if td is None else round(td, 3), "dbh_cm": round(float(pk), 2)})
        dbh = float(np.median(per))
        rows.append({"tree": f"tree_{n}", "species": rec.get("Species", ""), "orb_dbh_cm": round(true_cm, 2),
                     "dbh_cm": round(dbh, 2), "error_cm": round(dbh - true_cm, 2), "photos": len(xs)})
    return rows, views


def save_csv(path, rows):
    names = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=names)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pack", required=True, nargs="+", help="folders made by scripts/pack_orb.py (e.g. oct26, 5nov)")
    p.add_argument("--runs", required=True)
    p.add_argument("--seg-run", default=None, help="run folder of the trunk mask model whose encoder we start from")
    p.add_argument("--real", default=None, help="folder with Orb's real trees (Trees.json, images/, masks file)")
    p.add_argument("--real-masks", default="masks_seg15751364.npz")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--aug", choices=["basic", "strong"], default="basic",
                   help="strong: also make the renders look like phone photos (noise, JPEG, sharpening, gamma)")
    p.add_argument("--max-trees", type=int, default=None, help="only this many trees per split (tests)")
    p.add_argument("--allow-cpu", action="store_true")
    args = p.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not args.allow_cpu:
        sys.exit("No GPU found: submit jureca_train_distance.sbatch instead.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run = os.path.join(args.runs, "dist_" + os.environ.get("SLURM_JOB_ID", time.strftime("local_%Y%m%d_%H%M%S"))
                       + f"_seed{args.seed}")
    os.makedirs(run, exist_ok=True)
    print("run folder:", run, flush=True)

    packs = []
    for pack in args.pack:
        meta = json.load(open(os.path.join(pack, "meta.json")))
        records = json.load(open(os.path.join(pack, "trees.json")))
        sx = meta["size"][0] / meta["full_size"][0]
        keep = lambda t: (not t["multi_stem"] and t.get("empty_masks", 0) == 0  # noqa: E731
                          and camera_for(records[t["n"]]) is ORB_CAMERA)
        split = {s: [t for t in meta["trees"] if t["split"] == s and keep(t)] for s in ("train", "val", "test")}
        if args.max_trees:
            split = {s: v[:args.max_trees] for s, v in split.items()}
        packs.append({"pack": pack, "meta": meta, "records": records, "sx": sx, "split": split})
        print(f"{pack}: portrait one-stem trees {({s: len(v) for s, v in split.items()})}", flush=True)

    def photos(pk, trees):
        rows, labels, scales = [], [], []
        for t in trees:
            rec = pk["records"][t["n"]]
            c = breast_centre(rec)
            for k, v in enumerate(rec["Views"]):
                rows.append(t["row"] + k)
                labels.append(max(float(np.linalg.norm(parse_xyz(v["CameraLocation"]) - c)), 0.02))
                scales.append(FX / (float(v["fx"]) * pk["sx"]))
        return rows, np.array(labels), scales

    data = {s: torch.utils.data.ConcatDataset([Photos(pk["pack"], *photos(pk, pk["split"][s]), train=(s == "train"),
                                                      strong=(args.aug == "strong"))
                                               for pk in packs]) for s in ("train", "val")}
    print({s: len(d) for s, d in data.items()}, "photos", flush=True)
    load = {s: torch.utils.data.DataLoader(d, batch_size=args.batch_size, shuffle=(s == "train"), num_workers=args.workers,
                                           pin_memory=True, drop_last=(s == "train"), persistent_workers=args.workers > 0)
            for s, d in data.items()}

    seg_state = torch.load(os.path.join(args.seg_run, "best.pt"), map_location="cpu") if args.seg_run else None
    model = DistNet(seg_state).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(load["train"]))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        t0, total = time.time(), 0.0
        model.train()
        for x, y in load["train"]:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
            loss = F.smooth_l1_loss(out.float(), y, beta=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.detach())
        model.eval()
        errs = []
        with torch.no_grad():
            for x, y in load["val"]:
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                    out = model(x.to(dev)).float().cpu()
                errs.append(torch.abs(torch.exp(out - y) - 1))
        val = float(torch.median(torch.cat(errs)))
        history.append({"epoch": epoch, "train_loss": total / max(len(load["train"]), 1), "val_median_rel_err": val,
                        "seconds": round(time.time() - t0)})
        print(f"epoch {epoch}: train loss {history[-1]['train_loss']:.4f}  val distance error median {100 * val:.1f}%"
              f"  ({history[-1]['seconds']} s)", flush=True)
        if best is None or val < best:
            best = val
            torch.save(model.state_dict(), os.path.join(run, "best.pt"))
    model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=dev))

    summary = {"args": vars(args), "history": history, "best_val_median_rel_err": best}
    for pk in packs:
        name = os.path.basename(pk["pack"].rstrip("/"))
        test_rows, ratios = measure_synthetic(model, pk["pack"], pk["meta"], pk["records"], pk["split"]["test"], dev)
        save_csv(os.path.join(run, f"synthetic_test_{name}.csv"), test_rows)
        summary[f"synthetic_test_{name}"] = stats([r["error_cm"] for r in test_rows if r["error_cm"] != ""])
        summary[f"synthetic_test_{name}_distance_ratio_median"] = round(float(np.median(ratios)), 3) if ratios else None
        print(f"\nSYNTHETIC test trees of {name}, DBH from single photos (median over 7): "
              f"{fmt(summary[f'synthetic_test_{name}'])}")
        print(f"   distance model / true: median {summary[f'synthetic_test_{name}_distance_ratio_median']}", flush=True)

    if args.real:
        rows, views = measure_real(model, args.real, args.real_masks, dev)
        save_csv(os.path.join(run, "real_trees.csv"), rows)
        save_csv(os.path.join(run, "real_views.csv"), views)
        ratios = [v["dist_m"] / v["true_dist_m"] for v in views if v["true_dist_m"] != ""]
        summary["real_distance_ratio"] = {"median": round(float(np.median(ratios)), 3),
                                          "p25": round(float(np.percentile(ratios, 25)), 3),
                                          "p75": round(float(np.percentile(ratios, 75)), 3)} if ratios else None
        print("\nREAL trees (Haukadalur), no phone poses used:")
        print(f"   distance model / true (posed photos only): {summary['real_distance_ratio']}")
        for label, keep in (("all trees", lambda r: True), ("10 cm and over", lambda r: r["orb_dbh_cm"] >= 10),
                            ("under 10 cm", lambda r: r["orb_dbh_cm"] < 10)):
            s = stats([r["error_cm"] for r in rows if keep(r) and r["error_cm"] != ""])
            summary[f"real_{label.replace(' ', '_')}"] = s
            print(f"   {label}: {fmt(s)}")
        print("   for comparison, edges-only geometry with the phone poses: 39 trees MAE 3.85 cm, median 2.84, 56% within 3 cm")
        for r in sorted(rows, key=lambda r: r["orb_dbh_cm"]):
            print(f"   {r['tree']:8s} {r['species'] or '-':10s} orb {r['orb_dbh_cm']:5.1f}  model {r['dbh_cm']!s:>6s}"
                  f"  photos {r['photos']}")
    with open(os.path.join(run, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("saved in", run, flush=True)


if __name__ == "__main__":
    main()
