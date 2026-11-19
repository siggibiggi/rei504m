"""Trains the trunk mask model on a packed Orb dataset and measures the DBH it gives (Sprint 3).

Two steps: the model draws the trunk mask in each of a tree's 7 photos, then the DBH comes from the 7
masks and the cameras by geometry (scripts/mask_geometry.py; if the circle fit fails, its fallback; if
that fails too, the average training DBH is counted, so no tree is left out). The best epoch is the one
with the smallest DBH error on the validation trees, because the DBH is what Orb measures.
Before the test, two choices are made on the training and validation trees only: whether drawing each mask
4 times with the photo flipped (and averaging) helps on the validation trees, and what DBH to count when the
geometry fails (the typical DBH of the training trees where it fails: almost all stems of about 1 cm).
Then the test trees are measured once, next to the same geometry on Orb's own masks (the best the masks can
give) and guessing the average. The geometry finds the whole circle at breast height, so the distance of its
centre from the true centre is reported too (next to the point where the cameras look, without masks).
Small results are also copied to ~/rei504m_results.

Example on DEEP, always through sbatch (scripts/deep_train_seg.sbatch):
  python scripts/train_seg.py --pack $GROUP_DIR/processed/orb_oct21_640 --runs $GROUP_DIR/runs --seed 0
Measure a trained run again (no training; the first results are kept as *_first.*):
  python scripts/train_seg.py --pack ... --eval-only $GROUP_DIR/runs/seg_911486_seed0
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset
from check_projection import Tree, load_mask
from data.orb import TarIndex
from evaluate import breakdown, print_table
from mask_geometry import (
    LANDSCAPE_CAMERA,
    camera_for,
    centre_error_cm,
    distance_stats,
    is_multi_stem,
    measure_circle,
    start_point,
    tree_strip_boxes,
)
from seg_model import ARCHS, TrunkSegNet, strip_box

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)  # ImageNet colour mean
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def blur(x, sigma):
    k = 2 * int(3 * sigma) + 1
    return TF.gaussian_blur(x, [k, k], [sigma, sigma])


def augment(x, y, strong=False, hint=None):
    """Photo changes that keep the trunk where it is, and flips of photo and mask (and hint) together.

    strong=True makes the photos look less like one render style (the model must work on other photos too,
    in the end on a phone): stronger light, colour and contrast changes, and often a blurred background
    with a sharp trunk, like the depth of field in Orb's older renders and in portrait photos.
    Returns (x, y), or (x, y, hint) when a hint is given.
    """
    if strong:
        c, b = 0.6 + 0.8 * torch.rand(1), 0.5 * torch.rand(1) - 0.25
        gain, gamma, noise = 0.8 + 0.4 * torch.rand(3, 1, 1), 0.7 + 0.7 * torch.rand(1), 0.05 * torch.rand(1)
    else:
        c, b = 0.75 + 0.5 * torch.rand(1), 0.3 * torch.rand(1) - 0.15
        gain, gamma, noise = 0.9 + 0.2 * torch.rand(3, 1, 1), torch.ones(1), torch.full((1,), 0.03)
    if strong and torch.rand(1) < 0.5:  # background out of focus, trunk sharp (y is the share of trunk)
        x = y * x + (1 - y) * blur(x, float(1 + 4 * torch.rand(1)))
    mean = x.mean()
    x = ((x - mean) * c + mean + b) * gain  # contrast, brightness, colour
    x = x.clamp(0, 1) ** gamma
    if torch.rand(1) < 0.3:  # the whole photo slightly out of focus
        x = blur(x, float(0.5 + torch.rand(1))) if strong else \
            F.avg_pool2d(x[None], 3, stride=1, padding=1, count_include_pad=False)[0]
    x = (x + noise * torch.randn_like(x)).clamp(0, 1)  # sensor noise
    for dim in (-1, -2):
        if torch.rand(1) < 0.5:
            x, y = x.flip(dim), y.flip(dim)
            hint = hint.flip(dim) if hint is not None else None
    return (x, y) if hint is None else (x, y, hint)


def jitter_hint(h):
    """Training only: the hint made less exact (moved, thicker or thinner, sometimes missing). The hints of the
    training trees come from masks the first model learned on those very trees, so they are better than on
    new trees; the model must learn to correct the hint from the photo, not to copy it."""
    if torch.rand(1) < 0.15:
        return torch.zeros_like(h)
    dy, dx = (int(v) for v in torch.randint(-6, 7, (2,)))
    h = torch.roll(h, shifts=(dy, dx), dims=(-2, -1))
    k = int(torch.randint(0, 3, (1,)))
    if k:
        sign = 1 if torch.rand(1) < 0.5 else -1  # +1 thicker, -1 thinner
        h = sign * F.max_pool2d(sign * h[None], 2 * k + 1, stride=1, padding=k)[0]
    return h


class PackedViews(Dataset):
    """One item per photo of the given trees (trees with empty masks are left out of training).

    With hints (scripts/make_hints.py), each photo gets a 4th channel: where the trunk is according to the
    other photos and the cameras.
    """

    def __init__(self, pack, trees, augment=False, strong=False, hints=None, strip=None, landscape=()):
        """landscape: names of landscape trees (dataset_5nov); their trunk stands upright in the photo, so the
        breast-height strip (US22) is a band of rows there instead of columns."""
        self.pack, self.augment, self.strong, self.hints_path, self.strip = pack, augment, strong, hints, strip
        self.rows = [t["row"] + k for t in trees if t["empty_masks"] == 0 for k in range(7)]
        self.upright = {t["row"] + k for t in trees if t["name"] in set(landscape) for k in range(7)}
        if strip:  # strips of upright and sideways photos differ in shape, so they cannot share a batch: the
            self.rows = [r for r in self.rows if r not in self.upright]  # phone model trains on portrait photos
        self.images = self.masks = self.hints = None  # opened in each worker, so the memory maps are not copied

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(os.path.join(self.pack, "images.npy"), mmap_mode="r")
            self.masks = np.load(os.path.join(self.pack, "masks.npy"), mmap_mode="r")
            if self.hints_path:
                self.hints = np.load(self.hints_path, mmap_mode="r")
        r = self.rows[i]
        x = torch.from_numpy(np.array(self.images[r])).permute(2, 0, 1).float() / 255  # np.array: a writable copy
        y = torch.from_numpy(np.array(self.masks[r])).float()[None] / 255
        h = torch.from_numpy(np.array(self.hints[r])).float()[None] / 255 if self.hints is not None else None
        if self.strip:
            _, height_px, width_px = x.shape
            shift = int(torch.randint(-self.strip // 4, self.strip // 4 + 1, (1,))) if self.augment and self.strip >= 4 else 0
            sideways = r not in self.upright
            axis_len = width_px if sideways else height_px
            r0, r1, c0, c1 = strip_box(height_px, width_px, self.strip, center=axis_len // 2 + shift, sideways=sideways)
            x, y = x[:, r0:r1, c0:c1], y[:, r0:r1, c0:c1]
            h = h[:, r0:r1, c0:c1] if h is not None else None
        if self.augment:
            x, y, *rest = augment(x, y, self.strong, h)
            h = jitter_hint(rest[0]) if h is not None else None
        x = (x - MEAN) / STD
        return (torch.cat([x, h]) if h is not None else x), y


def loss_fn(logits, y):
    """Pixel by pixel (binary cross-entropy) plus overlap of the whole trunk (Dice)."""
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + dice.mean()


class Measurer:
    """Measures trees: the model's masks for the 7 photos, then the DBH by geometry."""

    def __init__(self, pack, meta, records, device, guess_cm, tar_index=None, hints=None, strip=None):
        self.images = np.load(os.path.join(pack, "images.npy"), mmap_mode="r")
        self.masks = np.load(os.path.join(pack, "masks.npy"), mmap_mode="r")
        self.hints = np.load(hints, mmap_mode="r") if hints else None  # the 4th channel, if the model reads one
        self.full = tuple(reversed(meta["full_size"]))  # (height, width) of Orb's photos
        self.records, self.device, self.guess_cm, self.tar_index = records, device, guess_cm, tar_index
        self.strip = strip   # if set, draw the mask only in a strip of this width around breast height (US22)
        self.flips = False   # draw each mask 4 times with the photo flipped, and average
        self.fail_cm = None  # DBH counted when the geometry fails (None: the average training DBH)
        # landscape trees (dataset_5nov): the photos are turned sideways for the mask model, which has only seen
        # sideways trunks, and the masks turned back (5nov sample, 40 landscape trees: mask IoU 0.465 -> 0.848)
        self.turn_landscape = True

    @torch.no_grad()
    def predict(self, model, row, turn=False, boxes=None):
        """Masks of the 7 photos of one tree: (at the packed size, at Orb's full size).

        boxes (US22, phone model): draw the mask only in each photo's breast-height strip (r0, r1, c0, c1).
        turn=True (landscape trees): each photo, or its strip, is turned a quarter to the left first (sky from
        the top to the left, like the portrait photos the model learned on) and its mask turned back.
        """
        x = torch.from_numpy(np.array(self.images[row:row + 7])).to(self.device)
        x = (x.permute(0, 3, 1, 2).float() / 255 - MEAN.to(self.device)) / STD.to(self.device)
        if self.hints is not None:
            h = torch.from_numpy(np.array(self.hints[row:row + 7])).to(self.device).float()[:, None] / 255
            x = torch.cat([x, h], 1)  # flipped together with the photo below
        _, _, height_px, width_px = x.shape
        if self.strip and boxes is None:
            boxes = [strip_box(height_px, width_px, self.strip)] * len(x)
        crops = [x[k, :, r0:r1, c0:c1] for k, (r0, r1, c0, c1) in enumerate(boxes)] if boxes else list(x)
        if turn:
            crops = [torch.rot90(c, 1, dims=(-2, -1)) for c in crops]
        same_shape = len({tuple(c.shape) for c in crops}) == 1
        dims = [[], [-1], [-2], [-1, -2]] if self.flips else [[]]

        def draw(x_in):
            prob_in = 0
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                for d in dims:  # flip the photo, draw the mask, flip the mask back
                    out = model(x_in.flip(d) if d else x_in).float()
                    prob_in = prob_in + torch.sigmoid(out.flip(d) if d else out)
            return prob_in / len(dims)  # scale probabilities, not logits: the 50 percent edge does not move

        # strips of different shapes (a tilted photo in a landscape tree) are drawn one at a time
        prob_in = list(draw(torch.stack(crops))) if same_shape else [draw(c[None])[0] for c in crops]
        if turn:
            prob_in = [torch.rot90(p, -1, dims=(-2, -1)) for p in prob_in]
        if boxes:
            prob = torch.zeros((len(x), 1, height_px, width_px), dtype=prob_in[0].dtype, device=prob_in[0].device)
            for k, (r0, r1, c0, c1) in enumerate(boxes):
                prob[k, :, r0:r1, c0:c1] = prob_in[k]
        else:
            prob = torch.stack(prob_in)
        small = (prob[:, 0] > 0.5).cpu().numpy()
        full = F.interpolate(prob, size=self.full, mode="bilinear", align_corners=False)[:, 0] > 0.5
        return small, list(full.cpu().numpy())

    def tree(self, model, t):
        record = self.records[t["n"]]
        landscape = camera_for(record) is LANDSCAPE_CAMERA
        tree = Tree(t["n"], record)
        height = record["GroundLevel"] + 1.3  # breast height
        boxes = (tree_strip_boxes(tree, camera_for(tree), height, self.images.shape[1:3], self.full, self.strip)
                 if self.strip else None)
        small, masks = self.predict(model, t["row"], turn=self.turn_landscape and landscape, boxes=boxes)
        target = np.asarray(self.masks[t["row"]:t["row"] + 7]) >= 128
        if boxes is not None:
            ious = [(s[r0:r1, c0:c1] & m[r0:r1, c0:c1]).sum() / (s[r0:r1, c0:c1] | m[r0:r1, c0:c1]).sum()
                    for s, m, (r0, r1, c0, c1) in zip(small, target, boxes) if m[r0:r1, c0:c1].any()]
        else:
            ious = [(s & m).sum() / (s | m).sum() for s, m in zip(small, target) if m.any()]
        tree.masks = [m if m.any() else None for m in masks]
        dbh, how, centre = self.dbh(tree, height)
        row = {"tree_id": t["name"], "species": t["species"], "split": t["split"], "multi_stem": t["multi_stem"],
               "camera": "landscape" if landscape else "portrait",
               "true_dbh_cm": round(t["dbh_cm"], 3), "pred_dbh_cm": round(dbh, 3),
               "error_cm": round(dbh - t["dbh_cm"], 3), "method": how,
               "centre_error_cm": centre_cm(tree, centre, height),
               "mask_iou": round(float(np.mean(ious)), 4) if ious else "",
               # where the cameras look, without any mask: what the centre from the masks must beat
               "aim_centre_error_cm": centre_cm(tree, aim(tree, height), height)}
        if self.tar_index is not None:  # the same geometry on Orb's own masks: the best the masks can give
            tree.masks = [load_mask(self.tar_index.read(v["TrunkMask"]), v, strict=False)
                          if self.tar_index.has(v["TrunkMask"]) else None for v in tree.views]
            ref, ref_how, ref_centre = self.dbh(tree, height)  # counted the same way as the model, guesses included
            row.update(orb_mask_dbh_cm=round(ref, 3), orb_mask_error_cm=round(ref - t["dbh_cm"], 3),
                       orb_mask_method=ref_how, orb_mask_centre_error_cm=centre_cm(tree, ref_centre, height))
        return row

    def dbh(self, tree, height):
        """DBH in cm, how it was found, and the trunk centre (x, z) at breast height. A tree whose geometry fails
        or breaks counts fail_cm (if set) or the average training DBH, so no tree is left out; its centre is then
        where the cameras look (None if the geometry broke)."""
        try:
            dbh, how, centre = measure_circle(tree, camera_for(tree), height)
        except Exception as e:  # one strange tree must not stop the run
            print(f"  geometry error on tree_{tree.number}: {e!r}", flush=True)
            dbh, how, centre = None, "", None
        fail = self.fail_cm if self.fail_cm is not None else self.guess_cm
        return (dbh, how, centre) if dbh is not None else (fail, "guess", centre)

    def trees(self, model, trees):
        model.eval()
        return [self.tree(model, t) for t in trees]


def aim(tree, height):
    """Where the cameras look on the ground plane (x, z), or None if that cannot be worked out."""
    try:
        return start_point(tree, camera_for(tree), height)[[0, 2]]
    except Exception:
        return None


def centre_cm(tree, centre, height):
    """How far a centre is from the true trunk centre at breast height, in cm ('' when there is no centre, and
    for two-stem trees, whose circles in Trees.json mix both stems)."""
    if centre is None or is_multi_stem(tree):
        return ""
    return round(centre_error_cm(tree, centre, height), 3)


def stats(errors):
    e = np.asarray(errors, dtype=float)
    if not len(e):
        return {"trees": 0}
    a = np.abs(e)
    return {"trees": len(e), "mae_cm": float(a.mean()), "median_abs_cm": float(np.median(a)),
            "rmse_cm": float(np.sqrt((a ** 2).mean())), "within_3cm_pct": float(100 * (a <= 3).mean()),
            "bias_cm": float(e.mean())}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pack", required=True, help="folder made by scripts/pack_orb.py")
    p.add_argument("--runs", default="runs")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8, help="CPU cores that load photos in parallel")
    p.add_argument("--aug", choices=["basic", "strong"], default="basic",
                   help="photo changes in training: basic, or strong (other light, blurred background)")
    p.add_argument("--no-pretrained", action="store_true", help="start from random weights (tests only)")
    p.add_argument("--no-orb-masks", action="store_true", help="skip the comparison with Orb's own masks")
    p.add_argument("--copy-to", default="~/rei504m_results", help="small results are copied here ('' = no copy)")
    p.add_argument("--allow-cpu", action="store_true", help="only for small local tests")
    p.add_argument("--eval-only", default=None, metavar="RUN_DIR",
                   help="no training: measure the best.pt of this run again with the choices above")
    p.add_argument("--hints", default=None, help="hints.npy from scripts/make_hints.py: the model then reads the "
                   "photo and where the other photos and the cameras put the trunk")
    p.add_argument("--init", default=None, metavar="RUN_DIR",
                   help="start from the best.pt of this run instead of the ImageNet weights")
    p.add_argument("--arch", choices=list(ARCHS), default="resnet18",
                   help="mask model architecture: resnet18 (default) or light (faster phone model, US22)")
    p.add_argument("--strip", type=int, default=None, metavar="PX",
                   help="draw the mask only in a strip of PX pixels around breast height (US22)")
    args = p.parse_args(argv)

    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("No GPU found. Submit scripts/deep_train_seg.sbatch instead of running this on a login node.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True  # the photo size never changes, so cuDNN may pick its fastest method
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.eval_only:
        run_dir = args.eval_only.rstrip("/\\")
        run_name = os.path.basename(run_dir)
    else:
        tag = "seg" if args.arch == "resnet18" else f"seg_{args.arch}"
        if args.strip:
            tag += f"_strip{args.strip}"
        run_name = f"{tag}_" + os.environ.get("SLURM_JOB_ID", time.strftime("local_%Y%m%d_%H%M%S")) + f"_seed{args.seed}"
        run_dir = os.path.join(args.runs, run_name)
        os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(args.pack, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(args.pack, "trees.json")) as f:
        records = json.load(f)
    by_split = {s: [t for t in meta["trees"] if t["split"] == s] for s in ("train", "val", "test")}
    guess_cm = float(np.mean([t["dbh_cm"] for t in by_split["train"] if not t["multi_stem"]]))
    tar_index = None
    if not args.no_orb_masks:
        if os.path.exists(meta["tar"]):
            tar_index = TarIndex(meta["tar"], os.path.join(args.pack, "tar_index.json"))
        else:
            print(f"note: {meta['tar']} not found, so no comparison with Orb's own masks", flush=True)
    if args.hints and np.load(args.hints, mmap_mode="r").shape != np.load(os.path.join(args.pack, "masks.npy"),
                                                                         mmap_mode="r").shape:
        sys.exit(f"{args.hints} does not belong to this pack (one hint per photo, at the size of its masks)")
    measure = Measurer(args.pack, meta, records, device, guess_cm, hints=args.hints, strip=args.strip)
    val_trees = [t for t in by_split["val"] if not t["multi_stem"]]
    in_channels = 4 if args.hints else 3
    if args.eval_only:
        state = torch.load(os.path.join(run_dir, "best.pt"), map_location=device)
        if state["stem.0.weight"].shape[1] != in_channels:
            sys.exit("this run reads hints: pass --hints" if in_channels == 3 else "this run reads no hints: leave out --hints")
        arch = "resnet18" if any(k.startswith("enc4.") for k in state) else "light"
        model = TrunkSegNet(pretrained=False, in_channels=in_channels, arch=arch).to(device)
        model.load_state_dict(state)
        trained = {}
        if os.path.exists(os.path.join(run_dir, "summary.json")):
            with open(os.path.join(run_dir, "summary.json")) as f:
                trained = {k: v for k, v in json.load(f).items() if not k.startswith("test_")}
            if args.strip is None and trained.get("strip"):
                measure.strip = trained["strip"]
            elif args.strip is not None:
                trained["strip"] = args.strip
            if trained.get("hints") and os.path.basename(trained["hints"]) != os.path.basename(args.hints or ""):
                print(f"note: this run was trained with {trained['hints']}, now measured with {args.hints}", flush=True)
            for name in ("summary.json", "predictions_test.csv", "breakdown_test.json"):  # keep the first results
                first = os.path.join(run_dir, name.replace(".", "_first.", 1))
                if os.path.exists(os.path.join(run_dir, name)) and not os.path.exists(first):
                    shutil.copy(os.path.join(run_dir, name), first)
        return finish(args, model, measure, by_split, val_trees, guess_cm, tar_index, run_dir, run_name, trained, None)

    g = torch.Generator()
    g.manual_seed(args.seed)
    landscape = [t["name"] for t in meta["trees"] if camera_for(records[t["n"]]) is LANDSCAPE_CAMERA]
    train_data = PackedViews(args.pack, by_split["train"], augment=True, strong=args.aug == "strong",
                             hints=args.hints, strip=args.strip, landscape=landscape)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=g, drop_last=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0,
                        pin_memory=device.type == "cuda")
    model = TrunkSegNet(pretrained=not (args.no_pretrained or args.init), in_channels=in_channels, arch=args.arch)
    if args.init:  # a 3-channel model's weights fit too: the hint channel then starts at zero
        model.load_weights(torch.load(os.path.join(args.init, "best.pt"), map_location="cpu"))
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)  # the learning rate falls over time
    use_amp = device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):  # PyTorch 2.1 on DEEP
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    print(f"device {device}, arch {args.arch}, {sum(x.numel() for x in model.parameters()) / 1e6:.1f} million numbers, "
          f"{len(train_data)} training photos, val {len(val_trees)} trees, test {len(by_split['test'])} trees, "
          f"seed {args.seed}, {args.aug} photo changes"
          + (f", strip {args.strip} px" if args.strip else "")
          + (f", hints {args.hints}" if args.hints else "") + (f", starting from {args.init}" if args.init else ""),
          flush=True)

    history, best, start = [], (float("inf"), 0), time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        sched.step()
        rows = measure.trees(model, val_trees)
        val = stats([r["error_cm"] for r in rows])
        iou = float(np.mean([r["mask_iou"] for r in rows if r["mask_iou"] != ""])) if rows else 0.0
        history.append({"epoch": epoch, "train_loss": total / max(len(loader), 1), "val_mask_iou": iou, **val})
        print(f"epoch {epoch:3d}  loss {history[-1]['train_loss']:.4f}  val mask IoU {iou:.3f}  "
              f"val DBH error {val.get('mae_cm', float('nan')):.2f} cm  ({time.time() - start:.0f} s so far)", flush=True)
        mae = val.get("mae_cm", float("nan"))
        # keep the epoch with the smallest DBH error on the val trees (the first epoch is always saved)
        if epoch == 1 or (math.isfinite(mae) and mae < best[0]):
            best = (mae if math.isfinite(mae) else float("inf"), epoch)
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    trained = {"method": "trunk mask model + geometry", "arch": args.arch, "strip": args.strip,
               "pack": args.pack, "epochs": args.epochs,
               "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed, "aug": args.aug, "best_epoch": best[1],
               "hints": args.hints, "init": args.init,
               "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "seconds": round(time.time() - start, 1), "numbers": sum(x.numel() for x in model.parameters())}
    return finish(args, model, measure, by_split, val_trees, guess_cm, tar_index, run_dir, run_name, trained, history)


def finish(args, model, measure, by_split, val_trees, guess_cm, tar_index, run_dir, run_name, trained, history):
    """Choices on train and val trees only, then the test trees once, the files and the report."""
    measure.tar_index, measure.fail_cm = None, None
    plain = stats([r["error_cm"] for r in measure.trees(model, val_trees)])
    measure.flips = True
    flipped = stats([r["error_cm"] for r in measure.trees(model, val_trees)])
    measure.flips = flipped.get("mae_cm", float("inf")) < plain.get("mae_cm", float("inf"))
    print(f"val DBH error: {plain.get('mae_cm', float('nan')):.2f} cm plain, {flipped.get('mae_cm', float('nan')):.2f} cm "
          f"with 4 flipped masks -> flips {'on' if measure.flips else 'off'}", flush=True)
    if any(camera_for(measure.records[t["n"]]) is LANDSCAPE_CAMERA for t in val_trees):
        # landscape trees: turn their photos sideways for the mask model, or not? chosen on the val trees too
        best = min(plain.get("mae_cm", float("inf")), flipped.get("mae_cm", float("inf")))
        measure.turn_landscape = False
        upright = stats([r["error_cm"] for r in measure.trees(model, val_trees)])
        measure.turn_landscape = not upright.get("mae_cm", float("inf")) < best
        print(f"val DBH error: {best:.2f} cm with landscape photos turned, {upright.get('mae_cm', float('nan')):.2f} cm "
              f"as they are -> turn {'on' if measure.turn_landscape else 'off'}", flush=True)
    train_one = [t for t in by_split["train"] if not t["multi_stem"]]
    failed = [r["true_dbh_cm"] for r in measure.trees(model, train_one) if r["method"] == "guess"]
    measure.fail_cm = float(np.median(failed)) if failed else None
    print(f"geometry fails on {len(failed)} of {len(train_one)} training trees"
          + (f" (median DBH {measure.fail_cm:.2f} cm): that DBH is counted when it fails" if failed else ""), flush=True)

    measure.tar_index = tar_index
    test = measure.trees(model, by_split["test"])
    one = [r for r in test if not r["multi_stem"]]
    two = [r for r in test if r["multi_stem"]]
    fields = ["tree_id", "species", "split", "multi_stem", "camera", "true_dbh_cm", "pred_dbh_cm", "error_cm", "method",
              "centre_error_cm", "mask_iou", "orb_mask_dbh_cm", "orb_mask_error_cm", "orb_mask_method",
              "orb_mask_centre_error_cm", "aim_centre_error_cm"]
    with open(os.path.join(run_dir, "predictions_test.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(test)
    parts = breakdown(one, guess_cm) if one else {}
    with open(os.path.join(run_dir, "breakdown_test.json"), "w") as f:
        json.dump(parts, f, indent=1)
    ious = [r["mask_iou"] for r in one if r["mask_iou"] != ""]
    centred = [r for r in one if r["centre_error_cm"] != "" and r["aim_centre_error_cm"] != ""]
    fitted = [r for r in centred if r["method"] == "fit"]
    summary = {
        **trained,
        "flips": measure.flips, "val_plain": plain, "val_flips": flipped, "turn_landscape": measure.turn_landscape,
        "failure_dbh_cm": measure.fail_cm, "training_trees_failed": len(failed),
        "test_one_stem": stats([r["error_cm"] for r in one]),
        "test_by_camera": {c: stats([r["error_cm"] for r in one if r["camera"] == c]) for c in ("portrait", "landscape")},
        "test_methods": {m: sum(r["method"] == m for r in one) for m in ("fit", "fallback", "guess")},
        "test_mask_iou": float(np.mean(ious)) if ious else None,
        "test_orb_masks": stats([r["orb_mask_error_cm"] for r in one if "orb_mask_error_cm" in r]),
        "test_orb_masks_methods": {m: sum(r.get("orb_mask_method") == m for r in one) for m in ("fit", "fallback", "guess")},
        "test_guess_average": {"guess_dbh_cm": guess_cm, **stats([guess_cm - r["true_dbh_cm"] for r in one])},
        "test_two_stem": stats([r["error_cm"] for r in two]),
        # the whole circle at breast height, not only its diameter: how far its centre is from the true one.
        # Every tree gets a centre (where the circle fit fails, the point where the cameras look), and the
        # circle fit alone is compared with that point on the same trees, so it shows what the masks add.
        "test_centre": distance_stats([r["centre_error_cm"] for r in centred]),
        "test_centre_fit": distance_stats([r["centre_error_cm"] for r in fitted]),
        "test_centre_where_cameras_look": distance_stats([r["aim_centre_error_cm"] for r in fitted]),
        "test_orb_masks_centre": distance_stats([r["orb_mask_centre_error_cm"] for r in one
                                                 if r.get("orb_mask_centre_error_cm", "") != ""]),
    }
    if history is not None:
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    t, o, gs = summary["test_one_stem"], summary["test_orb_masks"], summary["test_guess_average"]
    if t.get("trees"):
        print(f"\nTEST ({t['trees']} one-stem trees, best epoch {trained.get('best_epoch', '?')}): DBH MAE {t['mae_cm']:.2f} cm "
              f"(median {t['median_abs_cm']:.2f}), RMSE {t['rmse_cm']:.2f} cm, within 3 cm {t['within_3cm_pct']:.0f}%, "
              f"bias {t['bias_cm']:+.2f} cm. Measured by: {summary['test_methods']}", flush=True)
        for cam, c in summary["test_by_camera"].items():
            if c.get("trees") and summary["test_by_camera"]["landscape"].get("trees"):
                print(f"  {cam} trees ({c['trees']}): MAE {c['mae_cm']:.2f} cm (median {c['median_abs_cm']:.2f}), "
                      f"within 3 cm {c['within_3cm_pct']:.0f}%", flush=True)
        if o.get("trees"):
            print(f"SAME GEOMETRY ON ORB'S MASKS (the best the masks can give, {o['trees']} trees): "
                  f"MAE {o['mae_cm']:.2f} cm, within 3 cm {o['within_3cm_pct']:.0f}%. "
                  f"Measured by: {summary['test_orb_masks_methods']}", flush=True)
        print(f"GUESS AVERAGE ({gs['guess_dbh_cm']:.1f} cm): MAE {gs['mae_cm']:.2f} cm, "
              f"within 3 cm {gs['within_3cm_pct']:.0f}%", flush=True)
        for name, c in (("TRUNK CENTRE at breast height, model's masks", summary["test_centre"]),
                        ("  same on Orb's masks", summary["test_orb_masks_centre"]),
                        ("  model's masks, circle fit only", summary["test_centre_fit"]),
                        ("  where the cameras look, same trees (no masks)", summary["test_centre_where_cameras_look"])):
            if c.get("trees"):
                print(f"{name}: {c['median_cm']:.2f} cm from the true centre (median; mean {c['mean_cm']:.2f}, "
                      f"90% below {c['p90_cm']:.2f}), within 3 cm {c['within_3cm_pct']:.0f}% ({c['trees']} trees)",
                      flush=True)
        if ious:
            print(f"Mask IoU on the test photos: {np.mean(ious):.3f}", flush=True)
        print_table("TEST by species", parts["by_species"])
        print_table("TEST by tree size (true DBH)", parts["by_size"])
    print(f"\nResults in {run_dir}", flush=True)
    if args.copy_to:  # small files only: scratch is deleted after 90 days and is easier to reach from home
        dest = os.path.join(os.path.expanduser(args.copy_to), run_name)
        os.makedirs(dest, exist_ok=True)
        for name in ("summary.json", "history.json", "predictions_test.csv", "breakdown_test.json"):
            if os.path.exists(os.path.join(run_dir, name)):
                shutil.copy(os.path.join(run_dir, name), dest)
        print(f"Copied the small result files to {dest}", flush=True)
    return summary


if __name__ == "__main__":
    main()
