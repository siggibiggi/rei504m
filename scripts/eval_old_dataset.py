"""The two-step method on the old dataset's test trees: a fair comparison with the Sprint 2 model.

The Sprint 2 model reached 3.69 cm on the 531 test trees of Orb's old dataset (5k_unique, run 910922).
The trunk mask model needs masks only for training, so a model trained on dataset_oct21 can measure the
same 531 trees: it draws the masks of their 7 photos, and the DBH comes from geometry. The old dataset
has no masks, so the camera reading is first checked against the masks the model draws on a few trees
(scripts/check_projection.py); ORB_CAMERA is used unless another reading fits clearly better.
A tree where the geometry fails counts the DBH chosen in training (failure_dbh_cm in the run's summary).

On DEEP, through sbatch (scripts/deep_eval_old.sbatch), about 5 to 10 minutes:
  python scripts/eval_old_dataset.py --run $GROUP_DIR/runs/seg_911486_seed0 \
      --data-root /p/scratch/joaiml/orb/datasets/5k_unique --split $GROUP_DIR/processed/orb5k_split.json
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import check_projection as cp
from data.orb import is_multi_stem
from evaluate import breakdown, print_table
from mask_geometry import ORB_CAMERA, measure_dbh, measure_views
from seg_model import TrunkSegNet
from train_seg import MEAN, STD, stats

CLEARLY_BETTER = 0.02  # another camera reading is used only if its IoU is this much higher


class OldPhotos(Dataset):
    """The 7 photos of a tree from the old dataset, made as small as the packed training photos."""

    def __init__(self, data_root, records, numbers, size):
        self.data_root, self.records, self.numbers, self.size = data_root, records, numbers, size

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, i):
        n = self.numbers[i]
        photos = []
        for v in self.records[n]["Views"]:
            name = v.get("Image", f"images/tree_{n}_view_{len(photos)}.png")
            img = Image.open(os.path.join(self.data_root, name)).convert("RGB")
            photos.append(np.asarray(img.resize(self.size, Image.BILINEAR, reducing_gap=2.0)))
        return n, torch.from_numpy(np.stack(photos))


@torch.no_grad()
def predict(model, photos, device, full):
    """[7, H, W, 3] uint8 -> list of 7 full-size masks (probability above 0.5)."""
    x = (photos.to(device).permute(0, 3, 1, 2).float() / 255 - MEAN.to(device)) / STD.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        prob = torch.sigmoid(model(x).float())
    return list((F.interpolate(prob, size=full, mode="bilinear", align_corners=False)[:, 0] > 0.5).cpu().numpy())


def with_lens(record):
    """Old views may lack the lens values: they are the same as in dataset_oct21 (DATA_CONTRACT.md, section 1)."""
    for v in record["Views"]:
        for k, default in (("fx", 640), ("fy", 640), ("cx", 640), ("cy", 360)):
            v.setdefault(k, default)
    return record


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="trained run folder with best.pt and summary.json")
    p.add_argument("--data-root", required=True, help="old dataset folder with Trees.json and images/")
    p.add_argument("--split", required=True, help="the old split (orb5k_split.json)")
    p.add_argument("--which", choices=["test", "val"], default="test",
                   help="val: the old validation trees, for choosing settings; test: only for the final comparison")
    p.add_argument("--trees", default=None, help="Trees.json (default: <data-root>/Trees.json)")
    p.add_argument("--size", type=int, nargs=2, default=[640, 360], help="photo size the model was trained on")
    p.add_argument("--check-trees", type=int, default=5, help="test trees used to check the camera reading")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--pictures", default=os.path.expanduser("~/old_check"),
                   help="folder for pictures of the camera-check trees: photo, model's mask, true trunk ('' = none)")
    p.add_argument("--allow-cpu", action="store_true", help="only for small local tests")
    args = p.parse_args(argv)

    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("No GPU found. Submit scripts/deep_eval_old.sbatch instead of running this on a login node.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.time()
    with open(os.path.join(args.run, "summary.json")) as f:
        trained = json.load(f)
    fail_cm = trained.get("failure_dbh_cm")
    model = TrunkSegNet(pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(os.path.join(args.run, "best.pt"), map_location=device))

    with open(args.trees or os.path.join(args.data_root, "Trees.json")) as f:
        records = [with_lens(r) for r in json.load(f)["Elements"]]
    with open(args.split) as f:
        split = json.load(f)
    numbers = [int(name.split("_")[-1]) for name in split[args.which]]
    train_dbh = [100 * records[int(name.split("_")[-1])]["DBH"] for name in split["train"]]
    guess_cm = float(np.mean(train_dbh))
    fail_cm = fail_cm if fail_cm is not None else guess_cm
    v0 = records[numbers[0]]["Views"][0]
    full = (round(2 * v0["cy"]), round(2 * v0["cx"]))
    print(f"device {device}, model from {args.run}, {len(numbers)} old {args.which} trees, "
          f"DBH counted when the geometry fails {fail_cm:.2f} cm", flush=True)

    loader = DataLoader(OldPhotos(args.data_root, records, numbers, tuple(args.size)), batch_size=None,
                        num_workers=args.workers)
    masks = {}
    for n, photos in loader:
        masks[int(n)] = predict(model, photos, device, full)

    # which camera reading fits the masks the model drew? (no true DBH is used for this)
    check = []
    for n in numbers[:args.check_trees]:
        t = cp.Tree(n, records[n])
        t.masks = masks[n]
        check.append(t)
    results, _, _ = cp.search(check)
    orb_iou = cp.score(ORB_CAMERA, check, {(t.number, k): m for t in check for k, m in enumerate(t.masks)}, 1.0)[0]
    best_iou = results[0]["iou"] if results else float("nan")
    best_kind = cp.kind(results[0]) if results else "none found"
    camera = results[0]["conv"] if results and best_iou - orb_iou >= CLEARLY_BETTER else ORB_CAMERA
    print(f"camera check on {len(check)} trees: ORB_CAMERA IoU {orb_iou:.3f}; best reading IoU {best_iou:.3f} "
          f"({best_kind}) -> using {'ORB_CAMERA' if camera is ORB_CAMERA else camera.describe()}", flush=True)

    if args.pictures:  # photo, the model's mask (green) and the trunk drawn from Trees.json (red)
        os.makedirs(args.pictures, exist_ok=True)
        for t in check:
            t.photos = [Image.open(os.path.join(args.data_root, v.get("Image", f"images/tree_{t.number}_view_{k}.png")))
                        for k, v in enumerate(t.record["Views"])]
            path = os.path.join(args.pictures, f"old_{args.which}_tree_{t.number}.png")
            ious = cp.save_picture(t, camera, path)
            print(f"picture {path} (IoU per view {', '.join(f'{x:.2f}' for x in ious)})", flush=True)

    rows = []
    for n in numbers:
        t = cp.Tree(n, records[n])
        t.masks = [m if m.any() else None for m in masks[n]]
        height = records[n]["GroundLevel"] + 1.3
        try:
            dbh, how = measure_dbh(t, camera, height)
        except Exception as e:  # one strange tree must not stop the run
            print(f"  geometry error on tree_{n}: {e!r}", flush=True)
            dbh, how = None, ""
        if dbh is None:
            dbh, how = fail_cm, "guess"
        true_cm = 100 * records[n]["DBH"]
        try:  # the model's mask width against the trunk drawn from Trees.json, at breast height
            views = measure_views(t, camera, height)
        except Exception:
            views = []
        ratio = float(np.median([v["width_ratio"] for v in views])) if views else None
        rows.append({"tree_id": f"tree_{n}", "species": records[n]["Species"], "multi_stem": is_multi_stem(records[n]),
                     "true_dbh_cm": round(true_cm, 3), "pred_dbh_cm": round(dbh, 3),
                     "error_cm": round(dbh - true_cm, 3), "method": how,
                     "width_ratio": round(ratio, 3) if ratio is not None else ""})

    with open(os.path.join(args.run, f"predictions_old_{args.which}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    parts = breakdown(rows, guess_cm)
    summary = {"run": args.run, "which": args.which, "old_trees": len(rows), "camera": camera.describe(),
               "camera_check_iou": {"orb_camera": orb_iou, "best": best_iou, "best_kind": best_kind},
               "failure_dbh_cm": fail_cm, "test": stats([r["error_cm"] for r in rows]),
               "width_ratio_median": float(np.median([r["width_ratio"] for r in rows if r["width_ratio"] != ""]))
               if any(r["width_ratio"] != "" for r in rows) else None,
               "methods": {m: sum(r["method"] == m for r in rows) for m in ("fit", "fallback", "guess")},
               "guess_average": {"guess_dbh_cm": guess_cm, **stats([guess_cm - r["true_dbh_cm"] for r in rows])},
               "sprint2_model_same_trees_mae_cm": 3.69, "seconds": round(time.time() - start, 1)}
    with open(os.path.join(args.run, f"summary_old_{args.which}.json"), "w") as f:
        json.dump({**summary, "breakdown": parts}, f, indent=1)

    s, g = summary["test"], summary["guess_average"]
    print(f"\nOLD DATASET {args.which.upper()} ({s['trees']} trees, the same as run 910922): DBH MAE {s['mae_cm']:.2f} cm "
          f"(median {s['median_abs_cm']:.2f}), RMSE {s['rmse_cm']:.2f} cm, within 3 cm {s['within_3cm_pct']:.0f}%, "
          f"bias {s['bias_cm']:+.2f} cm. Measured by: {summary['methods']}", flush=True)
    print("SPRINT 2 MODEL ON THE SAME TREES: " + ("MAE 3.69 cm, within 3 cm 50%" if args.which == "test"
          else "MAE 3.74 cm"), flush=True)
    if summary["width_ratio_median"] is not None:
        print(f"Model's mask width / trunk width from Trees.json at breast height: median "
              f"{summary['width_ratio_median']:.3f} (on the new dataset, Orb's masks gave 1.003)", flush=True)
    print(f"GUESS AVERAGE ({g['guess_dbh_cm']:.1f} cm): MAE {g['mae_cm']:.2f} cm", flush=True)
    print_table(f"OLD {args.which.upper()} by species", parts["by_species"])
    print_table(f"OLD {args.which.upper()} by tree size (true DBH)", parts["by_size"])
    print(f"\nResults in {args.run} (predictions_old_{args.which}.csv, summary_old_{args.which}.json)", flush=True)
    return summary


if __name__ == "__main__":
    main()
