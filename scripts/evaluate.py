"""Accuracy by species and tree size for a finished training run (US12, Sprint 3).

Loads best.pt from a run folder, predicts every tree of the chosen splits and writes,
next to best.pt:
  predictions_<split>.csv  one row per tree: species, true and predicted DBH, errors
  breakdown_<split>.json   MAE, RMSE, within 3 cm and bias, for all trees, per species and per size group
Nothing is trained here, so the same run can be checked as often as needed.

Example on DEEP, always through sbatch (see scripts/deep_evaluate.sbatch):
  RUN=train_resnet_910922 NPZ=orb5k_v2.npz SPLIT=orb5k_split.json \
      DATA_ROOT=/p/scratch/joaiml/orb/datasets/5k_unique sbatch scripts/deep_evaluate.sbatch
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from data.loader import make_loader
from metrics import batch_errors, dbh_from_circles, dbh_stats
from train import K, TinyCircleModel, to_device

SIZE_EDGES_CM = (15, 25, 35, 45)  # DBH groups: under 15, 15 to 25, ..., 45 cm and over


def build_model(name):
    if name == "tiny":
        return TinyCircleModel()
    from model import TreeDBHModel  # all weights come from best.pt, so nothing is downloaded
    return TreeDBHModel(num_circles=K, pretrained=False)


def size_group(dbh_cm, edges=SIZE_EDGES_CM):
    """Name of the DBH group a tree belongs to, for example '15 to 25 cm'."""
    if dbh_cm < edges[0]:
        return f"under {edges[0]} cm"
    for low, high in zip(edges, edges[1:]):
        if dbh_cm < high:
            return f"{low} to {high} cm"
    return f"{edges[-1]} cm and over"


@torch.no_grad()
def predict(model, loader, device, species):
    """One row per tree. error_cm is predicted minus true DBH, so a negative bias means too thin."""
    model.eval()
    rows = []
    for batch in loader:
        ids = batch["tree_id"]
        batch = to_device(batch, device)
        pred = model(batch["views"], batch["view_mask"])
        dbh_pred = 100 * dbh_from_circles(pred)
        dbh_true = 100 * batch["dbh"]
        # height of the circle the DBH is read from (0 = breast height), to follow the read-out (R14)
        idx = pred[..., 1].abs().argmin(dim=1)
        readout = 100 * pred[torch.arange(len(ids)), idx, 1]
        errs = batch_errors(pred, batch)
        for i, tree in enumerate(ids):
            rows.append({
                "tree_id": tree, "species": species[tree],
                "true_dbh_cm": round(dbh_true[i].item(), 3), "pred_dbh_cm": round(dbh_pred[i].item(), 3),
                "error_cm": round((dbh_pred[i] - dbh_true[i]).item(), 3),
                "readout_height_cm": round(readout[i].item(), 2),
                "radius_error_cm": round(errs["radius_error_cm"][i].item(), 3),
                "centre_error_cm": round(errs["centre_error_cm"][i].item(), 3),
            })
    return rows


def group_stats(rows, guess_cm):
    """The report numbers for a group of trees, next to guessing the average training DBH."""
    err = torch.tensor([r["error_cm"] for r in rows])
    true = torch.tensor([r["true_dbh_cm"] for r in rows])
    return {**dbh_stats(err), "bias_cm": err.mean().item(),
            "guess_mae_cm": (true - guess_cm).abs().mean().item()}


def breakdown(rows, guess_cm, edges=SIZE_EDGES_CM):
    by_species, by_size = {}, {}
    for r in rows:
        by_species.setdefault(r["species"], []).append(r)
        by_size.setdefault(size_group(r["true_dbh_cm"], edges), []).append(r)
    order = [f"under {edges[0]} cm"] + [f"{a} to {b} cm" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]} cm and over"]
    return {
        "all": group_stats(rows, guess_cm),
        "by_species": {s: group_stats(g, guess_cm)
                       for s, g in sorted(by_species.items(), key=lambda kv: -len(kv[1]))},
        "by_size": {s: group_stats(by_size[s], guess_cm) for s in order if s in by_size},
    }


def print_table(title, groups):
    print(f"\n{title}", flush=True)
    print(f"  {'group':<22}{'trees':>6}{'MAE cm':>9}{'RMSE cm':>9}{'within 3 cm':>13}{'bias cm':>9}{'guess MAE':>11}")
    for name, s in groups.items():
        print(f"  {name:<22}{s['trees']:>6}{s['dbh_mae_cm']:>9.2f}{s['dbh_rmse_cm']:>9.2f}"
              f"{s['dbh_within_3cm_pct']:>12.0f}%{s['bias_cm']:>9.2f}{s['guess_mae_cm']:>11.2f}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run folder with best.pt (and summary.json)")
    p.add_argument("--data-root", required=True, help="folder the image paths start from")
    p.add_argument("--npz", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--splits", nargs="+", choices=["test", "val"], default=["test", "val"],
                   help="train is left out: its loader shuffles and augments the photos")
    p.add_argument("--model", choices=["tiny", "resnet"], default=None,
                   help="default: the model named in the run's summary.json")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--allow-cpu", action="store_true",
                   help="only for small local tests; on JSC this script runs on a GPU node through sbatch")
    p.add_argument("--out", default=None, help="folder for the results (default: the run folder); use another one "
                   "when the run is measured on other data, so its first results are kept")
    args = p.parse_args(argv)
    out = args.out or args.run
    os.makedirs(out, exist_ok=True)

    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("No GPU found. Submit scripts/deep_evaluate.sbatch instead of running this on a login node.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary_path = os.path.join(args.run, "summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
    name = args.model or summary.get("model", "resnet")
    model = build_model(name).to(device)
    model.load_state_dict(torch.load(os.path.join(args.run, "best.pt"), map_location=device, weights_only=True))

    d = np.load(args.npz)
    species = dict(zip(d["tree_id"].tolist(), d["species"].tolist()))
    with open(args.split) as f:
        train_ids = set(json.load(f)["train"])
    keep = [i for i, t in enumerate(d["tree_id"].tolist()) if t in train_ids]
    guess_cm = 100 * float(d["dbh"][keep].mean())  # the guess-the-average baseline, as in train.py
    print(f"device {device}, model {name}, run {args.run}, average training DBH {guess_cm:.1f} cm", flush=True)

    for split in args.splits:
        loader = make_loader(args.data_root, args.npz, args.split, split,
                             batch_size=args.batch_size, num_workers=args.workers)
        rows = predict(model, loader, device, species)
        if not rows:
            print(f"\n{split.upper()}: no trees in this split, skipped", flush=True)
            continue
        result = {"run": args.run, "split": split, "model": name, "guess_dbh_cm": guess_cm,
                  "size_edges_cm": list(SIZE_EDGES_CM), **breakdown(rows, guess_cm)}

        with open(os.path.join(out, f"predictions_{split}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(out, f"breakdown_{split}.json"), "w") as f:
            json.dump(result, f, indent=1)

        a = result["all"]
        print(f"\n{split.upper()} ({a['trees']} trees): DBH MAE {a['dbh_mae_cm']:.2f} cm, RMSE {a['dbh_rmse_cm']:.2f} cm, "
              f"within 3 cm {a['dbh_within_3cm_pct']:.0f}%, bias {a['bias_cm']:+.2f} cm", flush=True)
        trained_on = os.path.basename(summary.get("npz", args.npz))
        if split in summary and trained_on != os.path.basename(args.npz):
            print(f"  other data than in training ({trained_on}), so no comparison with the training result")
        elif split in summary:  # the same model on the same trees must give the number training reported
            reported = summary[split]
            same = abs(reported["dbh_mae_cm"] - a["dbh_mae_cm"]) < 0.01 and reported["trees"] == a["trees"]
            print(f"  training reported {reported['dbh_mae_cm']:.2f} cm on {reported['trees']} trees: "
                  f"{'same' if same else 'DIFFERENT, check the data files'}")
        print_table(f"{split.upper()} by species", result["by_species"])
        print_table(f"{split.upper()} by tree size (true DBH)", result["by_size"])
    print(f"\nResults in {out}", flush=True)


if __name__ == "__main__":
    main()
