"""Trains a circle model on the processed data and reports the DBH error (US9, Gate 2).

Example on JURECA:
  python scripts/train.py --data-root $GROUP_DIR/raw --npz $GROUP_DIR/processed/sample_v1.npz \
      --split $GROUP_DIR/processed/split_v1.json --runs $GROUP_DIR/runs --model resnet
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
import torch.nn as nn
from data.loader import make_loader
from metrics import batch_errors, dbh_from_circles, guess_average, summarise
from model import overlap_loss

K = 64  # circles per tree (contract section 2)


class TinyCircleModel(nn.Module):
    """Small stand-in with the same input and output as Siggi's model, for tests and quick runs."""

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=4), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Linear(32, K * 7)

    def forward(self, views, view_mask):
        B, V = views.shape[:2]
        feats = self.cnn(views.flatten(0, 1)).view(B, V, -1)
        mask = view_mask.unsqueeze(-1).float()
        feats = (feats * mask).sum(1) / mask.sum(1).clamp(min=1)  # mean over real views only
        return self.head(feats).view(B, K, 7)


def build_model(name):
    if name == "tiny":
        return TinyCircleModel()
    from model import TreeDBHModel  # Siggi's model, src/model.py
    return TreeDBHModel(num_circles=K)


def loss_fn(pred, batch, dbh_weight=1.0, radius_weight=0.0, overlap_weight=0.0):
    circle_loss = nn.functional.smooth_l1_loss(pred, batch["circles"])
    dbh_loss = nn.functional.l1_loss(dbh_from_circles(pred), batch["dbh"])
    radius_loss = nn.functional.l1_loss(pred[..., 6], batch["circles"][..., 6])
    loss = circle_loss + dbh_weight * dbh_loss + radius_weight * radius_loss
    if overlap_weight > 0.0:
        loss = loss + overlap_weight * overlap_loss(pred)
    return loss


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    errors = {"dbh_error_cm": [], "radius_error_cm": [], "centre_error_cm": []}
    for batch in loader:
        batch = to_device(batch, device)
        for key, value in batch_errors(model(batch["views"], batch["view_mask"]), batch).items():
            errors[key].append(value.cpu())
    return summarise(errors)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True, help="folder the image paths start from (raw/)")
    p.add_argument("--npz", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--runs", default="runs")
    p.add_argument("--model", choices=["tiny", "resnet"], default="resnet")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--radius-weight", type=float, default=0.0,
                   help="extra weight on the radius in the loss (0 = plain baseline)")
    p.add_argument("--overlap-weight", type=float, default=0.0,
                   help="weight for adjacent circle overlap penalty")
    p.add_argument("--workers", type=int, default=0,
                   help="CPU cores that load photos in parallel (0 = one at a time)")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = os.environ.get("SLURM_JOB_ID", time.strftime("local_%Y%m%d_%H%M%S"))
    run_dir = os.path.join(args.runs, f"train_{args.model}_{run_name}")
    os.makedirs(run_dir, exist_ok=True)

    loaders = {s: make_loader(args.data_root, args.npz, args.split, s,
                              batch_size=args.batch_size, seed=args.seed, num_workers=args.workers)
               for s in ["train", "val", "test"]}
    model = build_model(args.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"device {device}, model {args.model}, trees: "
          + ", ".join(f"{s} {len(l.dataset)}" for s, l in loaders.items()), flush=True)

    history, best_mae, start = [], float("inf"), time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in loaders["train"]:
            batch = to_device(batch, device)
            loss = loss_fn(model(batch["views"], batch["view_mask"]), batch,
                           radius_weight=args.radius_weight,
                           overlap_weight=args.overlap_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        val = evaluate(model, loaders["val"], device)
        history.append({"epoch": epoch, "train_loss": total / len(loaders["train"]), **val})
        print(f"epoch {epoch:3d}  loss {history[-1]['train_loss']:.4f}  "
              f"val DBH error {val['dbh_mae_cm']:.2f} cm  ({time.time() - start:.0f} s so far)", flush=True)
        if val["dbh_mae_cm"] < best_mae:
            best_mae, best_epoch = val["dbh_mae_cm"], epoch
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    summary = {
        "model": args.model, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "radius_weight": args.radius_weight, "overlap_weight": args.overlap_weight, "workers": args.workers,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seconds": round(time.time() - start, 1), "best_epoch": best_epoch,
        "npz": args.npz,
        "val": evaluate(model, loaders["val"], device),
        "test": evaluate(model, loaders["test"], device),
        # what the model has to beat: the same guess for every tree
        "guess_average": {s: guess_average(loaders["train"].dataset.dbh, loaders[s].dataset.dbh)
                          for s in ["val", "test"]},
    }
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=1)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    t, g = summary["test"], summary["guess_average"]["test"]
    print(f"TEST ({t['trees']} trees): DBH MAE {t['dbh_mae_cm']:.2f} cm, "
          f"RMSE {t['dbh_rmse_cm']:.2f} cm, within 3 cm {t['dbh_within_3cm_pct']:.0f}%", flush=True)
    print(f"GUESS AVERAGE ({g['guess_dbh_cm']:.1f} cm for every tree): DBH MAE {g['dbh_mae_cm']:.2f} cm, "
          f"RMSE {g['dbh_rmse_cm']:.2f} cm, within 3 cm {g['dbh_within_3cm_pct']:.0f}%", flush=True)
    print(f"Results in {run_dir}", flush=True)
    return summary


if __name__ == "__main__":
    main()
