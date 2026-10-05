"""Smoke test for training on the cluster (US8).

Trains a tiny model for a few steps on dummy batches, so we can check that a job
gets a GPU, loads PyTorch, runs and saves its results, before the real data and
the real model are ready. Later this is replaced by the real training script.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
import torch.nn as nn
from data.augment import augment_batch
from data.dummy import make_dummy_batch


class TinyModel(nn.Module):
    """Looks at each view with a small CNN and averages the real views into one DBH."""

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=4), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Linear(32, 1)

    def forward(self, views, view_mask):
        B, V = views.shape[:2]
        feats = self.cnn(views.flatten(0, 1)).view(B, V, -1)
        mask = view_mask.unsqueeze(-1).float()
        feats = (feats * mask).sum(1) / mask.sum(1).clamp(min=1)  # mean over real views only
        return self.head(feats).squeeze(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--runs", default="runs", help="folder where the run folder is made")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = os.environ.get("SLURM_JOB_ID", time.strftime("local_%Y%m%d_%H%M%S"))
    run_dir = os.path.join(args.runs, f"smoke_{run_name}")
    os.makedirs(run_dir, exist_ok=True)

    print(f"torch {torch.__version__}, device {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    torch.manual_seed(0)
    model = TinyModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(0)

    losses = []
    start = time.time()
    for step in range(1, args.steps + 1):
        batch = augment_batch(make_dummy_batch(args.batch_size, seed=step), generator=g)
        views = batch["views"].to(device)
        mask = batch["view_mask"].to(device)
        dbh = batch["dbh"].to(device)

        loss = nn.functional.mse_loss(model(views, mask), dbh)
        opt.zero_grad()
        loss.backward()
        opt.step()

        losses.append(loss.item())
        if step % 10 == 0 or step == 1:
            print(f"step {step:4d}  loss {loss.item():.5f}", flush=True)

    seconds = time.time() - start
    info = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seconds": round(seconds, 1),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None,
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(info, f, indent=1)
    torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
    print(f"done in {seconds:.1f} s, results in {run_dir}", flush=True)


if __name__ == "__main__":
    main()
