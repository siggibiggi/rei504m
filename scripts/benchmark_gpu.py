import argparse
import gc
import json
import os
import sys
import time
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.dummy import make_dummy_batch
from model import TreeDBHModel, compute_loss


class TinyBenchmarkModel(nn.Module):
    def __init__(self, num_circles=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=4), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Linear(16, num_circles * 7)

    def forward(self, views, view_mask):
        b, v = views.shape[:2]
        feats = self.cnn(views.flatten(0, 1)).view(b, v, -1)
        mask = view_mask.unsqueeze(-1).float()
        feats = (feats * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(feats).view(b, -1, 7)


def build_model(name):
    if name == "tiny":
        return TinyBenchmarkModel()
    return TreeDBHModel(num_circles=64)


def benchmark_batch_size(model, batch_size, device, warmup=5, steps=20, lr=1e-4):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    batch = make_dummy_batch(batch_size=batch_size, seed=0)
    views = batch["views"].to(device)
    view_mask = batch["view_mask"].to(device)

    for _ in range(warmup):
        opt.zero_grad()
        pred = model(views, view_mask)
        loss = compute_loss(pred, batch)
        loss.backward()
        opt.step()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        pred = model(views, view_mask)
        loss = compute_loss(pred, batch)
        loss.backward()
        opt.step()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    else:
        peak_mem_mb = 0.0

    total_time = time.perf_counter() - start_time
    step_time_ms = (total_time / steps) * 1000
    throughput_trees_per_sec = (batch_size * steps) / total_time

    return {
        "batch_size": batch_size,
        "step_time_ms": round(step_time_ms, 2),
        "trees_per_sec": round(throughput_trees_per_sec, 2),
        "peak_memory_mb": round(peak_mem_mb, 2),
    }


def run_benchmark(model_name="resnet", batch_sizes=(1, 2, 4, 8, 16), warmup=5, steps=20, out_file=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    base_model = build_model(model_name).to(device)
    if num_gpus > 1:
        model = nn.DataParallel(base_model)
    else:
        model = base_model

    results = []
    for bs in batch_sizes:
        try:
            res = benchmark_batch_size(model, bs, device, warmup=warmup, steps=steps)
            results.append(res)
            print(f"Batch {bs:2d}: {res['step_time_ms']:7.2f} ms/step | {res['trees_per_sec']:6.2f} trees/s | VRAM: {res['peak_memory_mb']:.1f} MB")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"Batch {bs:2d}: Out of Memory")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                break
            raise e
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    payload = {
        "model": model_name,
        "device": str(device),
        "device_name": gpu_name,
        "num_gpus": num_gpus,
        "results": results,
    }

    if out_file:
        out_dir = os.path.dirname(os.path.abspath(out_file))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_file, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Benchmark results saved to {out_file}")

    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["tiny", "resnet"], default="resnet")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 22])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--out", type=str, default="benchmark_results.json")
    args = p.parse_args()

    run_benchmark(
        model_name=args.model,
        batch_sizes=args.batch_sizes,
        warmup=args.warmup,
        steps=args.steps,
        out_file=args.out
    )


if __name__ == "__main__":
    main()
