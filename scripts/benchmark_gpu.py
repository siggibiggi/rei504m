import argparse
import gc
import json
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.dummy import make_dummy_batch
from model import TreeDBHModel, compute_loss
from seg_model import TrunkSegNet


def seg_loss(logits, y):
    p = torch.sigmoid(logits)
    dice = 1.0 - (2.0 * (p * y).sum((1, 2, 3)) + 1.0) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1.0)
    return F.binary_cross_entropy_with_logits(logits, y) + dice.mean()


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
    if name == "seg":
        return TrunkSegNet(pretrained=False)
    return TreeDBHModel(num_circles=64)


def benchmark_seg_batch(model, batch_size, device, size=(360, 640), warmup=5, steps=20, lr=1e-4):
    h, w = size
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_amp = device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    x = torch.randn(batch_size, 3, h, w, device=device)
    y = torch.randint(0, 2, (batch_size, 1, h, w), device=device, dtype=torch.float32)

    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = seg_loss(model(x).float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = seg_loss(model(x).float(), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    else:
        peak_mem_mb = 0.0

    total_time = time.perf_counter() - start_time
    step_time_ms = (total_time / steps) * 1000.0
    photos_per_sec = (batch_size * steps) / total_time
    trees_per_sec = photos_per_sec / 7.0

    return {
        "batch_size": batch_size,
        "step_time_ms": round(step_time_ms, 2),
        "photos_per_sec": round(photos_per_sec, 2),
        "trees_per_sec": round(trees_per_sec, 2),
        "peak_memory_mb": round(peak_mem_mb, 2),
    }


def benchmark_circles_batch(model, batch_size, device, warmup=5, steps=20, lr=1e-4):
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

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        pred = model(views, view_mask)
        loss = compute_loss(pred, batch)
        loss.backward()
        opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    else:
        peak_mem_mb = 0.0

    total_time = time.perf_counter() - start_time
    step_time_ms = (total_time / steps) * 1000.0
    trees_per_sec = (batch_size * steps) / total_time
    photos_per_sec = trees_per_sec * 7.0

    return {
        "batch_size": batch_size,
        "step_time_ms": round(step_time_ms, 2),
        "photos_per_sec": round(photos_per_sec, 2),
        "trees_per_sec": round(trees_per_sec, 2),
        "peak_memory_mb": round(peak_mem_mb, 2),
    }


def run_single_config(model_name, batch_sizes, device_ids, size, warmup, steps, allow_cpu):
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError("No GPU found. A CUDA-capable GPU is required.")

    if torch.cuda.is_available():
        primary_id = device_ids[0] if device_ids else 0
        device = torch.device(f"cuda:{primary_id}")
    else:
        device = torch.device("cpu")

    base_model = build_model(model_name).to(device)
    if len(device_ids) > 1 and torch.cuda.is_available():
        model = nn.DataParallel(base_model, device_ids=device_ids)
    else:
        model = base_model

    results = []
    for bs in batch_sizes:
        try:
            if model_name == "seg":
                res = benchmark_seg_batch(model, bs, device, size=size, warmup=warmup, steps=steps)
            else:
                res = benchmark_circles_batch(model, bs, device, warmup=warmup, steps=steps)
            results.append(res)
            print(f"Batch {bs:3d} ({len(device_ids) if device_ids else 1} GPU): {res['step_time_ms']:7.2f} ms/step | {res['photos_per_sec']:7.2f} photos/s | {res['trees_per_sec']:6.2f} trees/s | VRAM: {res['peak_memory_mb']:.1f} MB")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"Batch {bs:3d} ({len(device_ids) if device_ids else 1} GPU): Out of Memory")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                break
            raise e
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return results


def run_benchmark(model_name="seg", batch_sizes=(8, 16, 32), gpu_counts=(1,), size=(360, 640), warmup=5, steps=20, allow_cpu=False, out_file=None):
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError("No GPU found. A CUDA-capable GPU is required.")

    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    print("=" * 75)
    print("BENCHMARK: MODEL COMPUTE ONLY (using fake images, no disk I/O, no geometry)")
    print(f"Workload: {model_name} | Hardware: {device_name} ({available_gpus} GPUs)")
    print("=" * 75)

    valid_counts = [g for g in gpu_counts if g <= max(available_gpus, 1)]
    if not valid_counts:
        valid_counts = [1]

    scaling_results = {}
    for g in valid_counts:
        device_ids = list(range(g)) if torch.cuda.is_available() else []
        print(f"\n--- Testing with {g} GPU(s) (device_ids: {device_ids if device_ids else 'CPU'}) ---")
        res = run_single_config(model_name, batch_sizes, device_ids, size, warmup, steps, allow_cpu)
        scaling_results[str(g)] = res

    scaling_summary = []
    if "1" in scaling_results and len(scaling_results["1"]) > 0:
        base_runs = {r["batch_size"]: r for r in scaling_results["1"]}
        for g_str, runs in scaling_results.items():
            g = int(g_str)
            for r in runs:
                bs = r["batch_size"]
                base = base_runs.get(bs)
                speedup = round(r["photos_per_sec"] / base["photos_per_sec"], 2) if base and base["photos_per_sec"] > 0 else 1.0
                efficiency = round((speedup / g) * 100.0, 1)
                scaling_summary.append({
                    "gpus": g,
                    "batch_size": bs,
                    "step_time_ms": r["step_time_ms"],
                    "photos_per_sec": r["photos_per_sec"],
                    "trees_per_sec": r["trees_per_sec"],
                    "speedup": speedup,
                    "efficiency_pct": efficiency
                })

    if len(valid_counts) > 1 and scaling_summary:
        print("\n" + "=" * 75)
        print("SCALING SUMMARY TABLE (MODEL COMPUTE ONLY)")
        print(f"{'GPUs':<6} {'Batch':<7} {'ms/step':<10} {'photos/s':<11} {'trees/s':<10} {'Speedup':<9} {'Efficiency':<10}")
        print("-" * 75)
        for s in scaling_summary:
            print(f"{s['gpus']:<6} {s['batch_size']:<7} {s['step_time_ms']:<10.2f} {s['photos_per_sec']:<11.2f} {s['trees_per_sec']:<10.2f} {s['speedup']:<8.2f}x {s['efficiency_pct']:<9.1f}%")
        print("=" * 75)

    payload = {
        "benchmark_label": "model compute only (using fake images, no disk I/O, no geometry)",
        "model": model_name,
        "photo_size": list(size),
        "available_gpus": available_gpus,
        "device_name": device_name,
        "scaling_results": scaling_results,
        "scaling_summary": scaling_summary
    }

    if out_file:
        out_dir = os.path.dirname(os.path.abspath(out_file))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_file, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved benchmark results to {out_file}")

    return payload


def main():
    p = argparse.ArgumentParser(description="Benchmark model compute speed across GPUs")
    p.add_argument("--model", choices=["seg", "resnet", "tiny"], default="seg")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--gpus", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--size", type=int, nargs=2, default=[360, 640])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--out", type=str, default="benchmark_results.json")
    args = p.parse_args()

    run_benchmark(
        model_name=args.model,
        batch_sizes=args.batch_sizes,
        gpu_counts=args.gpus,
        size=tuple(args.size),
        warmup=args.warmup,
        steps=args.steps,
        allow_cpu=args.allow_cpu,
        out_file=args.out
    )


if __name__ == "__main__":
    main()
