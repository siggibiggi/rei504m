import argparse
import gc
import json
import os
import socket
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from seg_model import TrunkSegNet
from train_seg import PackedViews, loss_fn

BENCHMARK_LABEL = "DDP training step: forward, loss, backward with gradient all-reduce, optimizer step"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_process_group(allow_cpu):
    use_cuda = torch.cuda.is_available()
    if not use_cuda and not allow_cpu:
        raise RuntimeError("No GPU found. A CUDA-capable GPU is required.")
    if "WORLD_SIZE" not in os.environ:
        os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(free_port()), WORLD_SIZE="1", RANK="0", LOCAL_RANK="0")
    local_rank = int(os.environ["LOCAL_RANK"])
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group("nccl" if use_cuda else "gloo")
    return device


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def synthetic_batches(per_gpu_batch, size, device):
    h, w = size
    x = torch.randn(per_gpu_batch, 3, h, w, device=device)
    y = torch.randint(0, 2, (per_gpu_batch, 1, h, w), device=device, dtype=torch.float32)
    while True:
        yield x, y


def pack_batches(pack, per_gpu_batch, workers, device):
    with open(os.path.join(pack, "meta.json")) as f:
        meta = json.load(f)
    train_trees = [t for t in meta["trees"] if t["split"] == "train"]
    data = PackedViews(pack, train_trees, augment=True)
    sampler = DistributedSampler(data, shuffle=True, seed=0, drop_last=True)
    loader = DataLoader(data, batch_size=per_gpu_batch, sampler=sampler, drop_last=True,
                        num_workers=workers, persistent_workers=workers > 0,
                        pin_memory=device.type == "cuda")
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        for x, y in loader:
            yield x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        epoch += 1


def train_step(model, opt, scaler, x, y, use_amp, device):
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        loss = loss_fn(model(x).float(), y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()


def wait_for_all(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dist.barrier()


def slowest_rank_seconds(seconds, device):
    t = torch.tensor([seconds], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def peak_memory_mb(device):
    if device.type != "cuda":
        return 0.0
    m = torch.tensor([torch.cuda.max_memory_allocated(device) / 2 ** 20], device=device)
    dist.all_reduce(m, op=dist.ReduceOp.MAX)
    return m.item()


def benchmark_batch(global_batch, device, size, warmup, steps, pack, workers):
    world = dist.get_world_size()
    per_gpu_batch = global_batch // world
    use_amp = device.type == "cuda"

    model = TrunkSegNet(pretrained=False).to(device)
    model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = make_scaler(use_amp)
    model.train()

    if pack:
        batches = pack_batches(pack, per_gpu_batch, workers, device)
    else:
        batches = synthetic_batches(per_gpu_batch, size, device)

    for _ in range(warmup):
        train_step(model, opt, scaler, *next(batches), use_amp, device)
    wait_for_all(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    for _ in range(steps):
        train_step(model, opt, scaler, *next(batches), use_amp, device)
    wait_for_all(device)
    seconds = slowest_rank_seconds(time.perf_counter() - start, device)

    return {
        "gpus": world,
        "batch_size": global_batch,
        "per_gpu_batch": per_gpu_batch,
        "step_time_ms": round(1000 * seconds / steps, 2),
        "photos_per_sec": round(global_batch * steps / seconds, 2),
        "peak_memory_mb": round(peak_memory_mb(device), 1),
    }


def is_out_of_memory(error):
    return "out of memory" in str(error).lower()


def run_benchmark(batch_sizes=(32, 64, 128), size=(360, 640), warmup=10, steps=30, pack=None, workers=4,
                  allow_cpu=False, out_file=None):
    device = start_process_group(allow_cpu)
    world = dist.get_world_size()
    rank = dist.get_rank()
    torch.backends.cudnn.benchmark = True
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    if rank == 0:
        print(f"{BENCHMARK_LABEL}\n{world} x {device_name}, data: {pack or 'synthetic photos'}", flush=True)

    results = []
    try:
        for global_batch in batch_sizes:
            if global_batch % world:
                raise ValueError(f"batch {global_batch} does not split evenly over {world} GPUs")
            try:
                r = benchmark_batch(global_batch, device, size, warmup, steps, pack, workers)
            except RuntimeError as e:
                if not is_out_of_memory(e):
                    raise
                r = {"gpus": world, "batch_size": global_batch, "per_gpu_batch": global_batch // world,
                     "out_of_memory": True}
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            results.append(r)
            if rank == 0:
                if r.get("out_of_memory"):
                    print(f"batch {global_batch:4d}: out of memory", flush=True)
                else:
                    print(f"batch {global_batch:4d} ({r['per_gpu_batch']} per GPU): {r['step_time_ms']:8.2f} ms/step "
                          f"{r['photos_per_sec']:9.1f} photos/s  peak {r['peak_memory_mb']:.0f} MB", flush=True)
    finally:
        dist.destroy_process_group()

    payload = {
        "benchmark_label": BENCHMARK_LABEL,
        "model": "seg",
        "gpus": world,
        "device_name": device_name,
        "photo_size": list(size),
        "data": pack or "synthetic",
        "warmup_steps": warmup,
        "timed_steps": steps,
        "results": results,
    }
    if rank == 0 and out_file:
        os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
        with open(out_file, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"saved {out_file}", flush=True)
    return payload


def main(argv=None):
    p = argparse.ArgumentParser(description="DDP training-step benchmark of the trunk mask model, one process per GPU")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 64, 128], help="global batch, split over the GPUs")
    p.add_argument("--size", type=int, nargs=2, default=[360, 640], metavar=("H", "W"))
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--pack", default=None, help="packed Orb dataset; without it the photos are synthetic")
    p.add_argument("--workers", type=int, default=4, help="data loader workers per GPU process")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--out", default="benchmark_results.json")
    args = p.parse_args(argv)

    run_benchmark(batch_sizes=args.batch_sizes, size=tuple(args.size), warmup=args.warmup, steps=args.steps,
                  pack=args.pack, workers=args.workers, allow_cpu=args.allow_cpu, out_file=args.out)


if __name__ == "__main__":
    main()
