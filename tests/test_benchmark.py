import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from benchmark_gpu import run_benchmark
from benchmark_table import markdown_table, scaling_rows


@pytest.fixture(autouse=True)
def single_process_env(monkeypatch):
    for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(name, raising=False)


def fake_run(gpus, photos_per_sec):
    return {
        "benchmark_label": "DDP training step",
        "gpus": gpus,
        "device_name": "NVIDIA A100",
        "photo_size": [360, 640],
        "data": "synthetic",
        "results": [{"batch_size": b, "per_gpu_batch": b // gpus, "photos_per_sec": p}
                    for b, p in photos_per_sec.items()],
    }


def test_requires_gpu_by_default():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="No GPU found"):
            run_benchmark(allow_cpu=False)


def test_ddp_benchmark_on_cpu(tmp_path):
    out_file = tmp_path / "gpus_1.json"
    payload = run_benchmark(batch_sizes=[2], size=(64, 64), warmup=1, steps=2, allow_cpu=True, out_file=str(out_file))
    assert payload["gpus"] == 1
    assert "DDP" in payload["benchmark_label"]
    result = payload["results"][0]
    assert result["batch_size"] == 2 and result["per_gpu_batch"] == 2
    assert result["photos_per_sec"] > 0
    assert json.loads(out_file.read_text())["results"] == payload["results"]


def test_speedup_against_one_gpu():
    runs = [fake_run(1, {32: 100.0, 64: 110.0}), fake_run(4, {32: 300.0, 64: 400.0})]
    rows = {(r["gpus"], r["batch_size"]): r for r in scaling_rows(runs)}
    assert rows[(1, 32)]["speedup"] == 1.0
    assert rows[(4, 32)]["speedup"] == 3.0
    assert rows[(4, 32)]["efficiency_pct"] == 75.0
    assert rows[(4, 64)]["per_gpu_batch"] == 16


def test_out_of_memory_shows_in_table():
    one = fake_run(1, {32: 100.0})
    one["results"].append({"batch_size": 128, "per_gpu_batch": 128, "out_of_memory": True})
    four = fake_run(4, {32: 350.0, 128: 420.0})
    table = markdown_table([four, one])
    assert "| 1 | 128 | 128 | OOM |" in table
    assert "| 4 | 32 | 8 | 350.0 | 3.50x | 87.5% |" in table


def test_speedup_needs_one_gpu_run():
    with pytest.raises(ValueError):
        scaling_rows([fake_run(2, {32: 100.0})])
