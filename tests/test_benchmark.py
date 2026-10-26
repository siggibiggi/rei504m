import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from benchmark_gpu import build_model, run_benchmark, TinyBenchmarkModel
from data.dummy import make_dummy_batch
from seg_model import TrunkSegNet


def test_tiny_benchmark_model():
    m = TinyBenchmarkModel(num_circles=64)
    b = make_dummy_batch(batch_size=2, seed=0)
    out = m(b["views"], b["view_mask"])
    assert out.shape == (2, 64, 7)


def test_build_model():
    assert isinstance(build_model("tiny"), TinyBenchmarkModel)
    assert isinstance(build_model("seg"), TrunkSegNet)


def test_requires_gpu_by_default():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="No GPU found"):
            run_benchmark(model_name="tiny", allow_cpu=False)


def test_benchmark_label_in_payload(tmp_path):
    out_file = str(tmp_path / "bench.json")
    payload = run_benchmark(
        model_name="tiny",
        batch_sizes=[1],
        gpu_counts=[1],
        warmup=1,
        steps=1,
        allow_cpu=True,
        out_file=out_file
    )
    assert "model compute only" in payload["benchmark_label"].lower()
    assert os.path.exists(out_file)


def test_run_benchmark_seg_model(tmp_path):
    out_file = str(tmp_path / "bench_seg.json")
    payload = run_benchmark(
        model_name="seg",
        batch_sizes=[1],
        gpu_counts=[1],
        size=(64, 64),
        warmup=1,
        steps=2,
        allow_cpu=True,
        out_file=out_file
    )
    assert payload["model"] == "seg"
    assert "1" in payload["scaling_results"]
    assert len(payload["scaling_results"]["1"]) == 1
    assert "photos_per_sec" in payload["scaling_results"]["1"][0]
    assert "trees_per_sec" in payload["scaling_results"]["1"][0]
    assert os.path.exists(out_file)
