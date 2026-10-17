import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from benchmark_gpu import build_model, run_benchmark, TinyBenchmarkModel
from data.dummy import make_dummy_batch


def test_tiny_benchmark_model():
    m = TinyBenchmarkModel(num_circles=64)
    b = make_dummy_batch(batch_size=2, seed=0)
    out = m(b["views"], b["view_mask"])
    assert out.shape == (2, 64, 7)


def test_build_model():
    assert isinstance(build_model("tiny"), TinyBenchmarkModel)


def test_run_benchmark_tiny(tmp_path):
    out_file = str(tmp_path / "bench.json")
    payload = run_benchmark(
        model_name="tiny",
        batch_sizes=[1, 2],
        warmup=1,
        steps=2,
        out_file=out_file
    )
    assert payload["model"] == "tiny"
    assert len(payload["results"]) == 2
    assert "step_time_ms" in payload["results"][0]
    assert "trees_per_sec" in payload["results"][0]
    assert os.path.exists(out_file)
