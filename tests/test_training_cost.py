import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from training_cost import cost_rows, main, markdown_table, run_hours


def test_one_hour_costs():
    rows = {r["where"].split()[0]: r for r in cost_rows(1.0)}
    assert rows["AWS"]["run_cost"] == "$21.96"
    assert rows["AWS"]["per_gpu_cost"] == "$2.75"
    assert rows["GCP"]["run_cost"] == "$3.67"
    assert rows["Azure"]["run_cost"] == "$3.67"
    assert rows["JURECA"]["run_cost"].startswith("128 core-h")


def test_half_hour_halves_the_cost():
    rows = {r["where"].split()[0]: r for r in cost_rows(0.5)}
    assert rows["GCP"]["run_cost"] == "$1.83"
    assert rows["JURECA"]["per_gpu_cost"] == "16 core-h"


def test_job_hours_override_summary(tmp_path, capsys):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"seconds": 3060, "device": "NVIDIA A100-SXM4-40GB"}))
    main(["--summary", str(summary), "--hours", "1.0"])
    out = capsys.readouterr().out
    assert "1.00 h on NVIDIA A100" in out
    assert "$3.67" in out


def test_hours_from_run_summary(tmp_path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"seconds": 5400, "device": "NVIDIA A100-SXM4-40GB"}))
    hours, device = run_hours(str(summary))
    assert hours == 1.5
    assert "A100" in markdown_table(hours, device)
