import argparse
import json


def load_runs(paths):
    runs = []
    for path in paths:
        with open(path) as f:
            runs.append(json.load(f))
    return sorted(runs, key=lambda r: r["gpus"])


def scaling_rows(runs):
    one_gpu = next((r for r in runs if r["gpus"] == 1), None)
    if one_gpu is None:
        raise ValueError("the speedup needs a 1 GPU run")
    base = {r["batch_size"]: r["photos_per_sec"] for r in one_gpu["results"] if not r.get("out_of_memory")}

    rows = []
    for run in runs:
        for r in run["results"]:
            row = {"gpus": run["gpus"], "batch_size": r["batch_size"], "per_gpu_batch": r["per_gpu_batch"]}
            if r.get("out_of_memory"):
                row.update(photos_per_sec=None, speedup=None, efficiency_pct=None)
            else:
                speedup = r["photos_per_sec"] / base[r["batch_size"]] if r["batch_size"] in base else None
                row.update(photos_per_sec=r["photos_per_sec"],
                           speedup=round(speedup, 2) if speedup else None,
                           efficiency_pct=round(100 * speedup / run["gpus"], 1) if speedup else None)
            rows.append(row)
    return sorted(rows, key=lambda r: (r["batch_size"], r["gpus"]))


def show(value, fmt):
    return "OOM" if value is None else format(value, fmt)


def markdown_table(runs):
    first = runs[0]
    lines = [
        f"{first['benchmark_label']}",
        f"{first['device_name']}, photos {first['photo_size'][0]}x{first['photo_size'][1]}, data: {first['data']}",
        "",
        "| GPUs | Batch (global) | Batch per GPU | photos/s | Speedup vs 1 GPU | Efficiency |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in scaling_rows(runs):
        lines.append(f"| {r['gpus']} | {r['batch_size']} | {r['per_gpu_batch']} | {show(r['photos_per_sec'], '.1f')} "
                     f"| {show(r['speedup'], '.2f')}x | {show(r['efficiency_pct'], '.1f')}% |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Speedup table from benchmark_gpu.py results for 1, 2 and 4 GPUs")
    p.add_argument("results", nargs="+", help="one JSON file per GPU count")
    p.add_argument("--out", default=None, help="also write the table to this markdown file")
    args = p.parse_args(argv)

    table = markdown_table(load_runs(args.results))
    print(table)
    if args.out:
        with open(args.out, "w") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
