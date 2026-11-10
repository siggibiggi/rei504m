import argparse
import json

PRICE_DATE = "2026-11-10"

CLOUD_PRICES = [
    {
        "provider": "AWS",
        "instance": "p4d.24xlarge (us-east-1)",
        "gpus": 8,
        "usd_per_hour": 21.96,
        "link": "https://aws.amazon.com/ec2/pricing/on-demand/",
    },
    {
        "provider": "GCP",
        "instance": "a2-highgpu-1g (us-central1)",
        "gpus": 1,
        "usd_per_hour": 3.67,
        "link": "https://cloud.google.com/compute/gpus-pricing",
    },
    {
        "provider": "Azure",
        "instance": "Standard_NC24ads_A100_v4 (East US)",
        "gpus": 1,
        "usd_per_hour": 3.67,
        "link": "https://azure.microsoft.com/en-us/pricing/details/virtual-machines/linux/",
    },
]

JURECA_CORES_PER_NODE = 128
JURECA_GPUS_PER_NODE = 4


def run_hours(summary_path):
    with open(summary_path) as f:
        summary = json.load(f)
    return summary["seconds"] / 3600, summary.get("device", "")


def cost_rows(hours):
    rows = []
    for p in CLOUD_PRICES:
        rows.append({
            "where": f"{p['provider']} {p['instance']}",
            "gpus_rented": p["gpus"],
            "price": f"${p['usd_per_hour']:.2f}/h",
            "run_cost": f"${p['usd_per_hour'] * hours:.2f}",
            "per_gpu_cost": f"${p['usd_per_hour'] / p['gpus'] * hours:.2f}",
            "link": p["link"],
        })
    rows.append({
        "where": "JURECA dc-gpu (4x A100 40GB per node)",
        "gpus_rented": JURECA_GPUS_PER_NODE,
        "price": "no money, project core-hours",
        "run_cost": f"{JURECA_CORES_PER_NODE * hours:.0f} core-h (whole node)",
        "per_gpu_cost": f"{JURECA_CORES_PER_NODE / JURECA_GPUS_PER_NODE * hours:.0f} core-h",
        "link": "https://apps.fz-juelich.de/jsc/hps/jureca/accounting.html",
    })
    return rows


def markdown_table(hours, device=""):
    measured_on = f" on {device}" if device else ""
    lines = [
        f"One training run: {hours:.2f} h{measured_on}. On-demand prices from {PRICE_DATE}.",
        "",
        "| Where | GPUs in the smallest A100 instance | On-demand price | Cost of one run | Cost if billed per GPU | Price link |",
        "|---|---:|---|---|---|---|",
    ]
    for r in cost_rows(hours):
        lines.append(f"| {r['where']} | {r['gpus_rented']} | {r['price']} | {r['run_cost']} | {r['per_gpu_cost']} "
                     f"| [{r['link']}]({r['link']}) |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Cost of one training run on AWS, GCP and Azure A100s next to JURECA")
    p.add_argument("--hours", type=float, default=None,
                   help="billed time of one run: the whole job, not only the training (default 1 h, or the summary's time)")
    p.add_argument("--summary", help="summary.json of a train_seg.py run, for its GPU and training time")
    p.add_argument("--out", default=None, help="also write the table to this markdown file")
    args = p.parse_args(argv)

    hours, device = run_hours(args.summary) if args.summary else (1.0, "")
    if args.hours is not None:
        hours = args.hours
    table = markdown_table(hours, device)
    print(table)
    if args.out:
        with open(args.out, "w") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
