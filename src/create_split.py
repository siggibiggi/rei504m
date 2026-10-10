import json
import os
import random


def create_split(num_trees=30, seed=42):
    tree_ids = [f"tree_{i}" for i in range(num_trees) if f"tree_{i}" != "tree_8"]

    random.seed(seed)
    random.shuffle(tree_ids)

    split_data = {
        "train": tree_ids[:19],
        "val": tree_ids[19:24],
        "test": tree_ids[24:],
    }

    os.makedirs("processed", exist_ok=True)
    output_path = "processed/split_v1.json"

    with open(output_path, "w") as f:
        json.dump(split_data, f, indent=4)

    print(f"Saved split to {output_path}")
    print(f"Train: {len(split_data['train'])} trees")
    print(f"Val:   {len(split_data['val'])} trees")
    print(f"Test:  {len(split_data['test'])} trees")


if __name__ == "__main__":
    create_split()
