"""Data loader (DATA_CONTRACT.md, sections 3 and 4).

Reads the processed file, keeps one part of the split, loads the 7 photos
of each tree and yields batches in the contract format.
"""
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, get_worker_info

from data.augment import augment_batch

H, W = 360, 640
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)  # ImageNet colour mean
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)   # ImageNet colour spread


class TreeDataset(Dataset):
    def __init__(self, data_root, npz_path, split_path, split):
        self.data_root = data_root
        d = np.load(npz_path)
        with open(split_path) as f:
            wanted = set(json.load(f)[split])
        keep = [i for i, t in enumerate(d["tree_id"]) if str(t) in wanted]
        self.tree_id = [str(t) for t in d["tree_id"][keep]]
        self.image_paths = d["image_paths"][keep]
        self.poses = torch.from_numpy(d["poses"][keep]).float()
        self.circles = torch.from_numpy(d["circles"][keep]).float()
        self.dbh = torch.from_numpy(d["dbh"][keep]).float()

    def __len__(self):
        return len(self.tree_id)

    def load_view(self, rel_path):
        img = Image.open(os.path.join(self.data_root, str(rel_path))).convert("RGB")
        img = img.resize((W, H), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255
        return (x - MEAN) / STD

    def __getitem__(self, i):
        views = torch.stack([self.load_view(p) for p in self.image_paths[i]])
        return {"views": views, "view_mask": torch.ones(len(views), dtype=torch.bool),
                "poses": self.poses[i], "circles": self.circles[i],
                "dbh": self.dbh[i], "tree_id": self.tree_id[i]}


def collate(items):
    batch = {k: torch.stack([it[k] for it in items]) for k in items[0] if k != "tree_id"}
    batch["tree_id"] = [it["tree_id"] for it in items]
    return batch


class AugmentingCollate:
    """Collate + augmentation for parallel loading: each worker gets its own random numbers."""

    def __init__(self):
        self.g = None

    def __call__(self, items):
        if self.g is None:
            # differs per worker and per epoch, so no two workers repeat the same augmentation
            seed = torch.initial_seed() if get_worker_info() else 0
            self.g = torch.Generator().manual_seed(seed % 2**63)
        return augment_batch(collate(items), generator=self.g)


def make_loader(data_root, npz_path, split_path, split, batch_size=4, seed=0, num_workers=0):
    """num_workers > 0 loads the photos on several CPU cores at once (needed for the big dataset)."""
    dataset = TreeDataset(data_root, npz_path, split_path, split)
    train = split == "train"
    g = torch.Generator()
    g.manual_seed(seed)

    if num_workers > 0:
        return DataLoader(dataset, batch_size=batch_size, shuffle=train,
                          generator=g if train else None, num_workers=num_workers,
                          collate_fn=AugmentingCollate() if train else collate,
                          persistent_workers=True)

    def collate_fn(items):
        batch = collate(items)
        return augment_batch(batch, generator=g) if train else batch

    return DataLoader(dataset, batch_size=batch_size, shuffle=train,
                      generator=g if train else None, collate_fn=collate_fn)