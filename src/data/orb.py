"""Orb's packed datasets (dataset_<date>.tar, from October 2026): reading, tree names and a stable split.

A .tar holds <folder>/Trees.json and <folder>/images/ with 7 photos and 7 trunk masks per tree.
The files are in random order inside the .tar, so an index (where each file starts, and its size) is
built once from the headers and saved; after that every file is read with one jump into the .tar.
"""
import hashlib
import json
import os
import tarfile

import numpy as np

MULTI_STEM_JUMP = 0.3  # metres sideways between neighbouring circles: two stems (same rule as create_split.py)


class TarIndex:
    """Reads single files from a big .tar without unpacking it. Safe to use in DataLoader workers."""

    def __init__(self, tar_path, cache_path):
        self.tar_path = tar_path
        st = os.stat(tar_path)
        files = None
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                saved = json.load(f)
            if saved["size"] == st.st_size and saved["mtime"] == int(st.st_mtime):
                files = saved["files"]
        if files is None:
            files = {}
            # unbuffered: read only the 512-byte headers and jump over the photos, not the whole file
            with open(tar_path, "rb", buffering=0) as raw, tarfile.open(fileobj=raw, mode="r:") as tf:
                for m in tf:
                    if m.isfile():
                        files[m.name] = [m.offset_data, m.size]
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump({"tar": tar_path, "size": st.st_size, "mtime": int(st.st_mtime), "files": files}, f)
        self.files = files
        trees = [k for k in files if k.endswith("Trees.json")]
        if not trees:
            raise FileNotFoundError(f"no Trees.json in {tar_path}")
        self.folder = trees[0][:-len("Trees.json")]  # for example 'Saved/dataset_oct21/'
        self._handle, self._pid = None, None

    def has(self, name):
        return self.folder + name in self.files

    def read(self, name):
        """A file by its name inside the dataset folder, for example 'images/tree_0_view_0.png'."""
        if self._pid != os.getpid():  # a new handle in every worker process
            self._handle, self._pid = open(self.tar_path, "rb", buffering=0), os.getpid()
        start, size = self.files[self.folder + name]
        self._handle.seek(start)
        parts, got = [], 0
        while got < size:  # an unbuffered read may return less than asked
            part = self._handle.read(size - got)
            if not part:
                raise IOError(f"{name}: the .tar ended after {got} of {size} bytes")
            parts.append(part)
            got += len(part)
        return b"".join(parts)

    def trees_json(self):
        return json.loads(self.read("Trees.json"))["Elements"]

    def __getstate__(self):  # DataLoader workers get the index, not the open file
        state = dict(self.__dict__)
        state["_handle"], state["_pid"] = None, None
        return state


def tree_name(record):
    """Orb's own tree number, from the file names ('images/tree_389_view_0.png' -> 'tree_389').

    Unlike the position in the list, it does not change when Orb adds trees.
    """
    return os.path.basename(record["Views"][0]["Image"]).split("_view_")[0]


def parse_xyz(text):
    parts = dict(p.split("=") for p in text.split())
    return [float(parts["X"]), float(parts["Y"]), float(parts["Z"])]


def is_multi_stem(record, max_jump=MULTI_STEM_JUMP):
    c = np.array([parse_xyz(x["Centre"]) for x in record["Circles"]])
    return bool(len(c) > 1 and np.linalg.norm(np.diff(c[:, [0, 2]], axis=0), axis=1).max() > max_jump)


def fingerprint(record):
    """The tree's shape (circles relative to the first one, to the millimetre) and species, as a short text.

    Two trees with the same fingerprint are the same tree under two numbers, and must be in the same group.
    """
    c = np.array([parse_xyz(x["Centre"]) + [x["Radius"]] for x in record["Circles"]])
    c[:, :3] -= c[0, :3]
    shape = np.round(1000 * c).astype(np.int64).tobytes().hex()
    return hashlib.sha1((record["Species"] + shape).encode()).hexdigest()[:16]


def split_of(name, val=0.1, test=0.1, salt="rei504m-orb"):
    """'train', 'val' or 'test' from the tree's name alone, so a tree never changes group when trees are added."""
    u = int(hashlib.sha1((salt + name).encode()).hexdigest()[:12], 16) / 16 ** 12
    return "test" if u < test else "val" if u < test + val else "train"


def stable_split(names, **kw):
    split = {"train": [], "val": [], "test": []}
    for n in names:
        split[split_of(n, **kw)].append(n)
    return split
