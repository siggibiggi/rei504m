import json
import os
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")  # the distance scripts use OpenCV (on JURECA: Stages/2025 OpenCV module)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import mask_geometry as mg  # noqa: E402
import train_distance as td  # noqa: E402
from test_check_projection import fake_tree  # noqa: E402


def write_pack(folder, cams, fx_full=640.0):
    """A tiny packed dataset in pack_orb.py's layout: one tree per camera reading in `cams`."""
    os.makedirs(folder, exist_ok=True)
    records, trees, imgs, msks = [], [], [], []
    for n, cam in enumerate(cams):
        rec, masks = fake_tree(n, cam, sideways=cam is mg.ORB_CAMERA, size=(1280, 720))
        for v in rec["Views"]:
            v["fx"] = v["fy"] = fx_full
        records.append(rec)
        trees.append({"n": n, "name": f"tree_{n}", "species": "Fake", "dbh_cm": 100 * rec["DBH"], "multi_stem": False,
                      "split": ["train", "val", "test"][n % 3], "duplicate_of": "", "row": 7 * n, "empty_masks": 0})
        for m in masks:
            small = cv2.resize(m.astype(np.uint8) * 255, (640, 360), interpolation=cv2.INTER_AREA)
            img = np.full((360, 640, 3), 200, np.uint8)
            img[small > 127] = 90
            imgs.append(img)
            msks.append(small)
    np.save(os.path.join(folder, "images.npy"), np.stack(imgs))
    np.save(os.path.join(folder, "masks.npy"), np.stack(msks))
    json.dump(records, open(os.path.join(folder, "trees.json"), "w"))
    json.dump({"tar": "none", "size": [640, 360], "full_size": [1280, 720], "trees": trees},
              open(os.path.join(folder, "meta.json"), "w"))


def test_same_lens_resizes_only_other_lenses():
    img, mask = np.zeros((360, 640, 3), np.uint8), np.zeros((360, 640), np.uint8)
    assert td.same_lens(img, mask, 1.0)[0].shape == (360, 640, 3)
    assert td.same_lens(img, mask, 320 / 306.35)[0].shape == (376, 669, 3)  # fx 612.7 at full size: 640 x 1.0446 = 668.5


def test_two_packs_portrait_only(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    write_pack(a, [mg.ORB_CAMERA] * 6)
    write_pack(b, [mg.ORB_CAMERA, mg.LANDSCAPE_CAMERA] * 3, fx_full=612.7)  # half landscape, another lens
    td.main(["--pack", a, b, "--runs", str(tmp_path / "runs"), "--epochs", "1", "--batch-size", "2",
             "--workers", "0", "--allow-cpu"])
    run = os.path.join(tmp_path, "runs", os.listdir(tmp_path / "runs")[0])
    summary = json.load(open(os.path.join(run, "summary.json")))
    assert "synthetic_test_a" in summary and "synthetic_test_b" in summary
    assert os.path.exists(os.path.join(run, "best.pt"))


def test_strong_augmentation_keeps_the_photo_size():
    import random
    random.seed(1)
    np.random.seed(1)
    img = (np.random.rand(336, 448, 3) * 255).astype(np.uint8)
    for _ in range(20):
        out = td.messy(img)
        assert out.shape == img.shape and out.dtype == np.uint8


def test_trains_with_strong_augmentation(tmp_path):
    a = str(tmp_path / "a")
    write_pack(a, [mg.ORB_CAMERA] * 6)
    td.main(["--pack", a, "--runs", str(tmp_path / "runs"), "--epochs", "1", "--batch-size", "2",
             "--workers", "0", "--allow-cpu", "--aug", "strong"])
    run = os.path.join(tmp_path, "runs", os.listdir(tmp_path / "runs")[0])
    assert json.load(open(os.path.join(run, "summary.json")))["args"]["aug"] == "strong"
