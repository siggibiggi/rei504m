import json
import os
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")  # the real-tree scripts use OpenCV (on JURECA: Stages/2025 OpenCV module)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import measure_real as mr  # noqa: E402
import torch  # noqa: E402
from test_check_projection import fake_tree  # noqa: E402


def band(h=480, w=640, top=200, bottom=260):
    m = np.zeros((h, w), bool)
    m[top:bottom] = True
    return m


def test_clean_trunk_passes_the_mask_check():
    assert mr.width_ratio(band()) == pytest.approx(1.0, abs=0.05)


def test_mask_spilling_into_branches_fails():
    m = band()
    m[120:200, 400:480] = True  # a patch of branches stuck to the trunk (smaller than the trunk, like on real photos)
    assert mr.width_ratio(m) > mr.MAX_WIDTH_RATIO


def test_known_limit_branches_bigger_than_the_trunk():
    m = band()
    m[100:400, 380:520] = True  # branches cover more of the photo than the trunk: the trunk's direction is lost
    assert mr.width_ratio(m) < mr.MAX_WIDTH_RATIO  # documented limit of the mask check


def test_combine_rules():
    assert mr.combine(16.0, 25.0) == (20.0, "both")
    assert mr.combine(None, 12.0) == (12.0, "distance only")
    assert mr.combine(9.0, None) == (9.0, "geometry only")
    assert mr.combine(None, None) == (None, "none")


def test_runs_on_a_fake_real_tree(tmp_path):
    rec, masks = fake_tree(0, mr.mg.ORB_CAMERA, sideways=True, size=(640, 480))
    os.makedirs(tmp_path / "images")
    npz = {}
    for k, (v, m) in enumerate(zip(rec["Views"][:3], masks[:3])):
        img = np.full((480, 640, 3), 200, np.uint8)
        img[m] = 90
        cv2.imwrite(str(tmp_path / v["Image"]), img)
        npz[v["Image"].split("/")[-1]] = m
        for q in mr.FLOATS:
            v[q] = str(v[q])  # Orb Vision writes the numbers as text
    rec["Views"] = rec["Views"][:3]
    del rec["Views"][2]["CameraLocation"]  # like Haukadalur: the third photo has no pose
    json.dump({"Elements": [rec]}, open(tmp_path / "Trees.json", "w"))
    np.savez_compressed(tmp_path / "masks_seg15751364.npz", **npz)
    for name in ("run", "run2"):
        os.makedirs(tmp_path / name)
        torch.save(mr.DistNet().state_dict(), tmp_path / name / "best.pt")
    mr.main(["--real", str(tmp_path), "--dist-run", str(tmp_path / "run"), "--allow-cpu"])
    mr.main(["--real", str(tmp_path), "--dist-run", str(tmp_path / "run"), str(tmp_path / "run2"),
             "--max-width-ratio", "0", "--allow-cpu"])  # two models averaged, no mask check
    rows = list(open(tmp_path / "measure_real.csv"))
    assert len(rows) == 2 and "combined_dbh_cm" in rows[0]
    geo = rows[1].split(",")[3]
    assert geo and abs(float(geo) - 100 * rec["DBH"]) < 1.0  # perfect masks + poses: the geometry is right
