import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import numpy as np
import mask_geometry as mg
from test_check_projection import as_tree, fake_tree, write_dataset

CAM = mg.ORB_CAMERA
DENSE = 300  # a circle every 2.5 cm, like Orb's trunks, so the fake masks have smooth edges
REAL = (1280, 720)  # Orb's photo size: at small sizes the drawn masks are a pixel too wide


def true_dbh_cm(record):
    return 100 * record["DBH"]


def test_size_groups_match_evaluate():
    assert [mg.size_group(x) for x in (9, 15, 30, 44.9, 60)] == [
        "under 15 cm", "15 to 25 cm", "25 to 35 cm", "35 to 45 cm", "45 cm and over"]


def test_perfect_masks_give_the_true_width_and_dbh():
    record, masks = fake_tree(0, CAM, circles=DENSE, size=REAL)
    tree = as_tree(0, record, masks)
    ws = mg.width_and_shift(tree, CAM, 0.0)
    assert len(ws) == 7
    assert all(0.97 < w["width_ratio"] < 1.03 and abs(w["shift_cm"]) < 0.3 for w in ws)
    cx, cz, r, used = mg.dbh_from_masks(tree, CAM, 0.0)
    assert used == 7
    assert abs(200 * r - true_dbh_cm(record)) < 1.0  # within 1 cm without camera noise
    assert np.hypot(cx - 0.06, cz - 0.04) < 0.02  # and the trunk is found where it is


def test_narrow_arc_like_orb():
    record, masks = fake_tree(1, CAM, start=1.0, step=np.radians(5), circles=DENSE, size=REAL)  # 7 views over 30 degrees
    cx, cz, r, used = mg.dbh_from_masks(as_tree(1, record, masks), CAM, 0.0)
    assert abs(200 * r - true_dbh_cm(record)) < 2.0


def test_sideways_photos():
    record, masks = fake_tree(2, CAM, sideways=True, circles=DENSE, size=REAL)
    tree = as_tree(2, record, masks)
    assert mg.top_of_photo(tree, CAM) == "left"
    assert mg.top_of_photo(as_tree(0, *fake_tree(0, CAM, circles=DENSE, size=REAL)), CAM) == "top"
    assert abs(200 * mg.dbh_from_masks(tree, CAM, 0.0)[2] - true_dbh_cm(record)) < 1.0


def test_camera_noise_shows_as_a_shift_not_as_a_thinner_mask():
    record, masks = fake_tree(3, CAM, noise=(0.03, 0.0), circles=DENSE, size=REAL)  # cameras off by about 3 cm, rotation exact
    ws = mg.width_and_shift(as_tree(3, record, masks), CAM, 0.0)
    assert np.median([w["width_ratio"] for w in ws]) > 0.9
    assert np.median([abs(w["shift_cm"]) for w in ws]) > 0.3


def test_whole_script_on_a_small_tar(tmp_path):
    made = [fake_tree(0, CAM, sideways=True, circles=DENSE, size=REAL),
            fake_tree(1, CAM, offset=(-0.04, 0.05), start=1.0, sideways=True, circles=DENSE, size=REAL)]
    trees, tar_path = write_dataset(tmp_path, made)
    summary = mg.main(["--tar", str(tar_path), "--trees", str(trees), "--out", str(tmp_path / "out"),
                       "--index", str(tmp_path / "index.json")])
    assert summary["trees"] == summary["trees_fitted"] == 2
    assert summary["top_of_photo_points"] == {"left": 2}
    assert summary["dbh_from_masks"]["mae_cm"] < 1.0
    assert 0.97 < summary["width_ratio"]["median"] < 1.03
    assert (tmp_path / "out" / "mask_geometry.csv").exists()
