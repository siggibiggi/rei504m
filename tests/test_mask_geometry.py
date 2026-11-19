import io
import json
import os
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import numpy as np
import mask_geometry as mg
import train_seg
from test_check_projection import as_tree, fake_tree, write_dataset

CAM = mg.ORB_CAMERA
DENSE = 300  # a circle every 2.5 cm, like Orb's trunks, so the fake masks have smooth edges
REAL = (1280, 720)  # Orb's photo size: at small sizes the drawn masks are a pixel too wide


def make(number=0, **kw):
    kw.setdefault("circles", DENSE)
    kw.setdefault("size", REAL)
    record, masks = fake_tree(number, CAM, **kw)
    return record, masks, as_tree(number, record, masks)


def true_dbh_cm(record):
    return 100 * record["DBH"]


def test_size_groups_match_evaluate():
    assert [mg.size_group(x) for x in (9, 15, 30, 44.9, 60)] == [
        "under 15 cm", "15 to 25 cm", "25 to 35 cm", "35 to 45 cm", "45 cm and over"]


def test_perfect_masks_give_the_true_width_and_dbh():
    record, _, tree = make(0)
    views = mg.measure_views(tree, CAM, 0.0)
    assert len(views) == 7
    assert all(0.98 < v["width_ratio"] < 1.02 and abs(v["shift_cm"]) < 0.3 for v in views)
    assert all(abs(200 * v["oracle_r"] - true_dbh_cm(record)) < 0.5 for v in views)
    fit = mg.dbh_from_masks(tree, CAM, 0.0)
    assert fit["views"] == 7 and fit["dropped"] == 0
    assert abs(200 * fit["r"] - true_dbh_cm(record)) < 0.5
    assert np.hypot(fit["cx"] - 0.06, fit["cz"] - 0.04) < 0.02  # the trunk is found where it is


def test_narrow_arc_like_orb():
    record, _, tree = make(1, start=1.0, step=np.radians(5))  # 7 views over 30 degrees
    assert abs(200 * mg.dbh_from_masks(tree, CAM, 0.0)["r"] - true_dbh_cm(record)) < 1.0


def test_trunk_far_from_the_middle_of_the_scene():
    record, _, tree = make(2, offset=(3.0, 2.0), start=0.5, step=np.radians(5))
    fit = mg.dbh_from_masks(tree, CAM, 0.0)
    assert "failed" not in fit and abs(200 * fit["r"] - true_dbh_cm(record)) < 1.0
    assert np.hypot(fit["cx"] - 3.0, fit["cz"] - 2.0) < 0.05


def test_sideways_photos():
    record, _, tree = make(3, sideways=True)
    assert mg.top_of_photo(tree, CAM, 0.0) == "left"
    assert mg.top_of_photo(make(0)[2], CAM, 0.0) == "top"
    assert abs(200 * mg.dbh_from_masks(tree, CAM, 0.0)["r"] - true_dbh_cm(record)) < 0.5


def test_camera_noise_shows_as_a_shift_not_as_a_thinner_mask():
    record, _, tree = make(4, noise=(0.03, 0.0))  # cameras off by about 3 cm, rotation exact
    views = mg.measure_views(tree, CAM, 0.0)
    assert np.median([v["width_ratio"] for v in views]) > 0.9
    assert np.median([abs(v["shift_cm"]) for v in views]) > 0.3


def test_too_few_masks_gives_no_dbh():
    record, masks, tree = make(5)
    tree.masks = masks[:3] + [None] * 4
    assert "only 3 photos" in mg.dbh_from_masks(tree, CAM, 0.0)["failed"]


def test_the_whole_circle_at_breast_height():
    record, _, tree = make(7, lean=(0.05, -0.03))
    dbh, how, centre = mg.measure_circle(tree, CAM, 0.0)
    assert how == "fit" and abs(dbh - true_dbh_cm(record)) < 0.5
    assert mg.centre_error_cm(tree, centre, 0.0) < 1.0  # the circle is where the trunk is
    assert mg.measure_dbh(tree, CAM, 0.0) == (dbh, how)  # the DBH is the same as before


def test_true_centre_lies_between_two_circles():
    _, _, tree = make(8, circles=40, lean=(0.1, 0.0))  # a circle every 19 cm, leaning 10 cm per metre
    assert np.allclose(mg.true_centre(tree, 1.0), [0.06 + 0.1 * 1.0, 0.04], atol=1e-6)
    assert abs(mg.centre_error_cm(tree, (0.16, 0.07), 1.0) - 3.0) < 1e-6


def test_a_failed_fit_still_gives_a_centre():
    record, masks, tree = make(5)
    tree.masks = masks[:3] + [None] * 4  # too few photos for the circle fit
    dbh, how, centre = mg.measure_circle(tree, CAM, 0.0)
    assert how == "fallback" and centre is not None
    assert mg.centre_error_cm(tree, centre, 0.0) < 1.0  # where the cameras look, here right at the trunk


def test_the_3d_trunk_leans_and_tapers_like_the_tree():
    record, _, tree = make(9, lean=(0.08, -0.04))  # 8 cm and -4 cm sideways per metre up; radius 2 cm less per metre
    trunk = mg.trunk_from_masks(tree, CAM, record["GroundLevel"])
    assert trunk["how"] == "line" and trunk["circles"] >= 4
    assert abs(trunk["lean"][0] - 0.08) < 0.02 and abs(trunk["lean"][1] + 0.04) < 0.02
    assert abs(trunk["taper"] + 0.02) < 0.015
    assert abs(200 * trunk["r"] - true_dbh_cm(record)) < 1.0
    centres, normals, radii = mg.trunk_circles(trunk, record["GroundLevel"])
    k = int(np.argmin(np.abs(centres[:, 1])))  # breast height
    assert mg.centre_error_cm(tree, centres[k, [0, 2]], 0.0) < 1.0 and np.allclose(np.linalg.norm(normals, axis=1), 1)


def test_two_stems_are_marked():
    record, _, tree = make(6)
    assert not mg.is_multi_stem(tree)
    tree.centres[150:, 0] += 0.45  # the upper part jumps 45 cm sideways: a second stem
    assert mg.is_multi_stem(tree)
    assert train_seg.centre_cm(tree, (0.06, 0.04), 0.0) == ""  # its circles mix both stems: no true centre


def test_warns_when_the_camera_reading_changes(tmp_path, capsys):
    path = tmp_path / "projection_check.json"
    path.write_text(json.dumps({"best": CAM.describe()}))
    mg.check_camera_reading(str(path))
    assert "WARNING" not in capsys.readouterr().out
    path.write_text(json.dumps({"best": "some other reading"}))
    mg.check_camera_reading(str(path))
    assert "WARNING" in capsys.readouterr().out


def test_whole_script_goes_on_past_bad_masks(tmp_path):
    made = [fake_tree(0, CAM, sideways=True, circles=DENSE, size=REAL),
            fake_tree(1, CAM, offset=(-0.04, 0.05), start=1.0, sideways=True, circles=DENSE, size=REAL),
            fake_tree(2, CAM, offset=(0.02, -0.03), start=2.0, sideways=True, circles=DENSE, size=REAL)]
    made[1][1][0][:] = False  # tree_1: one empty mask, the tree is still measured from the other 6
    trees, tar_path = write_dataset(tmp_path, made)
    with tarfile.open(tar_path, "r") as tf:  # tree_2: all masks missing from the .tar
        kept = {m.name: tf.extractfile(m).read() for m in tf.getmembers()
                if not ("tree_2_" in m.name and "TrunkMask" in m.name)}
    with tarfile.open(tar_path, "w") as tf:
        for name, data in kept.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    out = tmp_path / "out"
    summary = mg.main(["--tar", str(tar_path), "--trees", str(trees), "--out", str(out),
                       "--index", str(tmp_path / "index.json")])
    assert summary["trees"] == 3 and summary["single_stem_measured"] == 2 and summary["problems"] == 1
    assert summary["photos_without_mask"] == 8  # tree_1: 1 empty, tree_2: 7 missing
    assert summary["trees_with_empty_or_missing_masks"] == ["tree_1", "tree_2"]
    assert summary["top_of_photo_points"] == {"left": 3}
    assert summary["dbh_from_masks"]["mae_cm"] < 0.5
    assert 0.98 < summary["width_ratio"]["median"] < 1.02
    assert summary["centre_from_masks"]["trees"] == 2 and summary["centre_from_masks"]["median_cm"] < 1.0
    assert summary["centre_where_cameras_look"]["trees"] == 2  # compared on the same trees
    rows = (out / "mask_geometry.csv").read_text().splitlines()
    assert len(rows) == 4 and "only 0 photos" in rows[3]
    assert ",6,1," in rows[2]  # tree_1: 6 photos with a mask, 1 without


def test_camera_for_picks_the_reading_per_tree():
    portrait, _ = fake_tree(0, mg.ORB_CAMERA, sideways=True)
    landscape, _ = fake_tree(1, mg.LANDSCAPE_CAMERA, sideways=False)
    assert mg.camera_for(portrait) is mg.ORB_CAMERA
    assert mg.camera_for(landscape) is mg.LANDSCAPE_CAMERA
    p, q = mg.upright_scores(landscape["Views"])
    assert q > 0.95 and abs(p) < 0.1


def test_landscape_tree_measured_with_its_own_reading():
    record, masks = fake_tree(3, mg.LANDSCAPE_CAMERA, sideways=False, circles=DENSE, size=REAL)
    tree = as_tree(3, record, masks)
    cam = mg.camera_for(tree)
    assert cam is mg.LANDSCAPE_CAMERA
    fit = mg.dbh_from_masks(tree, cam, 0.0)
    assert "failed" not in fit and abs(200 * fit["r"] - true_dbh_cm(record)) < 0.5
    wrong = mg.dbh_from_masks(tree, mg.ORB_CAMERA, 0.0)  # the Sprint 3 reading on a landscape tree
    assert "failed" in wrong or abs(200 * wrong["r"] - true_dbh_cm(record)) > 2.0


def test_breast_strip_box_covers_breast_height_and_gives_same_dbh():
    """Cropping the masks to a narrow strip around breast height gives the exact same DBH (US22)."""
    for sideways in (True, False):
        record, masks, tree = make(10, sideways=sideways)
        full_dbh, full_how, full_centre = mg.measure_circle(tree, CAM, 0.0)
        boxes = mg.tree_strip_boxes(tree, CAM, 0.0, (360, 640), (720, 1280), strip_width=96)
        assert len(boxes) == 7
        stripped = []
        for m, (r0, r1, c0, c1) in zip(masks, boxes):
            # scale the box from 360x640 to 720x1280
            s = np.zeros_like(m)
            s[2 * r0:2 * r1, 2 * c0:2 * c1] = m[2 * r0:2 * r1, 2 * c0:2 * c1]
            stripped.append(s)
        tree.masks = stripped
        strip_dbh, strip_how, strip_centre = mg.measure_circle(tree, CAM, 0.0)
        assert strip_how == full_how == "fit"
        assert abs(strip_dbh - full_dbh) < 1e-6 and np.allclose(strip_centre, full_centre)
