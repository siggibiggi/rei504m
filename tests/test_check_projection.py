import io
import json
import os
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import numpy as np
from PIL import Image
import check_projection as cp

W, H = 320, 180  # small photos keep the tests fast
X, Y, Z = np.eye(3)

# a normal camera like OpenCV: looks along its +Z, right is +X, down is +Y
PLAIN = cp.Convention(((0, 1, 2), (1, 1, 1)), (Z, X, Y))
# like Unreal: looks along +X, right is +Y, up is +Z. Its axes are left-handed, so in our right-handed
# world it draws a mirrored picture
UNREAL = cp.Convention(((0, 1, 2), (1, 1, 1)), (X, Y, -Z))
# a twisted reading: OpenGL camera (looks along -Z, x right, y up) and a quaternion with x, y swapped and z negated
TWISTED = cp.Convention(((1, 0, 2), (1, 1, -1)), (-Z, X, -Y))


def matrix_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return w, np.array([x, y, z])


def small_rotation(rng, degrees):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    a = np.radians(degrees)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def fake_tree(number=0, planted=PLAIN, lean=(0.03, 0.01), offset=(0.06, 0.04), start=0.3, step=2 * np.pi / 7,
              noise=None, sideways=False, circles=40, size=(W, H)):
    """A leaning, tapering trunk and 7 cameras around it at breast height, written the way `planted` reads them.

    Like a real tree, most of the trunk is above the photo. With noise=(metres, degrees) the masks are drawn
    from the true cameras but Trees.json gets slightly wrong ones, like Orb's deliberate camera noise.
    sideways=True turns the cameras 90 degrees, so world up is at the left of the photo, like Orb's photos.
    size=(width, height) of the photos; the lens is 90 degrees wide, like Orb's.
    Returns the Trees.json element and the masks.
    """
    rng = np.random.default_rng(number)
    ys = np.linspace(-1.5, 6.0, circles)
    centres = np.stack([offset[0] + lean[0] * ys, ys, offset[1] + lean[1] * ys], axis=1)
    radii = np.clip(0.16 - 0.02 * ys, 0.03, None)
    pts = cp.rings(centres, np.tile(Y, (len(ys), 1)), radii)
    target = np.array([offset[0], 0.0, offset[1]])
    local = np.stack([planted.r, planted.d, planted.f], axis=1)
    views, masks = [], []
    for k in range(7):
        a = start + step * k
        pos = np.array([1.4 * np.cos(a), 0.05, 1.4 * np.sin(a)])
        fw = (target - pos) / np.linalg.norm(target - pos)
        dw = -Y - (-Y @ fw) * fw
        dw /= np.linalg.norm(dw)
        rw = np.cross(dw, fw) * (1 if np.linalg.det(local) > 0 else -1)
        if sideways:
            rw, dw = dw, -rw  # image right shows world down, image left shows world up
        R = np.stack([rw, dw, fw], axis=1) @ local.T  # true camera-to-world rotation
        true_view = {"position": pos, "fx": size[0] / 2, "fy": size[0] / 2, "cx": size[0] / 2, "cy": size[1] / 2}
        w, a_ = matrix_to_quat(R)
        v = np.zeros(3)
        v[list(planted.perm)] = a_ * planted.signs  # undo the planted twist, so `planted` reads R back
        true_view.update(RotationQuaternionW=w, RotationQuaternionX=v[0], RotationQuaternionY=v[1], RotationQuaternionZ=v[2])
        masks.append(cp.silhouette(pts, true_view, planted, (size[1], size[0]), centres=centres))
        if noise:
            pos = pos + rng.normal(0, noise[0], 3)
            w, a_ = matrix_to_quat(small_rotation(rng, noise[1]) @ R)
            v = np.zeros(3)
            v[list(planted.perm)] = a_ * planted.signs
        views.append({"Image": f"images/tree_{number}_view_{k}.png",
                      "TrunkMask": f"images/tree_{number}_view_{k}-TrunkMask.png",
                      "CameraLocation": f"X={pos[0]:.6f} Y={pos[1]:.6f} Z={pos[2]:.6f}",
                      "RotationQuaternionW": w, "RotationQuaternionX": v[0], "RotationQuaternionY": v[1],
                      "RotationQuaternionZ": v[2], "fx": size[0] / 2, "fy": size[0] / 2, "cx": size[0] / 2,
                      "cy": size[1] / 2})
    record = {"GroundLevel": -1.3, "DBH": float(2 * radii[np.argmin(np.abs(ys))]), "Species": "fake",
              "Circles": [{"Centre": f"X={c[0]:.6f} Y={c[1]:.6f} Z={c[2]:.6f}", "Normal": "X=0 Y=1 Z=0",
                           "Radius": float(r)} for c, r in zip(centres, radii)],
              "Views": views}
    return record, masks


def as_tree(number, record, masks):
    t = cp.Tree(number, record)
    t.masks = masks
    return t


def same_picture(a, b, trees):
    probe = np.random.default_rng(1).uniform([-0.3, -1.0, -0.3], [0.3, 1.5, 0.3], (50, 3))
    return all(np.allclose(a.project(probe, v)[:2], b.project(probe, v)[:2], atol=0.5) for t in trees for v in t.views)


def test_identity_quaternion_is_no_rotation():
    assert np.allclose(cp.quat_to_matrix(1, 0, 0, 0), np.eye(3))


def test_planted_camera_sees_the_trunk_in_the_middle():
    record, _ = fake_tree()
    t = cp.Tree(0, record)
    u, v, depth = PLAIN.project(np.array([[0.06, 0.0, 0.04]]), t.views[0])
    assert depth[0] > 1.3 and abs(u[0] - W / 2) < 1 and abs(v[0] - H / 2) < 1


def test_search_finds_the_planted_reading():
    trees = [as_tree(0, *fake_tree())]
    results = cp.search(trees, scale=1.0)[0]
    best = results[0]
    assert best["iou"] > 0.99 and best["orientation"] == "right way up" and best["right_handed"]
    assert same_picture(best["conv"], PLAIN, trees)
    clear, runner, _ = cp.verdict(results)
    assert clear and best["iou"] - runner["iou"] >= cp.CLOSE


def test_mirrored_camera_is_reported_as_mirrored():
    trees = [as_tree(0, *fake_tree(0, UNREAL))]
    best = cp.search(trees, scale=1.0)[0][0]
    assert same_picture(best["conv"], UNREAL, trees)
    assert best["orientation"] == "right way up" and not best["right_handed"]


def test_twisted_reading_with_noisy_cameras_on_a_narrow_arc():
    # Orb-like: 7 views 5 degrees apart, cameras off by about 3 cm and 0.7 degrees, three different trees
    trees = [as_tree(n, *fake_tree(n, TWISTED, lean=lean, offset=off, start=s, step=np.radians(5), noise=(0.03, 0.7)))
             for n, lean, off, s in [(0, (0.03, 0.01), (0.06, 0.04), 0.3), (1, (-0.02, 0.04), (-0.05, 0.02), 2.0),
                                     (2, (0.01, -0.03), (0.02, -0.07), 4.1)]]
    results = cp.search(trees)[0]
    best = results[0]
    assert same_picture(best["conv"], TWISTED, trees)
    assert best["orientation"] == "right way up" and best["right_handed"]
    assert best["iou"] > 0.85


def test_masks_stored_as_zero_and_one():
    record, masks = fake_tree()
    buf = io.BytesIO()
    Image.fromarray(masks[0].astype(np.uint8)).save(buf, format="PNG")  # 0/1, not 0/255
    m = cp.load_mask(buf.getvalue(), record["Views"][0])
    assert m.sum() == masks[0].sum() > 0


def write_dataset(tmp_path, made):
    """Trees.json and a small .tar in Orb's layout (photos and masks under Saved/dataset_test/images/)."""
    trees = tmp_path / "Trees.json"
    trees.write_text(json.dumps({"Elements": [rec for rec, _ in made]}))
    tar_path = tmp_path / "dataset.tar"
    with tarfile.open(tar_path, "w") as tf:
        for rec, masks in made:
            for v, mask in zip(rec["Views"], masks):
                for name, img in [(v["Image"], Image.new("RGB", (mask.shape[1], mask.shape[0]), (90, 120, 90))),
                                  (v["TrunkMask"], Image.fromarray(mask.astype(np.uint8) * 255))]:
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    info = tarfile.TarInfo("Saved/dataset_test/" + name)
                    info.size = buf.tell()
                    buf.seek(0)
                    tf.addfile(info, buf)
    return trees, tar_path


def test_whole_script_on_a_small_tar(tmp_path):
    made = [fake_tree(0), fake_tree(1, offset=(-0.04, 0.05), start=1.0)]
    trees, tar_path = write_dataset(tmp_path, made)
    out = tmp_path / "out"
    args = ["--tar", str(tar_path), "--trees", str(trees), "--tree", "0", "1", "--out", str(out)]
    summary = cp.main(args)
    assert summary["best_iou"] > 0.97 and summary["best_orientation"] == "right way up" and summary["clear"]
    assert (out / "tree_0_projection.png").exists() and (out / "tree_1_projection.png").exists()
    assert (out / "dataset.tar.index.json").exists()
    assert cp.main(args)["best_iou"] == summary["best_iou"]  # second run reads through the saved index
