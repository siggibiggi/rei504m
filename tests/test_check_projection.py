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

W, H = 320, 180  # small photos keep the test fast


def matrix_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return w, x, y, z


# planted reading, like Unreal: the camera looks along its +X, right is +Y, up is +Z (so down is -Z)
PLANTED = cp.Convention(((0, 1, 2), (1, 1, 1)), False, (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                                                         np.array([0, 0, -1.0])))


def fake_tree():
    """A slightly leaning, tapering trunk off the origin, and 7 cameras around it at breast height.

    Like a real tree, most of the trunk is above the photo, which once fooled the quick pre-filter.
    """
    ys = np.linspace(-1.5, 6.0, 40)
    centres = np.stack([0.06 + 0.03 * ys, ys, 0.04 + 0.01 * ys], axis=1)
    normals = np.tile([0.0, 1.0, 0.0], (len(ys), 1))
    radii = np.clip(0.16 - 0.02 * ys, 0.03, None)
    target = np.array([0.06, 0.0, 0.04])
    local = np.stack([PLANTED.r, PLANTED.d, PLANTED.f], axis=1)
    views = []
    for k in range(7):
        a = 2 * np.pi * k / 7 + 0.3
        pos = np.array([1.4 * np.cos(a), 0.05, 1.4 * np.sin(a)])
        fw = (target - pos) / np.linalg.norm(target - pos)
        dw = np.array([0, -1.0, 0]) - (np.array([0, -1.0, 0]) @ fw) * fw
        dw /= np.linalg.norm(dw)
        rw = np.cross(dw, fw) * (1 if np.linalg.det(local) > 0 else -1)
        R = np.stack([rw, dw, fw], axis=1) @ local.T  # camera-to-world, a proper rotation
        w, x, y, z = matrix_to_quat(R)
        views.append({"Image": f"images/tree_0_view_{k}.png", "TrunkMask": f"images/tree_0_view_{k}-TrunkMask.png",
                      "CameraLocation": f"X={pos[0]:.6f} Y={pos[1]:.6f} Z={pos[2]:.6f}",
                      "RotationQuaternionW": w, "RotationQuaternionX": x, "RotationQuaternionY": y,
                      "RotationQuaternionZ": z, "fx": W / 2, "fy": W / 2, "cx": W / 2, "cy": H / 2,
                      "position": pos})
    return centres, normals, radii, views


def test_identity_quaternion_is_no_rotation():
    assert np.allclose(cp.quat_to_matrix(1, 0, 0, 0), np.eye(3))


def test_planted_camera_sees_the_trunk_in_the_middle():
    centres, _, _, views = fake_tree()
    u, v, depth = PLANTED.project(np.array([[0.06, 0.0, 0.04]]), views[0])
    assert depth[0] > 1.3 and abs(u[0] - W / 2) < 1 and abs(v[0] - H / 2) < 1


def test_search_finds_the_planted_reading():
    centres, normals, radii, views = fake_tree()
    pts = cp.rings(centres, normals, radii)
    masks = [cp.silhouette(pts, v, PLANTED, (H, W)) for v in views]
    top, _ = cp.search(centres, normals, radii, views, masks, scale=1.0)
    score, conv, _ = top[0]
    assert score > 0.97
    assert cp.upright(conv, views)
    # whatever the winner is called, it must draw exactly what the planted reading draws
    probe = np.random.default_rng(0).uniform([-0.3, -1.0, -0.3], [0.3, 1.5, 0.3], (50, 3))
    for v in views:
        a, b = PLANTED.project(probe, v)[:2], conv.project(probe, v)[:2]
        assert np.allclose(a, b, atol=0.5)


def test_whole_script_on_a_small_tar(tmp_path):
    centres, normals, radii, views = fake_tree()
    pts = cp.rings(centres, normals, radii)
    record = {"GroundLevel": -1.3, "DBH": 0.32, "Species": "fake",
              "Circles": [{"Centre": f"X={c[0]:.6f} Y={c[1]:.6f} Z={c[2]:.6f}", "Normal": "X=0 Y=1 Z=0", "Radius": float(r)}
                          for c, r in zip(centres, radii)],
              "Views": [{k: val for k, val in v.items() if k != "position"} for v in views]}
    trees = tmp_path / "Trees.json"
    trees.write_text(json.dumps({"Elements": [record]}))
    tar_path = tmp_path / "dataset.tar"
    with tarfile.open(tar_path, "w") as tf:
        for v in views:
            mask = cp.silhouette(pts, v, PLANTED, (H, W))
            for name, img in [(v["Image"], Image.new("RGB", (W, H), (90, 120, 90))),
                              (v["TrunkMask"], Image.fromarray(mask.astype(np.uint8) * 255))]:
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                info = tarfile.TarInfo("Saved/dataset_test/" + name)
                info.size = buf.tell()
                buf.seek(0)
                tf.addfile(info, buf)
    out = tmp_path / "out"
    cp.main(["--tar", str(tar_path), "--trees", str(trees), "--tree", "0", "--out", str(out)])
    result = json.loads((out / "tree_0_projection.json").read_text())
    assert result["iou_mean"] > 0.97
    assert (out / "tree_0_projection.png").exists()
