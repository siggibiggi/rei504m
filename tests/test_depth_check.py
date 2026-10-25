import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import numpy as np
import depth_check as dc
from check_projection import Tree
from mask_geometry import ORB_CAMERA, ray
from test_check_projection import fake_tree


def render_depth_cm(view, centre_xz, r, size):
    """Depth image of an upright cylinder, as Unreal stores it: centimetres along the viewing direction."""
    w, h = size
    forward = ORB_CAMERA.rotation(view) @ ORB_CAMERA.f
    depth = np.full((h, w), 65504.0)
    p = view["position"][[0, 2]] - centre_xz
    for v in range(h):
        for u in range(w):
            d = ray(ORB_CAMERA, view, np.array([u + 0.5, v + 0.5]))
            a, b = d[[0, 2]] @ d[[0, 2]], 2 * p @ d[[0, 2]]
            disc = b * b - 4 * a * (p @ p - r * r)
            if a > 0 and disc >= 0:
                t = (-b - np.sqrt(disc)) / (2 * a)
                if t > 0:
                    depth[v, u] = 100 * t * (d @ forward)
    return depth


def test_depth_gives_the_rendered_radius():
    size = (160, 90)
    record, _ = fake_tree(0, ORB_CAMERA, size=size, sideways=True)
    t = Tree(0, record)
    centre_xz, r = np.array([0.06, 0.04]), 0.18
    for view in t.views[:2]:
        res = dc.view_radius(render_depth_cm(view, centre_xz, r, size), view, np.array([0.06, 0.0, 0.04]), 0.16, 0.0)
        assert res is not None and res["rms_mm"] < 1.0
        assert abs(res["r"] - r) < 0.002  # the rendered 18 cm, not the label's 16 cm


def test_circle_fit():
    a = np.linspace(0, np.pi, 50)
    cx, cz, r, rms = dc.fit_circle(np.column_stack([0.3 + 0.2 * np.cos(a), -0.1 + 0.2 * np.sin(a)]))
    assert abs(cx - 0.3) < 1e-9 and abs(cz + 0.1) < 1e-9 and abs(r - 0.2) < 1e-9 and rms < 1e-9


def test_depth_mask_marks_the_visible_trunk():
    import depth_masks as dm
    size = (160, 90)
    record, masks = fake_tree(0, ORB_CAMERA, size=size, circles=200)  # upright photo: breast height is the middle rows
    t = Tree(0, record)
    view = t.views[0]
    centre_xz = t.centres[np.argmin(np.abs(t.centres[:, 1])), [0, 2]]
    r = t.radii[np.argmin(np.abs(t.centres[:, 1]))]
    depth = render_depth_cm(view, centre_xz, r, size)
    mask = dm.depth_mask(depth, view, t.centres, t.radii)
    straight = depth < 60000  # the rendered (upright) cylinder
    rows = slice(size[1] // 2 - 5, size[1] // 2 + 5)  # around breast height, where the fake trunk is upright too
    assert mask is not None
    assert (mask[rows] & straight[rows]).sum() / (mask[rows] | straight[rows]).sum() > 0.9
