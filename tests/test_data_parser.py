import json
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_parser import parse_xyz, resample_circles, process_dataset


def test_parse_xyz():
    res = parse_xyz("X=1.5 Y=-2.25 Z=10.0")
    assert res == [1.5, -2.25, 10.0]


def test_resample_circles_shape_and_normals():
    circles_data = []
    for y in np.linspace(-1.3, 1.3, 10):
        circles_data.append({
            "Centre": f"X=0.0 Y={y:.3f} Z=0.0",
            "Normal": "X=0.0 Y=2.0 Z=0.0",
            "Radius": 0.15
        })
    res = resample_circles(circles_data, ground_level=-1.3, expected_dbh=0.30, tree_id="tree_0", num_circles=64)
    assert res.shape == (64, 7)
    norm = np.linalg.norm(res[:, 3:6], axis=1)
    assert np.allclose(norm, 1.0)
    assert np.allclose(res[:, 6], 0.15)


def test_resample_circles_ground_and_max_height_filter():
    circles_data = [
        {"Centre": "X=0.0 Y=-2.0 Z=0.0", "Normal": "X=0.0 Y=1.0 Z=0.0", "Radius": 0.2},
        {"Centre": "X=0.0 Y=-0.5 Z=0.0", "Normal": "X=0.0 Y=1.0 Z=0.0", "Radius": 0.2},
        {"Centre": "X=0.0 Y=0.5 Z=0.0", "Normal": "X=0.0 Y=1.0 Z=0.0", "Radius": 0.2},
        {"Centre": "X=0.0 Y=2.0 Z=0.0", "Normal": "X=0.0 Y=1.0 Z=0.0", "Radius": 0.2},
    ]
    res = resample_circles(circles_data, ground_level=-1.0, expected_dbh=0.4, tree_id="tree_1", num_circles=64, max_height=1.0)
    assert res.shape == (64, 7)
    assert np.all(res[:, 1] >= -1.0)
    assert np.all(res[:, 1] <= 1.0)


def test_resample_circles_no_valid_circles_raises():
    circles_data = [
        {"Centre": "X=0.0 Y=-2.0 Z=0.0", "Normal": "X=0.0 Y=1.0 Z=0.0", "Radius": 0.2}
    ]
    with pytest.raises(ValueError, match="has no circles"):
        resample_circles(circles_data, ground_level=0.0, expected_dbh=0.4, tree_id="tree_bad")


def test_resample_circles_single_valid_circle():
    circles_data = [
        {"Centre": "X=0.0 Y=-2.0 Z=0.0", "Normal": "X=0.0 Y=1.0 Z=0.0", "Radius": 0.2},
        {"Centre": "X=1.0 Y=0.0 Z=2.0", "Normal": "X=0.0 Y=1.0 Z=0.0", "Radius": 0.25}
    ]
    res = resample_circles(circles_data, ground_level=-0.5, expected_dbh=0.5, tree_id="tree_single", num_circles=64)
    assert res.shape == (64, 7)
    assert np.allclose(res[:, 0], 1.0)
    assert np.allclose(res[:, 1], 0.0)
    assert np.allclose(res[:, 2], 2.0)
    assert np.allclose(res[:, 6], 0.25)


def test_process_dataset_creates_valid_npz(tmp_path):
    fake_json_data = {
        "Elements": [
            {
                "Species": "Pine",
                "DBH": 0.32,
                "GroundLevel": -1.3,
                "Circles": [
                    {"Centre": f"X=0.0 Y={y:.3f} Z=0.0", "Normal": "X=0.0 Y=1.0 Z=0.0", "Radius": 0.16}
                    for y in np.linspace(-1.3, 1.3, 10)
                ],
                "Views": [
                    {
                        "CameraLocation": f"X=1.0 Y={v} Z=2.0",
                        "RotationQuaternionW": 1.0,
                        "RotationQuaternionX": 0.0,
                        "RotationQuaternionY": 0.0,
                        "RotationQuaternionZ": 0.0
                    }
                    for v in range(7)
                ]
            }
        ]
    }
    json_path = str(tmp_path / "Trees.json")
    out_npz_path = str(tmp_path / "dataset.npz")
    with open(json_path, "w") as f:
        json.dump(fake_json_data, f)

    process_dataset(json_path, out_npz_path, max_height=1.3)
    assert os.path.exists(out_npz_path)

    data = np.load(out_npz_path)
    assert list(data["tree_id"]) == ["tree_0"]
    assert list(data["species"]) == ["Pine"]
    assert np.allclose(data["dbh"], [0.32])
    assert np.allclose(data["ground_level"], [-1.3])
    assert data["circles"].shape == (1, 64, 7)
    assert data["poses"].shape == (1, 7, 7)
    assert data["image_paths"].shape == (1, 7)
    assert data["image_paths"][0, 0] == "images/tree_0_view_0.png"
