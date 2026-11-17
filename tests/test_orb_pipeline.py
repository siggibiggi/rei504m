"""Orb's packed datasets end to end on fake data: .tar -> pack -> trunk mask model -> DBH by geometry."""
import io
import json
import os
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import numpy as np
import torch
from PIL import Image
import make_hints
import mask_geometry as mg
import pack_orb
import pytest
import train_seg
from data.orb import TarIndex, is_multi_stem, split_of, stable_split, tree_name
from seg_model import TrunkSegNet
from test_check_projection import as_tree, fake_tree

CAM = mg.ORB_CAMERA
SIZE = (256, 144)  # small photos keep the tests fast


def photo_with_trunk(mask, rng):
    """A fake photo: noisy background with a brown trunk where the mask is, so a model has something to see."""
    img = rng.integers(60, 200, (*mask.shape, 3)).astype(np.uint8)
    img[mask] = [110, 80, 50]
    return Image.fromarray(img)


def make_orb_tar(tmp_path, numbers, folder="Saved/dataset_test/", same_shape=False, cam=CAM):
    """A .tar in Orb's layout (Trees.json and images/ inside one folder, files in shuffled order).

    Every tree leans a little differently, so each has its own shape; same_shape=True makes them copies.
    """
    rng = np.random.default_rng(0)
    made = [fake_tree(n, cam, sideways=cam is CAM, circles=120, size=SIZE, start=0.4 * i, step=np.radians(5),
                      lean=(0.03, 0.01) if same_shape else (0.02 + 0.004 * i, 0.01))
            for i, n in enumerate(numbers)]
    files = {"Trees.json": json.dumps({"Elements": [rec for rec, _ in made]}).encode()}
    for rec, masks in made:
        for v, mask in zip(rec["Views"], masks):
            for name, img in [(v["Image"], photo_with_trunk(mask, rng)),
                              (v["TrunkMask"], Image.fromarray(mask.astype(np.uint8) * 255))]:
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                files[name] = buf.getvalue()
    names = list(files)
    rng.shuffle(names)
    path = tmp_path / "dataset_test.tar"
    with tarfile.open(path, "w") as tf:
        for name in names:
            info = tarfile.TarInfo(folder + name)
            info.size = len(files[name])
            tf.addfile(info, io.BytesIO(files[name]))
    return path, made


def numbers_with_every_split(train=4, val=2, test=2):
    """Tree numbers whose names fall into each group, since the group comes from the name."""
    want, picked = {"train": train, "val": val, "test": test}, []
    for n in range(500):
        s = split_of(f"tree_{n}")
        if want[s] > 0:
            want[s] -= 1
            picked.append(n)
        if not any(want.values()):
            return picked
    raise AssertionError("not enough names")


def test_tar_index_reads_files_and_is_saved(tmp_path):
    path, made = make_orb_tar(tmp_path, [3, 7])
    cache = tmp_path / "index.json"
    index = TarIndex(str(path), str(cache))
    assert cache.exists() and index.folder == "Saved/dataset_test/"
    assert [tree_name(r) for r in index.trees_json()] == ["tree_3", "tree_7"]
    photo = Image.open(io.BytesIO(index.read("images/tree_7_view_6.png")))
    assert photo.size == SIZE
    again = TarIndex(str(path), str(cache))  # read from the saved index
    assert again.files == index.files and again.has("images/tree_3_view_0-TrunkMask.png")


def test_tar_without_the_saved_folder(tmp_path):
    """Orb's later .tar files have no extra Saved/ folder (Jón, 27 October): the dataset folder is found anyway."""
    for folder in ("dataset_new/", ""):  # one folder, or the files right at the top of the .tar
        where = tmp_path / (folder.strip("/") or "top")
        where.mkdir()
        path, _ = make_orb_tar(where, [3, 7], folder=folder)
        index = TarIndex(str(path), str(where / "index.json"))
        assert index.folder == folder and [tree_name(r) for r in index.trees_json()] == ["tree_3", "tree_7"]
        meta = pack_orb.main(["--tar", str(path), "--out", str(where / "pack"), "--size", "64", "36", "--workers", "0"])
        assert len(meta["trees"]) == 2


def test_split_never_changes_when_trees_are_added():
    first = stable_split([f"tree_{n}" for n in range(1000)])
    more = stable_split([f"tree_{n}" for n in range(3000)])
    for group in ("train", "val", "test"):
        assert set(first[group]) <= set(more[group])
    shares = {g: len(v) / 3000 for g, v in more.items()}
    assert abs(shares["test"] - 0.1) < 0.02 and abs(shares["val"] - 0.1) < 0.02


def test_two_stems():
    record, _ = fake_tree(0, CAM, circles=40)
    assert not is_multi_stem(record)
    record["Circles"][30]["Centre"] = "X=0.9 Y=4.0 Z=0.0"
    assert is_multi_stem(record)


def test_fallback_gives_the_dbh_too():
    record, masks = fake_tree(0, CAM, circles=300, size=(1280, 720), sideways=True)
    tree = as_tree(0, record, masks)
    assert abs(200 * mg.fallback_dbh(tree, CAM, 0.0) - 100 * record["DBH"]) < 1.5
    dbh, how = mg.measure_dbh(tree, CAM, 0.0)
    assert how == "fit" and abs(dbh - 100 * record["DBH"]) < 0.5


def test_strong_photo_changes_keep_the_trunk_sharp():
    torch.manual_seed(0)
    x, y = torch.rand(3, 36, 64), torch.zeros(1, 36, 64)
    y[:, 10:20, :] = 1.0  # the trunk
    for _ in range(20):
        a, m = train_seg.augment(x.clone(), y.clone(), strong=True)
        assert a.shape == x.shape and torch.equal(m.sum(), y.sum()) and 0 <= a.min() and a.max() <= 1


def test_mask_model_keeps_the_photo_size():
    out = TrunkSegNet(pretrained=False)(torch.randn(2, 3, 72, 128))
    assert out.shape == (2, 1, 72, 128)


def test_light_mask_model_is_smaller_and_keeps_size():
    full_model = TrunkSegNet(pretrained=False, arch="resnet18")
    light_model = TrunkSegNet(pretrained=False, arch="light")
    n_full = sum(p.numel() for p in full_model.parameters())
    n_light = sum(p.numel() for p in light_model.parameters())
    assert n_light < 0.25 * n_full  # ~2.8M vs 14.4M parameters
    out = light_model(torch.randn(2, 3, 72, 32))
    assert out.shape == (2, 1, 72, 32)
    light_4ch = TrunkSegNet(pretrained=False, in_channels=4, arch="light").eval()
    light_4ch.load_weights(light_model.eval().state_dict())
    x, hint = torch.randn(1, 3, 72, 32), torch.rand(1, 1, 72, 32)
    with torch.no_grad():
        assert torch.allclose(light_model(x), light_4ch(torch.cat([x, hint], 1)), atol=1e-5)


def test_hint_model_starts_like_the_first_model():
    torch.manual_seed(0)
    first = TrunkSegNet(pretrained=False).eval()
    second = TrunkSegNet(pretrained=False, in_channels=4).eval()
    second.load_weights(first.state_dict())  # the hint channel starts at zero
    x, hint = torch.randn(1, 3, 72, 128), torch.rand(1, 1, 72, 128)
    with torch.no_grad():
        assert torch.allclose(first(x), second(torch.cat([x, hint], 1)), atol=1e-5)


def test_hint_flips_with_the_photo_and_is_jittered():
    torch.manual_seed(0)
    x, y = torch.rand(3, 36, 64), torch.zeros(1, 36, 64)
    y[:, 10:20, 5:40] = 1.0  # a trunk that is not symmetric, so every flip shows
    for _ in range(10):
        a, m, h = train_seg.augment(x.clone(), y.clone(), hint=y.clone())
        assert torch.equal(m, h)  # the hint is flipped exactly like the mask
    for _ in range(30):
        j = train_seg.jitter_hint(y.clone())
        assert j.shape == y.shape and 0 <= j.min() and j.max() <= 1


def test_hint_is_the_trunk_and_never_uses_the_true_circles():
    record, masks = fake_tree(0, CAM, circles=300, size=(1280, 720), sideways=True, lean=(0.06, 0.02))
    tree = as_tree(0, record, masks)
    hints, trunk = make_hints.hint_for_tree(tree, CAM, record["GroundLevel"], (360, 640), 0.5)
    small = [np.asarray(Image.fromarray(m).resize((640, 360))) for m in masks]
    assert trunk["how"] == "line" and min(make_hints.iou(h, m) for h, m in zip(hints, small)) > 0.9
    tree.centres[:], tree.radii[:], tree.rings[:] = 0.0, 1.0, 0.0  # wrong true circles: the same hint
    again, _ = make_hints.hint_for_tree(tree, CAM, record["GroundLevel"], (360, 640), 0.5)
    assert all(np.array_equal(a, b) for a, b in zip(hints, again))


def test_duplicate_trees_share_a_group(tmp_path):
    a = next(n for n in range(500) if split_of(f"tree_{n}") == "train")
    b = next(n for n in range(a + 1, 500) if split_of(f"tree_{n}") == "test")
    path, _ = make_orb_tar(tmp_path, [b, a], same_shape=True)  # one tree under two numbers
    meta = pack_orb.main(["--tar", str(path), "--out", str(tmp_path / "pack"), "--size", "64", "36", "--workers", "0"])
    by_name = {t["name"]: t for t in meta["trees"]}
    assert by_name[f"tree_{b}"]["split"] == by_name[f"tree_{a}"]["split"] == "train"  # the lower number decides
    assert by_name[f"tree_{b}"]["duplicate_of"] == f"tree_{a}" and by_name[f"tree_{a}"]["duplicate_of"] == ""


def test_pack_then_train_then_measure(tmp_path):
    numbers = numbers_with_every_split()
    path, made = make_orb_tar(tmp_path, numbers)
    pack = tmp_path / "pack"
    meta = pack_orb.main(["--tar", str(path), "--out", str(pack), "--size", "128", "72", "--workers", "0"])
    images = np.load(pack / "images.npy", mmap_mode="r")
    masks = np.load(pack / "masks.npy", mmap_mode="r")
    assert images.shape == (7 * len(numbers), 72, 128, 3) and masks.shape == (7 * len(numbers), 72, 128)
    assert meta["full_size"] == list(SIZE)
    assert 0 < masks.max() == 255 and len(np.unique(masks)) > 2  # soft edges after shrinking
    assert {t["split"] for t in meta["trees"]} == {"train", "val", "test"}

    summary = train_seg.main(["--pack", str(pack), "--runs", str(tmp_path / "runs"), "--epochs", "1",
                              "--batch-size", "4", "--workers", "0", "--allow-cpu", "--no-pretrained",
                              "--copy-to", str(tmp_path / "copy")])
    assert summary["test_one_stem"]["trees"] == 2
    assert sum(summary["test_methods"].values()) == 2  # no test tree is left out
    assert summary["test_orb_masks"]["trees"] == 2 and summary["test_orb_masks"]["mae_cm"] < 2.0
    assert sum(summary["test_orb_masks_methods"].values()) == 2  # counted the same way as the model
    assert summary["test_centre"]["trees"] == 2  # every tree gets a centre
    fit_only = summary["test_centre_fit"].get("trees", 0)
    assert fit_only == summary["test_methods"]["fit"]  # the circle fit alone ...
    assert summary["test_centre_where_cameras_look"].get("trees", 0) == fit_only  # ... against the same trees
    assert summary["test_orb_masks_centre"]["trees"] == 2 and summary["test_orb_masks_centre"]["median_cm"] < 3.0
    run = tmp_path / "runs" / os.listdir(tmp_path / "runs")[0]
    header = (run / "predictions_test.csv").read_text().splitlines()[0].split(",")
    assert {"centre_error_cm", "orb_mask_centre_error_cm", "aim_centre_error_cm"} <= set(header)
    for name in ("best.pt", "summary.json", "history.json", "predictions_test.csv", "breakdown_test.json"):
        assert (run / name).exists()
    copied = tmp_path / "copy" / run.name
    assert sorted(os.listdir(copied)) == ["breakdown_test.json", "history.json", "predictions_test.csv", "summary.json"]
    assert isinstance(summary["flips"], bool) and "failure_dbh_cm" in summary  # chosen on train and val trees

    again = train_seg.main(["--pack", str(pack), "--eval-only", str(run), "--workers", "0", "--allow-cpu",
                            "--copy-to", ""])  # measure the trained run again, without training
    assert again["best_epoch"] == summary["best_epoch"] and again["test_one_stem"]["trees"] == 2
    assert (run / "summary_first.json").exists() and (run / "predictions_test_first.csv").exists()

    # the second model: hints from the first model's masks of all 7 photos and the cameras
    made_hints = make_hints.main(["--pack", str(pack), "--run", str(run), "--allow-cpu"])
    hints = np.load(made_hints["hints"], mmap_mode="r")
    assert hints.shape == masks.shape and sum(made_hints["how"].values()) == len(numbers)
    second = train_seg.main(["--pack", str(pack), "--runs", str(tmp_path / "runs2"), "--epochs", "1",
                             "--batch-size", "4", "--workers", "0", "--allow-cpu", "--hints", made_hints["hints"],
                             "--init", str(run), "--copy-to", ""])
    assert second["hints"] == made_hints["hints"] and second["init"] == str(run)
    assert second["test_one_stem"]["trees"] == 2 and sum(second["test_methods"].values()) == 2
    run2 = tmp_path / "runs2" / os.listdir(tmp_path / "runs2")[0]
    with pytest.raises(SystemExit):  # a model that reads hints cannot be measured without them
        train_seg.main(["--pack", str(pack), "--eval-only", str(run2), "--workers", "0", "--allow-cpu", "--copy-to", ""])


def test_old_dataset_comparison_runs(tmp_path):
    """The old dataset has photos but no masks: the trained model draws them, the geometry measures."""
    import eval_old_dataset
    made = [fake_tree(n, CAM, sideways=True, circles=120, size=SIZE, start=0.4 * n, step=np.radians(5),
                      lean=(0.02 + 0.004 * n, 0.01)) for n in range(4)]
    root = tmp_path / "old"
    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(1)
    records = []
    for rec, masks in made:
        for v, mask in zip(rec["Views"], masks):
            photo_with_trunk(mask, rng).save(root / v["Image"])
        rec = dict(rec, Views=[{k: x for k, x in v.items() if k not in ("TrunkMask", "fx", "fy", "cx", "cy")}
                               for v in rec["Views"]])  # like the old files: no masks (lens filled in by default)
        records.append(rec)
    (root / "Trees.json").write_text(json.dumps({"Elements": records}))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["tree_0", "tree_1"], "val": [], "test": ["tree_2", "tree_3"]}))
    run = tmp_path / "run"
    run.mkdir()
    torch.save(TrunkSegNet(pretrained=False).state_dict(), run / "best.pt")
    (run / "summary.json").write_text(json.dumps({"failure_dbh_cm": 1.0}))
    summary = eval_old_dataset.main(["--run", str(run), "--data-root", str(root), "--split", str(split),
                                     "--size", "128", "72", "--check-trees", "2", "--workers", "0", "--allow-cpu",
                                     "--pictures", str(tmp_path / "pics")])
    assert summary["old_trees"] == 2 and sum(summary["methods"].values()) == 2
    assert (run / "predictions_old_test.csv").exists() and (run / "summary_old_test.json").exists()
    assert sorted(os.listdir(tmp_path / "pics")) == ["old_test_tree_2.png", "old_test_tree_3.png"]


def test_old_model_can_be_measured_on_the_new_data(tmp_path):
    """The Sprint 2 model's format is made from a pack, and evaluate.py measures it on the same test trees."""
    import evaluate
    import old_model_on_orb
    import train
    numbers = numbers_with_every_split(3, 1, 2)
    path, _ = make_orb_tar(tmp_path, numbers)
    pack = tmp_path / "orb_test_64"
    pack_orb.main(["--tar", str(path), "--out", str(pack), "--size", "64", "36", "--workers", "0"])
    npz, split = old_model_on_orb.main(["--pack", str(pack), "--out", str(tmp_path / "processed"),
                                        "--photos", str(tmp_path / "photos")])
    d = np.load(npz)
    assert d["circles"].shape == (len(numbers), 64, 7) and d["poses"].shape == (len(numbers), 7, 7)
    test_names = json.loads(open(split).read())["test"]
    assert len(test_names) == 2 and len(os.listdir(tmp_path / "photos" / "images")) == 14

    run = tmp_path / "run_910922"
    run.mkdir()
    torch.save(train.TinyCircleModel().state_dict(), run / "best.pt")
    (run / "summary.json").write_text(json.dumps({"model": "tiny", "npz": "orb5k_v2.npz",
                                                  "test": {"dbh_mae_cm": 3.69, "trees": 531}}))
    out = run / "on_orb_test"
    evaluate.main(["--run", str(run), "--data-root", str(tmp_path / "photos"), "--npz", npz, "--split", split,
                   "--splits", "test", "--out", str(out), "--allow-cpu"])
    assert sorted(os.listdir(out)) == ["breakdown_test.json", "predictions_test.csv"]
    assert not (run / "predictions_test.csv").exists()  # the run's own first results are not touched


def test_turned_photos_give_the_same_masks_back(tmp_path):
    """Landscape trees are measured with each photo turned a quarter (sky to the left) and the mask turned back.
    With a model that only looks at each pixel (red = trunk), turning must change nothing."""
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 120, (7, 72, 128, 3)).astype(np.uint8)
    imgs[:, 30:42, 20:110, 0] = 250  # a red trunk, not centred, so a wrong turn back would show
    np.save(tmp_path / "images.npy", imgs)
    np.save(tmp_path / "masks.npy", np.zeros((7, 72, 128), np.uint8))

    class RedIsTrunk(torch.nn.Module):
        def forward(self, x):
            return (x[:, :1] - 1.0) * 20  # normalised red above about 0.7 -> trunk

    measure = train_seg.Measurer(str(tmp_path), {"full_size": [256, 144]}, [], torch.device("cpu"), 20.0)
    small, full = measure.predict(RedIsTrunk(), 0)
    small_t, full_t = measure.predict(RedIsTrunk(), 0, turn=True)
    assert small.shape == small_t.shape == (7, 72, 128) and full_t[0].shape == (144, 256)
    assert small[:, 36, 60].all() and not small[:, 5, 5].any()
    assert (small == small_t).all() and all((a == b).all() for a, b in zip(full, full_t))


def test_landscape_trees_are_measured_and_turning_is_chosen_on_val(tmp_path):
    numbers = numbers_with_every_split()
    path, _ = make_orb_tar(tmp_path, numbers, cam=mg.LANDSCAPE_CAMERA)  # upright trunks, landscape cameras
    pack = tmp_path / "pack"
    pack_orb.main(["--tar", str(path), "--out", str(pack), "--size", "128", "72", "--workers", "0"])
    summary = train_seg.main(["--pack", str(pack), "--runs", str(tmp_path / "runs"), "--epochs", "1",
                              "--batch-size", "4", "--workers", "0", "--allow-cpu", "--no-pretrained", "--copy-to", ""])
    assert isinstance(summary["turn_landscape"], bool)  # chosen on the val trees
    assert summary["test_by_camera"]["landscape"]["trees"] == 2 and not summary["test_by_camera"]["portrait"].get("trees")
    assert summary["test_orb_masks"]["mae_cm"] < 2.0  # the landscape camera reading is used for these trees


def test_turned_strips_give_the_same_masks_back(tmp_path):
    """US22 phone model: only a breast-height strip is drawn. Turning a landscape tree's strips must change nothing
    for a model that only looks at each pixel, also when the strips differ in shape (drawn one at a time)."""
    rng = np.random.default_rng(1)
    imgs = rng.integers(0, 120, (7, 72, 128, 3)).astype(np.uint8)
    imgs[:, 30:42, 20:110, 0] = 250
    np.save(tmp_path / "images.npy", imgs)
    np.save(tmp_path / "masks.npy", np.zeros((7, 72, 128), np.uint8))

    class RedIsTrunk(torch.nn.Module):
        def forward(self, x):
            return (x[:, :1] - 1.0) * 20

    measure = train_seg.Measurer(str(tmp_path), {"full_size": [256, 144]}, [], torch.device("cpu"), 20.0, strip=24)
    boxes = [(0, 72, 50, 74)] * 6 + [(20, 44, 0, 128)]  # six sideways strips and one across a tilted photo
    small, _ = measure.predict(RedIsTrunk(), 0, boxes=boxes)
    small_t, _ = measure.predict(RedIsTrunk(), 0, turn=True, boxes=boxes)
    assert (small == small_t).all()
    assert small[0, 36, 60] and not small[0, 36, 10]  # drawn inside the strip only


def test_phone_strip_and_light_model_end_to_end(tmp_path):
    """US22: train and evaluate the lighter mask model on a breast-height strip, and benchmark speed."""
    import model_size_speed
    numbers = numbers_with_every_split()
    path, _ = make_orb_tar(tmp_path, numbers)
    pack = tmp_path / "pack"
    pack_orb.main(["--tar", str(path), "--out", str(pack), "--size", "128", "72", "--workers", "0"])
    summary = train_seg.main(["--pack", str(pack), "--runs", str(tmp_path / "runs"), "--epochs", "1",
                              "--batch-size", "4", "--workers", "0", "--allow-cpu", "--no-pretrained",
                              "--arch", "light", "--strip", "32", "--copy-to", ""])
    assert summary["arch"] == "light" and summary["strip"] == 32
    assert summary["numbers"] < 3_500_000
    assert summary["test_one_stem"]["trees"] == 2
    run = tmp_path / "runs" / os.listdir(tmp_path / "runs")[0]
    again = train_seg.main(["--pack", str(pack), "--eval-only", str(run), "--workers", "0", "--allow-cpu",
                            "--copy-to", ""])
    assert again["arch"] == "light" and again["strip"] == 32

    speed_out = tmp_path / "speed.json"
    speed = model_size_speed.main(["--size", "128", "72", "--strip", "32", "--threads", "1",
                                   "--runs", "2", "--out", str(speed_out)])
    assert speed_out.exists()
    assert speed["light_mask_model"]["numbers"] < speed["trunk_mask_model"]["numbers"]
    assert speed["light_mask_strip"]["strip_width"] == 32
