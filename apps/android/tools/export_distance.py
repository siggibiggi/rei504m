"""Exports the two models of the one-photo distance estimate to ONNX for the phone app, and checks them.

  trunk_full.onnx     the trunk mask model on the whole photo (TrunkSegNet resnet18, run seg_15825247_seed0)
  trunk_distance.onnx the distance model (DistNet, run dist_15824994_seed0): photo + trunk mask -> log distance (m)

Both read the photo as the camera stores it (sideways for an upright phone), scaled to the synthetic lens fx = 320,
ImageNet mean/std, at 448 x 336 (the trained cut); a phone photo smaller than that is padded with 0 (mean colour).
trunk_full.onnx takes any size; trunk_distance.onnx only 448 x 336.
Checks: ONNX Runtime gives the same output as PyTorch, and a rough padding check on Orb's old sample photos
(Orb_small_dataset_2026, never used for training; taken as 90 degrees wide, not read from their lens): the distance
with a 418 x 313 photo padded to 448 x 336 against the full 448 x 336 cut.
Usage: python apps/android/tools/export_distance.py <folder with seg_15825247_seed0 and dist_15824994_seed0> <out>
"""
import glob
import os
import sys

import numpy as np
import onnxruntime as ort
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from seg_model import TrunkSegNet  # noqa: E402
from train_distance import DistNet, MEAN, STD  # noqa: E402

SAMPLES = os.path.join(os.path.expanduser("~"), "Documents", "School", "Semester 1",
                       "REI504M - Cloud Computing & Big Data", "Project", "Working", "Orb dataset",
                       "Orb_small_dataset_2026", "images")


def pool_matrix(n_in, n_out):
    """adaptive_avg_pool's averaging along one axis as a matrix (bin i: floor(i n/m) to ceil((i+1) n/m))."""
    m = torch.zeros(n_out, n_in)
    for i in range(n_out):
        a, b = (i * n_in) // n_out, -(-((i + 1) * n_in) // n_out)
        m[i, a:b] = 1.0 / (b - a)
    return m


class DistForExport(torch.nn.Module):
    """DistNet.forward for one fixed input size, with the mask pooling written as two matrix products (ONNX cannot
    export adaptive pooling whose output size does not divide the input size). Same numbers as DistNet."""

    def __init__(self, net, h, w):
        super().__init__()
        self.net = net
        with torch.no_grad():
            fh, fw = net.enc4(net.enc3(net.enc2(net.enc1(net.pool(net.stem(torch.zeros(1, 4, h, w))))))).shape[-2:]
        self.register_buffer("ph", pool_matrix(h, fh))
        self.register_buffer("pw", pool_matrix(w, fw))

    def forward(self, x):
        n = self.net
        f = n.enc4(n.enc3(n.enc2(n.enc1(n.pool(n.stem(x))))))
        m = self.ph @ x[:, 3:4] @ self.pw.t()
        whole = f.mean((2, 3))
        trunk = (f * m).sum((2, 3)) / (m.sum((2, 3)) + 1e-3)
        return n.head(torch.cat([whole, trunk], 1))[:, 0]


def load(model, path):
    state = torch.load(path, map_location="cpu")
    state = state.get("model", state) if isinstance(state, dict) else state
    model.load_state_dict(state)
    return model.eval()


def export(model, x, path, names, dynamic=True):
    torch.onnx.export(model, x, path, input_names=[names[0]], output_names=[names[1]], opset_version=17,
                      dynamo=False, dynamic_axes={names[0]: {2: "h", 3: "w"}} if dynamic else None)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    out = sess.run(None, {names[0]: x.numpy()})[0]
    print(f"{os.path.basename(path)}: {os.path.getsize(path) / 1e6:.1f} MB, max diff vs PyTorch "
          f"{np.abs(out - ref).max():.2e}")
    return sess


def main(runs, out):
    os.makedirs(out, exist_ok=True)
    seg = load(TrunkSegNet(pretrained=False, in_channels=3), os.path.join(runs, "seg_15825247_seed0", "best.pt"))
    dist = load(DistNet(), os.path.join(runs, "dist_15824994_seed0", "best.pt"))
    torch.manual_seed(0)
    seg_s = export(seg, torch.randn(1, 3, 336, 448), os.path.join(out, "trunk_full.onnx"), ("photo", "logits"))
    # fixed size: its pooling over the trunk cannot be exported for any size. The app always gives 448 x 336 (the
    # trained cut); a phone photo smaller than that at fx 320 is padded with the mean colour (0 after normalising)
    with torch.no_grad():  # the rewritten pooling gives the same numbers as DistNet
        t = torch.randn(1, 4, 336, 448); t[:, 3] = (t[:, 3] > 0).float()
        print(f"export wrapper vs DistNet: {abs(float(DistForExport(dist, 336, 448)(t) - dist(t))):.2e}")
    dist_s = export(DistForExport(dist, 336, 448).eval(), torch.randn(1, 4, 336, 448), os.path.join(out, "trunk_distance.onnx"), ("photo_mask", "log_dist"),
                    dynamic=False)

    # the app's cut against the trained cut, on photos neither model saw
    import cv2
    files = sorted(f for f in glob.glob(os.path.join(SAMPLES, "*.png")) if "Depth" not in f)[:60]
    ratios = []
    for f in files:
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        if w < h:
            img = np.ascontiguousarray(np.rot90(img, -1)); h, w = w, h
        img = cv2.resize(img, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA)  # fx 320 if 90 deg wide
        x = ((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        logits = seg_s.run(None, {"photo": x.astype(np.float32)})[0][0, 0]
        mask = (logits > 0).astype(np.float32)
        if mask.mean() < 0.01:
            continue

        if img.shape[0] < 336:
            continue
        t, l = (img.shape[0] - 336) // 2, (img.shape[1] - 448) // 2
        xx = np.concatenate([x[:, :, t:t + 336, l:l + 448], mask[None, None, t:t + 336, l:l + 448]], 1).astype(np.float32)
        with torch.no_grad():  # the trained cut, through PyTorch
            full = float(torch.exp(dist(torch.from_numpy(xx)))[0])
        # what a phone with fx about 490 at 640 x 480 gives: 418 x 313 at fx 320, the border padded (0 = mean colour)
        pad = xx.copy()
        h, w = 313, 418
        tt, ll = (336 - h) // 2, (448 - w) // 2
        keep = np.zeros((336, 448), bool); keep[tt:tt + h, ll:ll + w] = True
        pad[:, :, ~keep] = 0
        ratios.append(float(np.exp(dist_s.run(None, {"photo_mask": pad})[0][0])) / full)
    if ratios:
        r = np.array(ratios)
        print(f"padded 418x313 vs trained cut 448x336 on {len(r)} sample photos: distance ratio median "
              f"{np.median(r):.3f}, 10% {np.percentile(r, 10):.3f}, 90% {np.percentile(r, 90):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
