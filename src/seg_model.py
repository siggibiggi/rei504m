"""Trunk mask model: draws where the trunk is in one photo (the first step of the two-step method).

A ResNet18 (pretrained on ImageNet) reads the photo at 5 sizes; a small U-Net decoder joins them back
up to the photo's size and gives, for every pixel, a score for 'trunk' (a logit; sigmoid = probability).
The DBH then comes from the masks of the 7 photos by geometry (scripts/mask_geometry.py).
With in_channels=4 the model also reads a hint: where the other photos and the cameras put the trunk
(scripts/make_hints.py), so a photo where the trunk is unclear can be corrected by the others.
About 14.4 million numbers (58 MB, or 29 MB in half precision), small enough for a phone.

For faster phone inference (US22, Sprint 4):
1. arch='light' drops the heavy 1/32 stage (layer4, 8.4M weights) and uses depthwise-separable decoder
   blocks up to 1/2 size (~2.8 million numbers, 5.7 MB in half precision, ~2.8 MB in 8 bits), while still
   loading the same cached ResNet18 starting weights on JURECA.
2. strip_box / strip_bounds crop a narrow strip around breast height (1.3 m) instead of running on the
   whole photo, since the geometry only reads the trunk edges at breast height.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

ARCHS = ("resnet18", "light")


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


def light_block(c_in, c_out):
    """Fast depthwise-separable U-Net block for the phone model (US22)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, groups=c_out, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


def strip_bounds(length, strip_width, center=None):
    """(start, end) slice of width `strip_width` inside [0, length], centred on `center` (default: middle)."""
    if strip_width is None or strip_width <= 0 or strip_width >= length:
        return 0, length
    c = length // 2 if center is None else int(round(float(center)))
    start = max(0, min(length - strip_width, c - strip_width // 2))
    return start, start + strip_width


def strip_box(height, width, strip_width, center=None, sideways=None):
    """(r0, r1, c0, c1) box of a breast-height strip across the trunk.

    Orb's photos are stored turned 90 degrees (sideways=True, width >= height), so the trunk runs along the
    columns (width) and a strip at breast height spans all rows [0:height] and `strip_width` columns.
    For upright photos (sideways=False), the strip spans `strip_width` rows and all columns [0:width].
    """
    if sideways is None:
        sideways = width >= height
    if sideways:
        c0, c1 = strip_bounds(width, strip_width, center)
        return 0, height, c0, c1
    r0, r1 = strip_bounds(height, strip_width, center)
    return r0, r1, 0, width


class TrunkSegNet(nn.Module):
    def __init__(self, pretrained=True, weights_path=None, in_channels=3, arch="resnet18"):
        """in_channels=4: the photo plus a hint. arch='light': ~5x smaller, faster model for the phone (US22)."""
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"unknown arch {arch!r}; expected one of {ARCHS}")
        enc = models.resnet18(weights=None)
        if weights_path is not None:
            enc.load_state_dict(torch.load(weights_path, map_location="cpu"))
        elif pretrained:
            try:  # from TORCH_HOME (the group's torch_cache on JSC) or the internet
                enc = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            except Exception as e:  # never train silently from random weights
                raise RuntimeError("could not load the pretrained ResNet18 weights; set TORCH_HOME to the "
                                   "group's torch_cache or download them once on a login node") from e
        if in_channels != 3:  # extra input channels start at zero, so the model first works as before
            conv = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                conv.weight.zero_()
                conv.weight[:, :3] = enc.conv1.weight
            enc.conv1 = conv
        self.in_channels = in_channels
        self.arch = arch
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # 1/2 size, 64 channels
        self.pool = enc.maxpool                                   # 1/4
        self.enc1, self.enc2, self.enc3 = enc.layer1, enc.layer2, enc.layer3  # 1/4 .. 1/16
        if arch == "light":
            self.enc4 = None
            self.dec3 = light_block(256 + 128, 96)
            self.dec2 = light_block(96 + 64, 64)
            self.dec1 = light_block(64 + 64, 32)
            self.dec0 = None
            self.head = nn.Conv2d(32, 1, 1)
        else:
            self.enc4 = enc.layer4                                # 1/32, 512 channels
            self.dec4 = block(512 + 256, 256)
            self.dec3 = block(256 + 128, 128)
            self.dec2 = block(128 + 64, 64)
            self.dec1 = block(64 + 64, 64)
            self.dec0 = block(64, 32)
            self.head = nn.Conv2d(32, 1, 1)

    def load_weights(self, state):
        """Loads saved weights, also those of a model with fewer input channels (the extra ones stay at zero)."""
        key = "stem.0.weight"
        if key in state and state[key].shape[1] < self.in_channels:
            w = torch.zeros_like(self.stem[0].weight)
            w[:, :state[key].shape[1]] = state[key]
            state = {**state, key: w}
        self.load_state_dict(state)

    @staticmethod
    def up(x, like):
        return F.interpolate(x, size=like.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        """x: [B, in_channels, H, W] normalised photos (and hints) -> [B, 1, H, W] trunk logits."""
        s = self.stem(x)
        e1 = self.enc1(self.pool(s))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        if self.arch == "light":
            d = self.dec3(torch.cat([self.up(e3, e2), e2], 1))
            d = self.dec2(torch.cat([self.up(d, e1), e1], 1))
            d = self.dec1(torch.cat([self.up(d, s), s], 1))
            return F.interpolate(self.head(d), size=x.shape[-2:], mode="bilinear", align_corners=False)
        e4 = self.enc4(e3)
        d = self.dec4(torch.cat([self.up(e4, e3), e3], 1))
        d = self.dec3(torch.cat([self.up(d, e2), e2], 1))
        d = self.dec2(torch.cat([self.up(d, e1), e1], 1))
        d = self.dec1(torch.cat([self.up(d, s), s], 1))
        d = self.dec0(F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False))
        return self.head(d)
