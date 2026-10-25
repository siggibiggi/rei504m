"""Trunk mask model: draws where the trunk is in one photo (the first step of the two-step method).

A ResNet18 (pretrained on ImageNet) reads the photo at 5 sizes; a small U-Net decoder joins them back
up to the photo's size and gives, for every pixel, a score for 'trunk' (a logit; sigmoid = probability).
The DBH then comes from the masks of the 7 photos by geometry (scripts/mask_geometry.py).
About 14.4 million numbers (58 MB, or 29 MB in half precision), small enough for a phone.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class TrunkSegNet(nn.Module):
    def __init__(self, pretrained=True, weights_path=None):
        super().__init__()
        enc = models.resnet18(weights=None)
        if weights_path is not None:
            enc.load_state_dict(torch.load(weights_path, map_location="cpu"))
        elif pretrained:
            try:  # from TORCH_HOME (the group's torch_cache on JSC) or the internet
                enc = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            except Exception as e:  # never train silently from random weights
                raise RuntimeError("could not load the pretrained ResNet18 weights; set TORCH_HOME to the "
                                   "group's torch_cache or download them once on a login node") from e
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # 1/2 size, 64 channels
        self.pool = enc.maxpool                                   # 1/4
        self.enc1, self.enc2, self.enc3, self.enc4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4  # 1/4 .. 1/32
        self.dec4 = block(512 + 256, 256)
        self.dec3 = block(256 + 128, 128)
        self.dec2 = block(128 + 64, 64)
        self.dec1 = block(64 + 64, 64)
        self.dec0 = block(64, 32)
        self.head = nn.Conv2d(32, 1, 1)

    @staticmethod
    def up(x, like):
        return F.interpolate(x, size=like.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        """x: [B, 3, H, W] normalised photos -> [B, 1, H, W] trunk logits."""
        s = self.stem(x)
        e1 = self.enc1(self.pool(s))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d = self.dec4(torch.cat([self.up(e4, e3), e3], 1))
        d = self.dec3(torch.cat([self.up(d, e2), e2], 1))
        d = self.dec2(torch.cat([self.up(d, e1), e1], 1))
        d = self.dec1(torch.cat([self.up(d, s), s], 1))
        d = self.dec0(F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False))
        return self.head(d)
