"""Augmentation for the sample (DATA_CONTRACT.md, section 4).

Only changes views, view_mask and poses. Never flips, rotates or crops,
because that would break the link between the image, the pose and the circles.
"""
import torch
import torch.nn.functional as F


def augment_batch(batch, min_views=4, pose_noise=0.02, generator=None):
    g = generator
    views = batch["views"].clone()
    mask = batch["view_mask"].clone()
    poses = batch["poses"].clone()
    B, V, C, H, W = views.shape

    # 1. brightness and contrast, different for every view
    contrast = 0.8 + 0.4 * torch.rand(B, V, 1, 1, 1, generator=g)
    brightness = 0.4 * torch.rand(B, V, 1, 1, 1, generator=g) - 0.2
    mean = views.mean(dim=(2, 3, 4), keepdim=True)
    views = (views - mean) * contrast + mean + brightness

    # 2. blur about a third of the views, like a slightly out of focus photo
    blur = torch.rand(B, V, generator=g) < 0.3
    if blur.any():
        views[blur] = F.avg_pool2d(views[blur], 3, stride=1, padding=1,
                                   count_include_pad=False)

    # 3. a little pixel noise, like a phone camera sensor
    views = views + 0.05 * torch.randn(views.shape, generator=g)

    # 4. keep a random 4 to 7 of the 7 views; dropped views become all zeros
    for i in range(B):
        keep = int(torch.randint(min_views, V + 1, (1,), generator=g))
        order = torch.randperm(V, generator=g)
        mask[i, order[keep:]] = False
    views = views * mask[:, :, None, None, None]

    # 5. small extra noise on the camera position (metres) and rotation
    poses[..., :3] += pose_noise * torch.randn(B, V, 3, generator=g)
    quat = poses[..., 3:] + pose_noise * torch.randn(B, V, 4, generator=g)
    poses[..., 3:] = quat / quat.norm(dim=-1, keepdim=True)

    out = dict(batch)
    out.update(views=views, view_mask=mask, poses=poses)
    return out