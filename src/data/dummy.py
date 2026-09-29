"""Dummy batches in the exact format of DATA_CONTRACT.md, section 4.

Lets the model and the loss be built before the real data exists.
"""
import torch

K = 64           # circles per tree (contract section 2, PROPOSED)
V = 7            # views per tree
H, W = 360, 640  # image size given to the model


def make_dummy_batch(batch_size=2, seed=None):
    g = torch.Generator()
    if seed is not None:
        g.manual_seed(seed)

    # 7 fake photos per tree, and all 7 views marked as real
    views = torch.randn(batch_size, V, 3, H, W, generator=g)
    view_mask = torch.ones(batch_size, V, dtype=torch.bool)

    # camera position in metres + a rotation quaternion (w, x, y, z) of length 1
    position = torch.randn(batch_size, V, 3, generator=g) * 2.0
    quat = torch.randn(batch_size, V, 4, generator=g)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    poses = torch.cat([position, quat], dim=-1)

    # K circles from the ground (-1.3 m) upwards, trunk pointing straight up
    heights = torch.linspace(-1.3, 8.0, K).expand(batch_size, K)
    centre = torch.zeros(batch_size, K, 3)
    centre[..., 1] = heights
    normal = torch.zeros(batch_size, K, 3)
    normal[..., 1] = 1.0
    base = 0.05 + 0.25 * torch.rand(batch_size, 1, generator=g)  # 5 to 30 cm
    radius = base * torch.linspace(1.0, 0.3, K)  # trunk gets thinner towards the top
    circles = torch.cat([centre, normal, radius.unsqueeze(-1)], dim=-1)

    # DBH = diameter of the circle closest to breast height (y = 0)
    idx = heights[0].abs().argmin()
    dbh = 2 * radius[:, idx]

    tree_id = [f"dummy_{i}" for i in range(batch_size)]
    return {"views": views, "view_mask": view_mask, "poses": poses,
            "circles": circles, "dbh": dbh, "tree_id": tree_id}