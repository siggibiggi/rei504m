import os
import sys

# Ensure src is in python search path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from data.dummy import make_dummy_batch, K
from model import TreeDBHModel, compute_loss, overlap_loss


def test_model_output_shape():
    """Verifies that the model outputs tensor of shape [batch_size, 64, 7]."""
    batch = make_dummy_batch(batch_size=2, seed=42)
    model = TreeDBHModel(pretrained=False)
    
    out = model(batch["views"], batch["view_mask"])
    
    assert out.shape == (2, K, 7)
    assert out.dtype == torch.float32


def test_model_handles_blanked_views():
    """Verifies that forward pass works when views are blanked out by view_mask."""
    batch = make_dummy_batch(batch_size=3, seed=42)
    model = TreeDBHModel(pretrained=False)
    
    # Simulate augmentation by dropping views (setting views to False)
    view_mask = batch["view_mask"].clone()
    view_mask[0, [1, 2]] = False
    view_mask[1, [0, 3, 5]] = False
    
    out = model(batch["views"], view_mask)
    
    assert out.shape == (3, K, 7)
    assert not torch.isnan(out).any(), "Output contains NaN values"
    assert not torch.isinf(out).any(), "Output contains Inf values"


def test_dbh_matches_ground_truth():
    """Verifies DBH extraction logic against dummy dataset ground truth."""
    batch = make_dummy_batch(batch_size=4, seed=42)
    extracted_dbh = TreeDBHModel.get_dbh(batch["circles"])
    
    assert extracted_dbh.shape == (4,)
    assert torch.allclose(extracted_dbh, batch["dbh"], atol=1e-5)


def test_overlap_loss_on_ground_truth():
    """Verifies that ground truth tree circles receive zero penalty under overlap loss."""
    batch = make_dummy_batch(batch_size=4, seed=42)
    loss = overlap_loss(batch["circles"])
    
    # Ground truth slices do not drift apart laterally, so penalty should be 0.0
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


def test_loss_computation_and_backward():
    """Verifies that compute_loss produces valid gradients and metric details."""
    batch = make_dummy_batch(batch_size=2, seed=42)
    model = TreeDBHModel(pretrained=False)
    
    pred_circles = model(batch["views"], batch["view_mask"])
    loss, details = compute_loss(pred_circles, batch, return_details=True)
    
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0, "Loss must be scalar"
    assert loss.item() > 0.0
    
    # Verify backward pass populates gradients
    loss.backward()
    assert model.regressor.weight.grad is not None
    assert not torch.isnan(model.regressor.weight.grad).any()
    
    # Verify reported metric keys
    assert "loss_circle" in details
    assert "loss_dbh" in details
    assert "loss_overlap" in details
    assert "total_loss" in details


def test_radius_never_below_zero():
    """Verifies that predicted trunk radii and derived DBH are never negative."""
    from metrics import dbh_from_circles
    batch = make_dummy_batch(batch_size=3, seed=42)
    model = TreeDBHModel(pretrained=False)
    with torch.no_grad():
        model.regressor.bias.fill_(-10.0)
        out = model(batch["views"], batch["view_mask"])
    assert (out[..., 6] >= 0.0).all()
    assert (TreeDBHModel.get_dbh(out) >= 0.0).all()

    raw = batch["circles"].clone()
    raw[..., 6] = -0.25
    assert (TreeDBHModel.get_dbh(raw) == 0.0).all()
    assert (dbh_from_circles(raw) == 0.0).all()
