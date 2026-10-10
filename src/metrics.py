"""How good is a prediction? (DATA_CONTRACT.md, section 5)

All inputs are in metres, all results are in centimetres, so they read like
the numbers Orb cares about.
"""
import torch


def dbh_from_circles(circles):
    """DBH = diameter of the circle closest to breast height (y = 0). circles: [B, K, 7] -> [B]"""
    idx = circles[..., 1].abs().argmin(dim=1)
    return 2 * circles[torch.arange(circles.shape[0]), idx, 6]


def batch_errors(pred_circles, batch):
    """Errors per tree, in cm, for one batch."""
    true = batch["circles"]
    return {
        "dbh_error_cm": 100 * (dbh_from_circles(pred_circles) - batch["dbh"]).abs(),
        "radius_error_cm": 100 * (pred_circles[..., 6] - true[..., 6]).abs().mean(dim=1),
        "centre_error_cm": 100 * (pred_circles[..., :3] - true[..., :3]).norm(dim=-1).mean(dim=1),
    }


def summarise(errors):
    """Turns the per-tree errors of a whole split into the numbers for the report."""
    dbh = torch.cat(errors["dbh_error_cm"])
    return {
        "trees": len(dbh),
        "dbh_mae_cm": dbh.mean().item(),
        "dbh_rmse_cm": dbh.pow(2).mean().sqrt().item(),
        "dbh_within_3cm_pct": 100 * (dbh <= 3).float().mean().item(),  # Orb: about 3 cm is as good as today
        "radius_mae_cm": torch.cat(errors["radius_error_cm"]).mean().item(),
        "centre_error_cm": torch.cat(errors["centre_error_cm"]).mean().item(),
    }
