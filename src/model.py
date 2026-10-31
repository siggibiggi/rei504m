import torch
import torch.nn as nn
import torchvision.models as models


class TreeDBHModel(nn.Module):
    """
    Multi-view neural network predicting tree trunk circle slices from 7 images.
    
    Architecture:
    - Pretrained ResNet18 backbone extracts 512-dimensional features per view.
    - Features from masked/dropped views are zeroed out using view_mask.
    - Concatenated features (512 * 7 = 3584) are fed to a linear regressor.
    - Output is reshaped to [batch_size, num_circles, 7] representing
      (cx, cy, cz, nx, ny, nz, radius) for each of the 64 trunk circles.
    """
    def __init__(self, num_circles=64, pretrained=True, weights_path=None):
        super().__init__()
        self.num_circles = num_circles
        # Each circle slice has 7 parameters: centre (3), normal (3), radius (1)
        self.out_features = 7
        
        # Load backbone
        # On offline compute nodes (e.g., JURECA without external internet access),
        # weights can be loaded from a pre-downloaded file, retrieved from the torch
        # cache if already present, or initialized without pretrained weights.
        if weights_path is not None:
            self.backbone = models.resnet18(weights=None)
            state_dict = torch.load(weights_path, map_location="cpu")
            self.backbone.load_state_dict(state_dict)
        elif pretrained:
            try:
                self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            except Exception:
                # Fallback to uninitialized weights if offline and not cached
                self.backbone = models.resnet18(weights=None)
        else:
            self.backbone = models.resnet18(weights=None)
            
        # Remove the classification head, keeping the 512-d pooled feature representation
        self.backbone.fc = nn.Identity()
        
        # Linear layer mapping features from all 7 views to circle parameters
        self.regressor = nn.Linear(512 * 7, self.num_circles * self.out_features)

    def forward(self, images, view_mask):
        """
        Forward pass.
        
        Args:
            images: Tensor of shape [batch_size, 7, 3, H, W]
            view_mask: Boolean tensor of shape [batch_size, 7] indicating valid views
            
        Returns:
            Tensor of shape [batch_size, num_circles, 7]
        """
        batch_size, num_views, channels, height, width = images.shape
        
        # Flatten batch and views into a single batch dimension for ResNet
        flat_images = images.view(-1, channels, height, width)
        features = self.backbone(flat_images)
        
        # Reshape back to [batch_size, 7, 512]
        features = features.view(batch_size, num_views, -1)
        
        # Apply the view mask: zero out features for views dropped by augmentation
        features = features * view_mask.float().unsqueeze(-1)
        
        # Flatten across all views into [batch_size, 512 * 7]
        features_flat = features.view(batch_size, -1)
        
        # Regress circle parameters
        out = self.regressor(features_flat)
        
        # Reshape output into [batch_size, num_circles, 7]
        out = out.view(batch_size, self.num_circles, self.out_features)
        
        # Physical constraint: trunk radius (index 6) can never be negative
        return torch.cat([out[..., :6], out[..., 6:].clamp(min=0.0)], dim=-1)

    @staticmethod
    def get_dbh(predicted_circles):
        """
        Calculates Diameter at Breast Height (DBH) from predicted circles.
        
        According to the data specification, the origin is set at breast height (y = 0).
        DBH is diameter (2 * radius) of the circle whose center is closest to y = 0.
        
        Args:
            predicted_circles: Tensor of shape [batch_size, num_circles, 7]
            
        Returns:
            Tensor of shape [batch_size] containing DBH in metres.
        """
        centers_y = predicted_circles[..., 1]
        radii = predicted_circles[..., 6].clamp(min=0.0)
        
        # Index of circle closest to breast height (y = 0)
        closest_idx = torch.abs(centers_y).argmin(dim=1)
        
        # Gather radii using device-consistent batch index
        batch_idx = torch.arange(predicted_circles.shape[0], device=predicted_circles.device)
        breast_height_radius = radii[batch_idx, closest_idx]
        
        return 2.0 * breast_height_radius


def overlap_loss(pred_circles):
    """
    Penalizes adjacent circles that are disconnected horizontally.
    
    Tree trunk cross-sections are stacked along the vertical (Y) axis. In real trees,
    adjacent slices are separated in height (delta Y ~ 20 cm) but their horizontal
    projections (X-Z plane) overlap. This loss checks that the lateral distance between
    consecutive slice centers does not exceed the sum of their radii, preventing the
    trunk from breaking into disconnected segments.
    
    Args:
        pred_circles: Tensor of shape [batch_size, K, 7]
        
    Returns:
        Scalar tensor with average lateral disconnection penalty.
    """
    # Extract horizontal center coordinates (X and Z) and radii
    centers_xz = pred_circles[..., [0, 2]]
    radii = pred_circles[..., 6]
    
    # Lateral distance between consecutive slice centers: sqrt(dx^2 + dz^2)
    d_lateral = torch.norm(centers_xz[:, 1:] - centers_xz[:, :-1], dim=-1)
    
    # Combined radius of adjacent circles
    r_sum = radii[:, 1:] + radii[:, :-1]
    
    # Penalty applies only when lateral separation exceeds the sum of radii
    penalty = torch.relu(d_lateral - r_sum)
    
    return penalty.mean()


def compute_loss(pred_circles, batch, w_circle=1.0, w_dbh=1.0, w_overlap=0.01, return_details=False):
    """
    Computes multi-task training loss comparing predictions to ground truth.
    
    Components:
    1. Circle loss: Mean Squared Error against ground-truth circles (centre, normal, radius).
    2. DBH loss: Mean Squared Error between derived DBH and target DBH.
    3. Overlap loss: Small regularizer preventing lateral disconnections between adjacent slices.
    
    Args:
        pred_circles: Tensor of shape [batch_size, K, 7]
        batch: Dictionary containing 'circles' [batch_size, K, 7] and 'dbh' [batch_size]
        w_circle: Weight for circle reconstruction loss (default: 1.0)
        w_dbh: Weight for DBH loss (default: 1.0)
        w_overlap: Weight for overlap regularizer (default: 0.01)
        return_details: If True, returns a tuple (total_loss, metrics_dict)
        
    Returns:
        total_loss (or tuple of total_loss and metrics dict if return_details=True)
    """
    target_circles = batch["circles"].to(pred_circles.device)
    target_dbh = batch["dbh"].to(pred_circles.device)
    
    # 1. Circle reconstruction loss
    loss_circle = nn.functional.mse_loss(pred_circles, target_circles)
    
    # 2. DBH regression loss
    pred_dbh = TreeDBHModel.get_dbh(pred_circles)
    loss_dbh = nn.functional.mse_loss(pred_dbh, target_dbh)
    
    # 3. Overlap regularizer
    loss_overlap = overlap_loss(pred_circles)
    
    total_loss = w_circle * loss_circle + w_dbh * loss_dbh + w_overlap * loss_overlap
    
    if return_details:
        metrics = {
            "loss_circle": loss_circle.item(),
            "loss_dbh": loss_dbh.item(),
            "loss_overlap": loss_overlap.item(),
            "total_loss": total_loss.item(),
        }
        return total_loss, metrics
    
    return total_loss
