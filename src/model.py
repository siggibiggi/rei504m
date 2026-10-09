import torch
import torch.nn as nn
import torchvision.models as models

class TreeDBHModel(nn.Module):
    def __init__(self, num_circles=64):
        super().__init__()
        self.num_circles = num_circles
        # Predicts 7 values per circle: (cx, cy, cz, nx, ny, nz, r)
        self.out_features = 7 
        
        # Pretrained ResNet18 backbone
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone.fc = nn.Identity()
        
        # Regressor taking features from 7 views and outputting the full circle sequence
        self.regressor = nn.Linear(512 * 7, self.num_circles * self.out_features)

    def forward(self, images, view_mask):
        """
        images: (batch_size, 7, 3, H, W)
        view_mask: (batch_size, 7) boolean mask for valid views
        """
        batch_size, num_views, C, H, W = images.shape
        
        # Flatten batch and views to push through ResNet
        flat_images = images.view(-1, C, H, W)
        features = self.backbone(flat_images) 
        
        # Reshape back to (batch_size, 7, 512)
        features = features.view(batch_size, num_views, -1)
        
        # Mask out invalid views (replace features with 0)
        # Convert mask to float and add feature dimension
        features = features * view_mask.float().unsqueeze(-1)
        
        # Flatten the features from all views for the fully connected layer
        features_flat = features.view(batch_size, -1)
        
        # Predict the 64 circles
        out = self.regressor(features_flat)
        
        # Reshape to (batch_size, 64, 7)
        return out.view(batch_size, self.num_circles, self.out_features)

    def get_dbh(self, predicted_circles):
        """
        Extracts DBH from the predicted circles.
        DBH is the diameter (2*radius) of the circle closest to y = 0.
        """
        centers_y = predicted_circles[..., 1] # y-coordinates
        radii = predicted_circles[..., 6]
        
        # Find the index of the circle closest to y=0 for each tree in the batch
        idx = torch.abs(centers_y).argmin(dim=1)
        
        # Get the radius at that index
        batch_indices = torch.arange(predicted_circles.shape[0])
        breast_height_radius = radii[batch_indices, idx]
        
        # DBH = 2 * r
        return 2 * breast_height_radius


def overlap_loss(pred_circles):
    """
    Penalizes consecutive circles that do not overlap.
    pred_circles: (batch_size, K, 7) where values are (cx, cy, cz, nx, ny, nz, r)
    """
    centers = pred_circles[..., 0:3]
    radii = pred_circles[..., 6]
    
    # Distance between consecutive centers: ||C_{i+1} - C_i||
    d = torch.norm(centers[:, 1:] - centers[:, :-1], dim=-1)
    
    # Sum of radii for consecutive circles: R_{i+1} + R_i
    r_sum = radii[:, 1:] + radii[:, :-1]
    
    # The circles are disconnected if distance > sum of radii.
    # We apply a ReLU to only penalize when d > r_sum (i.e. d - r_sum > 0).
    loss = torch.relu(d - r_sum)
    
    # Return average loss over the batch and sequence
    return loss.mean()
