import torch
import torch.nn as nn
import torchvision.models as models

class TreeDBHModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone.fc = nn.Identity()
        self.regressor = nn.Linear(512 * 7, 1)

    def forward(self, images, view_mask):
        batch_size = images.shape[0]
        
        flat_images = images.view(-1, 3, images.shape[3], images.shape[4])
        features = self.backbone(flat_images) 
        
        features = features.view(batch_size, 7, -1)
        features = features * view_mask.unsqueeze(-1)
        
        features_flat = features.view(batch_size, -1)
        return self.regressor(features_flat)
