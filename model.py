import torch
import torch.nn as nn
import torchvision.models as models

class FeatureMapContrast(nn.Module):
    def __init__(self, feature_dim=512):
        super(FeatureMapContrast, self).__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.projection_head = nn.Sequential(
            nn.Linear(backbone.fc.in_features, 512),
            nn.ReLU(),
            nn.Linear(512, feature_dim)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        features = torch.flatten(features, 1)
        projections = self.projection_head(features)
        return projections


class TransformerClassifier(nn.Module):
    def __init__(self, feature_dim=512, num_classes=4):
        super(TransformerClassifier, self).__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=8,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.fc(x)
