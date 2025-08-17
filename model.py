"""
modular multimodal network.

Default is a small CNN encoder + numeric MLP + fusion MLP.
Swap SimpleCNNEncoder with a pretrained backbone easily.
"""

import torch
import torch.nn as nn


class SimpleCNNEncoder(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # /2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # /4
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x


class NumericMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 64):
        super().__init__()
        self.in_dim = int(in_dim)
        if self.in_dim <= 0:
            self.net = None
            self.out_dim = 0
        else:
            h = max(32, self.in_dim * 2)
            self.net = nn.Sequential(
                nn.Linear(self.in_dim, h),
                nn.ReLU(inplace=True),
                nn.Linear(h, out_dim),
                nn.ReLU(inplace=True),
            )
            self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.net is None:
            return x.new_zeros((x.size(0), 0))
        return self.net(x)


class FusionClassifier(nn.Module):
    def __init__(self, image_dim: int, numeric_dim: int, hidden_dim: int = 128, num_classes: int = 2):
        super().__init__()
        fusion_dim = image_dim + numeric_dim
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, img_feat: torch.Tensor, num_feat: torch.Tensor) -> torch.Tensor:
        if num_feat.size(1) > 0:
            x = torch.cat([img_feat, num_feat], dim=1)
        else:
            x = img_feat
        return self.classifier(x)


def build_multimodal_model(num_numeric_features: int, num_classes: int, image_feat_dim: int = 128, numeric_feat_dim: int = 64):
    img_enc = SimpleCNNEncoder(out_dim=image_feat_dim)
    num_enc = NumericMLP(in_dim=num_numeric_features, out_dim=numeric_feat_dim)
    fusion = FusionClassifier(image_dim=image_feat_dim, numeric_dim=num_enc.out_dim, num_classes=num_classes)
    class Model(nn.Module):
        def __init__(self, img_enc, num_enc, fusion):
            super().__init__()
            self.img_enc = img_enc
            self.num_enc = num_enc
            self.fusion = fusion

        def forward(self, image: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
            img_feat = self.img_enc(image)
            num_feat = self.num_enc(numeric)
            logits = self.fusion(img_feat, num_feat)
            return logits

    return Model(img_enc, num_enc, fusion)
