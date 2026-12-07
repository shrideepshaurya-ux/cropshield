"""Backbone model builders for ResNet18 and MobileNetV3-small with feature access."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


SUPPORTED_BACKBONES = ("resnet18", "mobilenet_v3_small")


class PlantDiseaseClassifier(nn.Module):
    """Wrapper exposing both penultimate feature embeddings and classification logits."""

    def __init__(self, backbone_name: str, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes

        if backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.features = net
            self.classifier = nn.Sequential(
                nn.Dropout(p=0.2),
                nn.Linear(feat_dim, num_classes),
            )
            self.feature_dim = feat_dim
        elif backbone_name == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            net = models.mobilenet_v3_small(weights=weights)
            in_dim = net.classifier[0].in_features
            hidden_dim = net.classifier[0].out_features
            self.features = nn.Sequential(
                net.features,
                net.avgpool,
                nn.Flatten(1),
            )
            self.classifier = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.Hardswish(inplace=True),
                nn.Dropout(p=0.2, inplace=True),
                nn.Linear(hidden_dim, num_classes),
            )
            self.feature_dim = in_dim
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. Expected one of {SUPPORTED_BACKBONES}."
            )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.classifier(feats)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze feature extractor layers for two-stage fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = trainable
        for param in self.classifier.parameters():
            param.requires_grad = True
