from typing import Optional

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import DenseNet161_Weights


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_: float = 1.0):
        super(GradientReversalLayer, self).__init__()
        self.lambda_ = lambda_

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def backward(self, grad_output: torch.Tensor) -> torch.Tensor:
        return -self.lambda_ * grad_output


class DenseNetBackbone(nn.Module):
    def __init__(
        self,
        modify_first_layer: Optional[bool] = False,
        pretrained: Optional[bool] = False,
    ):
        super(DenseNetBackbone, self).__init__()

        # Load DenseNet161 backbone with pretrained weights
        if pretrained:
            self.backbone = models.densenet161(
                weights=DenseNet161_Weights.IMAGENET1K_V1
            )
        else:
            self.backbone = models.densenet161()

        self.backbone.classifier = nn.Identity()

        if modify_first_layer:
            # Modify the first layer of the backbone
            self.initial_layer = nn.Identity()  # no need for initial layer
            self.backbone.features.conv0 = nn.Conv2d(
                6, 96, kernel_size=7, stride=2, padding=3, bias=False
            )
        else:
            # Initial 1x1 convolution to reduce 6 channels to 3 channels
            self.initial_layer = nn.Conv2d(
                in_channels=6, out_channels=3, kernel_size=1, stride=1
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial_layer(x)
        x = self.backbone(x)
        return x


class DenseNetwithClassifier(nn.Module):
    def __init__(
        self, num_classes_perturbation: int, modify_first_layer: Optional[bool] = False
    ):
        super(DenseNetwithClassifier, self).__init__()

        # Load DenseNet161 backbone with pretrained weights
        # self.backbone = models.densenet161(weights=DenseNet161_Weights.IMAGENET1K_V1)
        self.backbone = models.densenet161()

        self.backbone.classifier = nn.Identity()

        if modify_first_layer:
            # Modify the first layer of the backbone
            self.initial_layer = nn.Identity()  # no need for initial layer
            self.backbone.features.conv0 = nn.Conv2d(
                6, 96, kernel_size=7, stride=2, padding=3, bias=False
            )
        else:
            # Initial 1x1 convolution to reduce 6 channels to 3 channels
            self.initial_layer = nn.Conv2d(
                in_channels=6, out_channels=3, kernel_size=1, stride=1
            )

        # Fully connected layers after GAP for feature embedding
        self.fc1 = nn.Sequential(
            nn.Linear(2208, 1024),  # First FC layer
            nn.BatchNorm1d(1024),  # Batch normalization
            nn.ReLU(inplace=True),  # ReLU activation
        )
        self.fc2 = nn.Sequential(
            nn.Linear(1024, 1024),  # Second FC layer
            nn.BatchNorm1d(1024),  # Batch normalization
            nn.ReLU(inplace=True),  # ReLU activation
        )

        # Classifier for perturbation classification (1139 classes)
        self.perturbation_classifier = nn.Linear(1024, num_classes_perturbation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Preprocess input with the initial layer
        x = self.initial_layer(x)

        # Extract feature maps using DenseNet161 backbone
        x = self.backbone(x)  # Output shape: (batch_size, 2208)

        # Step 3: Pass through the fully connected embedding layers
        x = self.fc1(x)
        x = self.fc2(x)

        # Branch 1: Perturbation classification
        perturbation_output = self.perturbation_classifier(x)

        return perturbation_output
