"""Pretrained ResNet-18 for the image classification part (exercise 1)."""

import torch.nn as nn

from torchvision import models


class ResNet(nn.Module):
    """ResNet-18 with weights pretrained on ImageNet (downloaded by torchvision on first use)."""

    def __init__(self):
        super().__init__()
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    def forward(self, x):
        return self.resnet(x)
