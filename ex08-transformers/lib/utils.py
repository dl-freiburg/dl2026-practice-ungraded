"""Jacobian of the loss w.r.t. the input and the data loader for the sample ImageNet images."""

import os
from typing import Tuple

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# normalization settings for ImageNet (mean and standard deviation of each color channel)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def calculate_jacobian(
        input: torch.Tensor, target: torch.Tensor, model: torch.nn.Module, criterion: torch.nn.Module
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculates the Jacobian, i.e., the gradient of the loss w.r.t. the input (for a 2d image)

    Args:
        input: The input tensor with shape (batch_size, channels, height, width)
        target: The target output tensor with shape (batch_size,)
        model: The neural network model (whose output is also returned by this function)
        criterion: The loss criterion

    Returns:
        Tuple of:
            A torch.Tensor of gradients with shape (batch_size, channels, height, width)
            A torch.Tensor of model outputs with shape (batch_size, num_classes)
    """
    # START TODO #############
    # make sure the subsequent backward pass calculate the gradients w.r.t. the input
    raise NotImplementedError
    # END TODO #############
    output = model(input)
    loss = criterion(output, target)
    loss.backward()
    # START TODO #############
    # gradient = ... (gradient w.r.t. the input, calculated in the previous step)
    raise NotImplementedError
    # END TODO #############
    return gradient, output


def create_dataloader(batch_size) -> DataLoader:
    """
    Creates the data loader for the sample ImageNet images in data/imagenet-sample-images-master.

    Args:
        batch_size: The number of images per batch

    Returns:
        The data loader, which yields normalized images with shape (batch_size, 3, height, width) and their labels
    """
    num_workers = 0  # on windows, multiple workers can lead to errors
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    transform = transforms.Compose([transforms.ToTensor(), normalize])
    vis_data = torchvision.datasets.ImageFolder(
        root=os.path.join("data", "imagenet-sample-images-master"), transform=transform
    )
    vis_loader = torch.utils.data.DataLoader(
        dataset=vis_data, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return vis_loader
