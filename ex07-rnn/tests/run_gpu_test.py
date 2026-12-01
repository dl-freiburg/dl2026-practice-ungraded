"""Script to test PyTorch GPU installation (NVIDIA CUDA or Apple Silicon MPS)."""
import torch
import torch.nn as nn


def main():
    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()
    gpu_available = cuda_available or mps_available
    print(f"GPU available: {gpu_available}")
    if not gpu_available:
        raise RuntimeError("No GPU detected!")
    device = torch.device("cuda" if cuda_available else "mps")

    print("Creating 2-layer MLP with PyTorch.")
    model = nn.Sequential(
        nn.Linear(100, 30),
        nn.ReLU(),
        nn.Linear(30, 10))

    print("Create some input.")
    x = torch.randn(50, 1, 1, 100)

    print(f"Move model and data to GPU ({device}).")
    model = model.to(device)
    x = x.to(device)

    print("Run the computation on the GPU.")
    output = model(x)

    print("Success!")
    print(f"Input shape: {x.shape}")
    print(f"Model: {model}")
    print(f"Output shape: {output.shape}")


if __name__ == '__main__':
    main()
