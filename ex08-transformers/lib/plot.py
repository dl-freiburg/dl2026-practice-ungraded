"""Plots of the implicit attention of the ResNet, of adversarial examples and of the explicit attention of the
counting model."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn
import torch
import torch.nn as nn
import torchvision
from lib.counting import CountingModel
from lib.dataset import CountingDataset
from lib.utils import create_dataloader, calculate_jacobian, IMAGENET_MEAN, IMAGENET_STD

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Running on device: {device}")

with open(os.path.join("data", "class_names.json")) as json_file:
    class_names = json.load(json_file)


def get_subtitle(prediction) -> str:
    """
    Given the prediction tensor, calculates probabilities for each class and forms a string which lists
    the 3 classes which are classified as most likely by the neural network
    :param prediction: A tensor of shape (1, 1000)
    :return: The string to be used as subtitle in figures
    """
    p = torch.softmax(prediction, dim=-1)
    p_values, indices = torch.topk(p, 3)
    subtitle = "Predicted classes: \n"
    for probability, index in zip(
            p_values.detach().cpu().numpy()[0], indices.detach().cpu().numpy()[0]
    ):
        subtitle += f"{class_names[str(index)]}, p={probability:.2f} \n"
    return subtitle


def to_displayable_image(images: torch.Tensor) -> np.ndarray:
    """
    Undoes the ImageNet normalization of the data loader, so that an image can be shown with matplotlib.

    Args:
        images: Normalized images with shape (1, 3, height, width), on any device

    Returns:
        A numpy array with shape (height, width, 3) and values between 0 and 1
    """
    img = torchvision.utils.make_grid(images.detach().cpu())
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (img * std + mean).clamp(0, 1)
    return np.transpose(img.numpy(), (1, 2, 0))


def show_attention_on_input_image(net) -> None:
    """
    Plots four sample images next to the normalized gradient of the loss w.r.t. the input (the implicit attention
    of the network) and saves the figures to the results folder.

    Args:
        net: The pretrained network
    """
    net = net.to(device)
    criterion = nn.CrossEntropyLoss()
    dataloader = create_dataloader(1)
    net.eval()  # we fix the batch-statistics to get better results

    for i, (data, target) in enumerate(dataloader):
        if i in [
            13,
            217,
            331,
            366,
        ]:  # these are the samples we use for demonstration purposes,
            # feel free to experiment with others
            data, target = data.to(device), target.to(device)
            gradient, output = calculate_jacobian(data, target, net, criterion)

            # calculate the L2-norm of the gradient w.r.t. input along the channel axis and then
            # normalize by linearly rescaling values between 0 and 1
            # the normalized gradient will have shape (Height, Width) and values ranging from 0 (min) to 1 (max)
            # (if you run on a GPU, move the gradient to the CPU before converting it to a numpy array)
            # START TODO #############
            raise NotImplementedError
            # END TODO #############

            fig, ax = plt.subplots(1, 2)
            title = get_subtitle(output)
            fig.suptitle(f"Classification of a/an {class_names[str(i)]}\n" + title)
            ax[0].imshow(to_displayable_image(data))
            ax[0].set_title("original image")
            grad = ax[1].imshow(normalized_gradient)
            ax[1].set_title("normalized gradients")
            plt.colorbar(grad, ax=ax[1], shrink=0.5)
            plt.tight_layout()
            save_folder = "results"
            save_path = os.path.join(save_folder, f"res18_img_and_grad{i:04d}.jpg")
            os.makedirs(save_folder, exist_ok=True)
            plt.savefig(save_path)
            plt.show()


def show_adversarial_example(net) -> None:
    """
    Plots three sample images next to an adversarial example created from each of them and saves the figures to
    the results folder.

    Args:
        net: The pretrained network
    """
    net = net.to(device)
    criterion = nn.CrossEntropyLoss()
    dataloader = create_dataloader(1)
    net.eval()  # we fix the batch-statistics to get better results

    for i, (data, target) in enumerate(dataloader):
        if i in [
            2,
            30,
            145,
        ]:  # these are the samples we use for demonstration purposes,
            # feel free to experiment with others
            try:
                orig_data, target = data.to(device), target.to(device)
                gradient, output = calculate_jacobian(orig_data, target, net, criterion)
                # START TODO #############
                # augment the original data by adding the gradient w.r.t. the input to get an adversarial example
                # scale the gradient upwards to increase its contribution
                # (adding a scaled version of the sign of the gradient, as in the Regularization lecture, is also fine)
                raise NotImplementedError
                # END TODO #############
                orig_title = get_subtitle(output)
                adv_output = net(adversarial_example)
                adv_title = get_subtitle(adv_output)
                fig, ax = plt.subplots(1, 2)
                fig.suptitle(f"Original class: {class_names[str(i)]}")
                ax[0].imshow(to_displayable_image(orig_data))
                ax[0].set_title("Original image \n " + orig_title)
                ax[1].imshow(to_displayable_image(adversarial_example))
                ax[1].set_title("Adversarial example \n " + adv_title)
                plt.tight_layout()
                save_folder = "results"
                save_path = os.path.join(
                    save_folder, f"adversarial18_img_and_grad{i:04d}.jpg"
                )
                os.makedirs(save_folder, exist_ok=True)
                plt.savefig(save_path)
                plt.show()
            except RuntimeError as error:
                print(
                    f"runtime error: {error}\n"
                    "pytorch keeps track of which tensors require gradients and will "
                    "need much more computing power if you input tensors into a neural network that already have "
                    "gradient information"
                )


def plot_attention():
    """
    Plots the attention weights of the trained counting model (results/model.pth) for one test sequence as a
    heatmap and saves the figure to the results folder.
    """
    # Setup
    torch.manual_seed(0)
    np.random.seed(0)
    sequence_length = 10
    vocab_size = 3
    hidden = 8
    # Instantiate a Counting Model
    model = CountingModel(vocab_size, sequence_length, hidden)
    # Get a testing example
    x, y = CountingDataset(vocab_size, sequence_length, 1)[:]
    # Load model parameters and predict
    model.load_state_dict(torch.load(os.path.join("results", "model.pth")))
    model.eval()
    predictions, attention = model(x)
    predictions = predictions.detach().numpy()
    predictions = predictions.argmax(axis=2)
    # Output of attention with shape (1, vocab_size, sequence_length)
    attention = attention.detach().numpy()
    np.set_printoptions(precision=3)

    print(f"Input: {x.argmax(axis=2)}\n")
    print(f"Prediction: {predictions}\n")

    for i, output_step in enumerate(attention[0]):
        steps = np.where(output_step == np.max(output_step))[0]
        print(f"Output step {i} attended mainly to Input steps: {steps}")
        print(f"Attention: {output_step}\n")

    fig, ax = plt.subplots()
    plot_kwargs = {
        "xticklabels": np.arange(sequence_length),
        "yticklabels": ["Output-0", "Output-1", "Output-2"],
        "cmap": "plasma",
        "cbar": True,
        "cbar_kws": {"orientation": "horizontal"},
    }

    # Plot attention heatmap
    # START TODO #############
    # Hint: the requested plot can be generated using seaborn's heatmap method
    raise NotImplementedError
    # END TODO #############

    ax.set_aspect("equal")
    for tick in ax.get_yticklabels():
        tick.set_rotation(0)
    save_folder = "results"
    os.makedirs(save_folder, exist_ok=True)
    plt.savefig(os.path.join(save_folder, "counting_attention.png"))
    plt.show()
