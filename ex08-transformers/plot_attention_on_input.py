"""Script to plot the implicit attention of the pretrained ResNet on sample images (exercise 1.2)."""

from lib.resnet import ResNet
from lib.plot import show_attention_on_input_image


if __name__ == "__main__":
    show_attention_on_input_image(ResNet())
