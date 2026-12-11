from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from . import config
from .cnn import SmallCNN


def build(arch, pretrained=None):
    if arch == "cnn_scratch":
        return SmallCNN()
    if pretrained is None:
        pretrained = config.PRETRAINED
    if arch != "resnet18":
        raise ValueError(f"Unsupported model architecture: {arch}")
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(config.CLASSES))
    return model
