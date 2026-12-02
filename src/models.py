import torch.nn as nn
from torchvision import models

from src import config

MODEL_NAMES = ["resnet50", "efficientnet_b0"]


def build_model(name, pretrained=True):
    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, config.NUM_CLASSES)
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, config.NUM_CLASSES)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model
