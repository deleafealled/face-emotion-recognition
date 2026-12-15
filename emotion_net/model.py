import timm
import torch.nn as nn


def create_emotion_model(num_classes: int = 7, pretrained: bool = True) -> nn.Module:
    return timm.create_model("resnet18", pretrained=pretrained, num_classes=num_classes)
