
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader


def get_efficientnet_b0(num_outputs=1, pretrained=True):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_outputs)
    return model

import torch.nn as nn

def set_trainable_layers(model: nn.Module, mode: str = "fc"):
    """
    Sets which parts of a CNN model (ResNet, DenseNet, EfficientNet) are trainable.
    """
    assert mode in ["fc", "last_block", "all"], f"Unknown mode: {mode}"

    # Freeze everything first
    for param in model.parameters():
        param.requires_grad = False

    if mode == "fc":
        if hasattr(model, "fc"):  # ResNet
            for param in model.fc.parameters():
                param.requires_grad = True
        elif hasattr(model, "classifier"):  # DenseNet/EfficientNet
            if isinstance(model.classifier, nn.Sequential):  # EfficientNet
                for param in model.classifier[-1].parameters():
                    param.requires_grad = True
            else:  # DenseNet
                for param in model.classifier.parameters():
                    param.requires_grad = True
        print("Training only final classifier layer.")

    elif mode == "last_block":
        if hasattr(model, "layer4"):  # ResNet
            for param in model.layer4.parameters():
                param.requires_grad = True
        elif hasattr(model, "features"):  # DenseNet/EfficientNet
            for param in list(model.features.parameters())[-100:]:
                param.requires_grad = True

        if hasattr(model, "fc"):
            for param in model.fc.parameters():
                param.requires_grad = True
        elif hasattr(model, "classifier"):
            if isinstance(model.classifier, nn.Sequential):
                for param in model.classifier[-1].parameters():
                    param.requires_grad = True
            else:
                for param in model.classifier.parameters():
                    param.requires_grad = True
        print("Training last block + final classifier.")

    elif mode == "all":
        for param in model.parameters():
            param.requires_grad = True
        print("Unfreezing all layers for fine-tuning.")