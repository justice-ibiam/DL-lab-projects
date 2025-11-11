
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader


def get_resnet50_model(cfg):
    """Return a ResNet50 model with optional dropout before the final layer."""
    dropout_rate = getattr(cfg.model, "dropout_rate", 0.0)  # default 0 if not set
    pretrained = getattr(cfg.model, "pretrained", True)
    num_outputs = getattr(cfg.model, "num_outputs", 1)

    model = models.resnet50(
        weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    )
    in_features = model.fc.in_features

    if dropout_rate > 0:
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_outputs)
        )
    else:
        model.fc = nn.Linear(in_features, num_outputs)

    return model

import torch.nn as nn

def set_trainable_layers(model: nn.Module, mode: str = "fc"):
    """
    Sets which parts of a ResNet model are trainable.

    Args:
        model (nn.Module): The full ResNet model (from torchvision.models.resnet50).
        mode (str): One of ["fc", "last_block", "all"]
            - "fc": Freeze backbone, train only final fully connected layer.
            - "last_block": Unfreeze only the last residual block (layer4) + fc.
            - "all": Unfreeze entire model (full fine-tuning).
    """

    # Sanity check
    assert mode in ["fc", "last_block", "all"], f"Unknown mode: {mode}"

    if mode == "fc":
        # Freeze everything
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze only the final fully-connected (regression) layer
        for param in model.fc.parameters():
            param.requires_grad = True
        print("Training only the final fully-connected layer (fc). Backbone frozen.")

    elif mode == "last_block":
        # Freeze all layers first
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze the last residual block (layer4) and FC layer
        for param in model.layer4.parameters():
            param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True
        print("Training layer4 + fc. Earlier backbone layers frozen.")

    elif mode == "all":
        # Unfreeze everything
        for param in model.parameters():
            param.requires_grad = True
        print("Unfreezing all layers for full fine-tuning.")
