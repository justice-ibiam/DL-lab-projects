import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader


def get_efficientnet_b0_model(cfg):
    """Return a densenet121 model with optional dropout before the final layer."""
    dropout_rate = getattr(cfg.model, "dropout_rate", 0.0)  # default 0 if not set
    pretrained = getattr(cfg.model, "pretrained", True)
    num_outputs = getattr(cfg.model, "num_outputs", 1)

    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    )
    in_features = model.classifier[1].in_features

    if dropout_rate > 0:
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_outputs)
        )
    else:
        model.classifier = nn.Linear(in_features, num_outputs)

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
    assert mode in ["classifier", "last_block", "all"], f"Unknown mode: {mode}"

    if mode == "classifier":
        # Freeze everything
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze only the final fully-connected (regression) layer
        for param in model.classifier.parameters():
            param.requires_grad = True
        print("Training only the final fully-connected layer (fc). Backbone frozen.")

    elif mode == "last_block":
        #unfreeze only last block
        num_blocks = len(model.features)
        for i, block in enumerate(model.features):
            requires_grad = (i == num_blocks - 1)
            for p in block.parameters():
                p.requires_grad = requires_grad
        

    elif mode == "all":
        # Unfreeze everything
        for param in model.parameters():
            param.requires_grad = True
        print("Unfreezing all layers for full fine-tuning.")
