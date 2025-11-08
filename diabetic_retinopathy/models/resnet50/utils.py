
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader


def get_resnet50_model(num_outputs=5, pretrained=True):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_outputs-1)
    return model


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


def coral_loss(logits, labels, device):
    # logits: [B, num_classes - 1]
    # labels: [B] or [B, 1], each an integer {0,...,K-1}
    num_classes = logits.size(1) + 1
    levels = torch.arange(num_classes - 1, device=device).float().unsqueeze(0)
    labels = labels.unsqueeze(1)
    target = (labels > levels).float()
    log_p = torch.log(torch.sigmoid(logits))
    log_1_p = torch.log(1 - torch.sigmoid(logits))
    loss = -(target * log_p + (1 - target) * log_1_p).mean()
    return loss

def predict_ordinal(logits):
    """
    Converts model logits -> ordinal class predictions.
    """
    probs = torch.sigmoid(logits)
    preds = torch.sum(probs > 0.5, dim=1)
    return preds
