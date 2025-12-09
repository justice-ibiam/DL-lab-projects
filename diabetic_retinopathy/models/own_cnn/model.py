import torch.nn as nn
import torch.nn.functional as F
import torch


class OwnCNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.depth = cfg.depth
        self.num_classes = cfg.num_classes

        conv_layers = [nn.Conv2d(3, 4, kernel_size=5, padding='same')]
        for i in range(self.depth):
            conv_layers.append(ConvBlock(4 * (2 ** i), cfg.kernel_size))

        self.conv_layers = nn.ModuleList(conv_layers)

        self.lin_1 = nn.Linear(4 * (2 ** self.depth), 32)
        self.lin_2 = nn.Linear(32, 8)
        self.lin_3 = nn.Linear(8, self.num_classes - 1)
        self.dropout = nn.Dropout(p=cfg.dropout_rate)

    def forward(self, x):
        for layer in self.conv_layers:
            x = layer(x)
        # Global Average Pooling
        x = x.mean(dim=(-1, -2))
        x = self.dropout(x)
        x = self.lin_1(x)
        x = F.relu(x)

        x = self.lin_2(x)
        x = F.relu(x)

        x = self.lin_3(x)
       # probs = F.sigmoid(x)
        return x


class ConvBlock(nn.Module):
    def __init__(self, c_in, kernel_size):
        super().__init__()
        self.conv_1 = nn.Conv2d(c_in, c_in, kernel_size, padding='same')
        self.conv_2 = nn.Conv2d(c_in,
                                2 * c_in,
                                kernel_size,
                                stride=2,
                                padding=kernel_size // 2)

        self.norm = nn.BatchNorm2d(c_in)
        self.drop2 = nn.Dropout2d(0.4)    

    def forward(self, x):
        x = self.conv_1(x)
        x = F.relu(x)

        x = self.norm(x)

        x = self.conv_2(x)
        x = F.relu(x)
        x = self.drop2(x)
        return x

def set_trainable_layers(model: nn.Module, mode: str = "all"):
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
    assert mode in ["fc","all", "last"], f"Unknown mode: {mode}"

    if mode == "fc":
        # Freeze everything
        for param in model.parameters():
            param.requires_grad = True
        # Unfreeze only the final fully-connected (regression) layer
        for param in model.conv_layers.parameters():
            param.requires_grad = False
        print("Training only the final fully-connected layer (fc). Backbone frozen.")
    
    elif mode == "last":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.lin_3.parameters():
            param.requires_grad = True

    elif mode == "all":
        # Unfreeze everything
        for param in model.parameters():
            param.requires_grad = True
        print("Unfreezing all layers for full fine-tuning.")
