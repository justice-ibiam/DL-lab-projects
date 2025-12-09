import torch
import torch.nn as nn
import torch.nn.functional as F


class BayesianCNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.depth = cfg.depth
        self.num_classes = cfg.num_classes
        self.kernel_size = cfg.kernel_size
        
        channels = 8
        
        blocks = []
        blocks.append(ConvBlock(3, channels, self.kernel_size, 1))   # first conv

        for i in range(self.depth):
            blocks.append(ConvBlock(channels, channels*2, self.kernel_size))
            channels *= 2
        
        self.blocks = nn.ModuleList(blocks)
        
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.2)
        self.flatten = nn.Flatten()

        # infer linear input via dummy forward
        with torch.no_grad():
            dummy = torch.zeros(1,3,256,256)
            out = self._forward_features(dummy)
            dim = out.shape[1]

        self.fc1 = nn.Linear(dim, 64)
        self.fc2 = nn.Linear(64, cfg.num_classes)

    def _forward_features(self,x):
        for block in self.blocks:
            x = block(x)
        x = self.dropout1(x)
        x = self.flatten(x)
        return x

    def forward(self, x):
        x = self._forward_features(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        return self.fc2(x)


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, pooling_size=2):
        super().__init__()
        self.pool = nn.MaxPool2d(pooling_size)
        self.conv = nn.Conv2d(c_in, c_out, kernel_size, padding='same')
        self.bn = nn.BatchNorm2d(c_out)
        self.dropout1 = nn.Dropout(0.2)
    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        x = self.bn(x)
        x = self.dropout1(x)
        return F.relu(x)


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
        for param in model.blocks.parameters():
            param.requires_grad = False
        print("Training only the final fully-connected layer (fc). Backbone frozen.")
    
    elif mode == "last":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.fc2.parameters():
            param.requires_grad = True

    elif mode == "all":
        # Unfreeze everything
        for param in model.parameters():
            param.requires_grad = True
        print("Unfreezing all layers for full fine-tuning.")
