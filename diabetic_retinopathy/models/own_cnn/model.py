import torch
import torch.nn as nn
import torch.nn.functional as F


class OwnCNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.depth = cfg.depth
        self.num_classes = cfg.num_classes
        base = cfg.num_base_filters
        self.dropout_rate = getattr(cfg, "dropout_rate", 0.5)

        self.base_layer = nn.Sequential(
            nn.Conv2d(3,base, kernel_size=5,padding=2),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True)
        )
        conv_layers = []
        c = base
        for _ in range(self.depth):
            conv_layers.append(ConvBlock(c, cfg.kernel_size))
            c *=2

        self.conv_layers = nn.Sequential(*conv_layers)

        self.lin_1 = nn.Linear(c, 64)
        self.lin_2 = nn.Linear(64, 32)
        self.lin_3 = nn.Linear(32, 1)  # output one logit per class
        self.dropout = nn.Dropout(p=self.dropout_rate)

    def forward(self, x):
        x = self.base_layer(x)
        x = self.conv_layers(x)

        # Global Average Pooling
        x = x.mean(dim=(-1, -2))


        # Tanh compression stabilizes logits
        # x = torch.tanh(x) * 5

        x = F.relu(self.lin_1(x))
        x = self.dropout(x)
        x = F.relu(self.lin_2(x))
        x = self.dropout(x)
        x = self.lin_3(x) 
        # print(f"model output before sigmoid: {x}")
        # probs = torch.sigmoid(x)


        return x  


class ConvBlock(nn.Module):
    def __init__(self, c_in, kernel_size):
        super().__init__()
        padding = kernel_size // 2
        self.conv_1 = nn.Conv2d(c_in, c_in, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm2d(c_in)
        self.conv_2 = nn.Conv2d(
            c_in,
            2 * c_in,
            kernel_size,
            stride=2,
            padding=padding
        )
        self.bn2 = nn.BatchNorm2d(2*c_in)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv_1(x)))
        x = F.relu(self.bn2(self.conv_2(x)))
        return x
